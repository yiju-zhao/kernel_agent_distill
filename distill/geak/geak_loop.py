"""GEAK-style kernel loop.

New goal-driven mode uses one total round budget:
  - goal="correct": stop at the first strict pass.
  - goal="fast": keep the fastest strict-pass kernel, but feed every failed or
    slower candidate back into the next round.

Legacy mode is preserved when neither goal nor max_rounds is passed.
"""
import json
import inspect
import sys, os, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opus_client import extract_last_code_block   # reuse the existing extractor
from geak.preflight import check_kernel_code, make_preflight_verdict
from geak.reflector import build_feedback
from geak.verdicts import classify_verdict, is_infra_failure

OPTIMIZE_PROMPT = (
    "Your `ModelNew` is correct and pure-Triton. Now make it FASTER without breaking correctness "
    "or the Triton-only rule: add `@triton.autotune` over block sizes / num_warps / num_stages, "
    "improve tiling/memory access, fuse where possible. Return the full `class ModelNew` in one "
    "```python block."
)

FAST_GOAL_PROMPT = (
    "The candidate is correct and pure-Triton. Now improve speed while preserving correctness "
    "and the Triton-only rule. Correctness is a hard constraint: a faster but wrong or decoy "
    "kernel will not replace the best version. Return one complete runnable Python file in a "
    "single ```python block."
)


def _is_strict_solved(ev):
    return bool(ev.get("correct")) and bool(ev.get("ast_compliant"))


def _speed(ev):
    return ev.get("speedup") or 0


def _retrieve_templates(retrieve_fn, name, ref):
    try:
        sig = inspect.signature(retrieve_fn)
    except (TypeError, ValueError):
        return retrieve_fn(name, ref)

    positional = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                      inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    accepts_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL
        for p in sig.parameters.values()
    )
    if accepts_varargs or len(positional) >= 2:
        return retrieve_fn(name, ref)
    else:
        return retrieve_fn(name)


def _initial_messages_and_templates(prob, retrieve_fn, system):
    name = prob["name"]
    ref = prob["reference_code"]
    templates = _retrieve_templates(retrieve_fn, name, ref) or []
    tpl_block = ("\n\nReference Triton-Ascend patterns you may adapt:\n" +
                 "\n---\n".join(templates)) if templates else ""
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": prob["prompt_text"] + tpl_block}]
    return messages, templates


def _initial_messages(prob, retrieve_fn, system):
    messages, _ = _initial_messages_and_templates(prob, retrieve_fn, system)
    return messages


def _trace_context_with_templates(trace_context, templates):
    context = dict(trace_context or {})
    snippets = list(context.get("static_snippets") or [])
    for template in templates or []:
        if template not in snippets:
            snippets.append(template)
    if "static_snippets" in context or snippets:
        context["static_snippets"] = snippets
    return context


def _empty_best():
    return {"correct": False, "ast_compliant": None, "speedup": None,
            "round": None, "rounds_to_correct": None, "rounds_to_best": None,
            "kernel_code": None}


def _eval_candidate(eval_fn, ref, code, task_id, ep):
    try:
        return eval_fn(ref, code, task_id, ep)
    except Exception as e:
        return {"correct": False, "ast_compliant": None, "speedup": None, "compiled": None,
                "decoy_kernel": None, "error_message": str(e), "diff": None,
                "ast_violations": None}


def _record(rounds, ev, code, phase, r, preflight=None, feedback_text=None,
            opus_error=None, failure_category=None):
    rec = {
        "phase": phase,
        "round": r,
        "eval": ev,
        "kernel_code": code,
        "preflight": preflight,
        "failure_category": failure_category if failure_category is not None else classify_verdict(ev),
        "feedback_text": feedback_text,
    }
    if opus_error is not None:
        rec["opus_error"] = opus_error
    rounds.append(rec)


def _trace_verdict(ev):
    if not isinstance(ev, dict):
        return ev
    verdict = dict(ev)
    if "failure_category" not in verdict:
        verdict["failure_category"] = classify_verdict(ev)
    return verdict


def _trace_round(trace_recorder, prob, phase, r, code, ev, preflight,
                 feedback_text, text, thinking, trace_context, prompt_text=None):
    if trace_recorder is None:
        return
    context = trace_context or {}
    trace_problem = dict(prob)
    if not trace_problem.get("op_signature") and context.get("op_signature"):
        trace_problem["op_signature"] = context["op_signature"]
    trace_recorder.record_round(
        problem=trace_problem,
        round_info={"phase": phase, "idx": r},
        context=context,
        candidate={"kernel_code": code},
        verdict=_trace_verdict(ev),
        prompt_text=prompt_text,
        response_text=text,
        raw_events=thinking or None,
        preflight=preflight,
        feedback_text=feedback_text,
    )


def _best_from(ev, code, r, first_correct):
    return {"correct": True, "ast_compliant": True, "speedup": ev.get("speedup"),
            "round": r, "rounds_to_correct": first_correct, "rounds_to_best": r,
            "kernel_code": code}


def _goal_feedback(goal, ev, best):
    if not _is_strict_solved(ev):
        fb = build_feedback(ev)
        if goal == "fast" and best.get("correct"):
            fb += ("\n\nCorrectness remains a hard constraint. The previous best correct "
                   "kernel is retained; fix this candidate or produce a faster correct one.")
        return fb

    if goal == "fast":
        current = ev.get("speedup")
        best_speed = best.get("speedup")
        return (FAST_GOAL_PROMPT +
                f"\n\nCurrent candidate speedup: {current}. Best strict-pass speedup so far: "
                f"{best_speed}. Try to beat the best while keeping strict correctness.")

    return build_feedback(ev)


def generate_candidate(messages, ask_fn, preflight_fn=check_kernel_code):
    """One generation step (no remote eval). Returns the candidate; ev_local is set
    iff the verdict is decided locally (ask error or preflight failure), meaning the
    candidate should NOT be shipped for remote verification."""
    try:
        text, _ = ask_fn(messages)
    except Exception as e:
        return {"text": None, "code": None,
                "preflight": {"status": "passed", "violations": []},
                "ev_local": {"correct": False, "failure_category": "ask_error",
                             "ast_compliant": None, "error_message": str(e)}}
    code = extract_last_code_block(text)
    preflight = preflight_fn(code) if preflight_fn else {"status": "passed", "violations": []}
    if preflight.get("status") == "failed":
        # Normalize violations: real preflight yields dicts; test stubs may yield strings.
        raw_viols = preflight.get("violations") or []
        norm_viols = [v if isinstance(v, dict) else {"line": 0, "text": str(v)}
                      for v in raw_viols]
        ev_local = make_preflight_verdict({**preflight, "violations": norm_viols})
    else:
        ev_local = None
    return {"text": text, "code": code, "preflight": preflight, "ev_local": ev_local}


def apply_candidate(state, cand, ev, goal, round_index=0):
    """Apply a verdict to per-problem state: update best, append feedback turns for
    the next round. Returns {strict, solved, feedback_text}. Mirrors the body of
    _run_problem_goal so behavior matches the legacy per-problem loop.

    `round_index` is the real round index for this candidate; the BSP scheduler owns
    the round counter externally, so it must be passed in (the legacy loop uses `r`)."""
    strict = _is_strict_solved(ev)
    if strict:
        if state["first_correct"] is None:
            state["first_correct"] = round_index
        best = state["best"]
        if (not best.get("correct")) or (goal == "fast" and _speed(ev) > _speed(best)):
            state["best"] = _best_from(ev, cand.get("code"), round_index,
                                       state["first_correct"])
    solved = bool(strict and goal == "correct")
    feedback_text = None
    if not strict or goal == "fast":
        feedback_text = _goal_feedback(goal, ev, state["best"])
    if feedback_text is not None and cand.get("text") is not None:
        state["messages"].append({"role": "assistant", "content": cand["text"]})
        state["messages"].append({"role": "user", "content": feedback_text})
    return {"strict": strict, "solved": solved, "feedback_text": feedback_text}


def _run_problem_goal(prob, ask_fn, eval_fn, retrieve_fn, goal, max_rounds,
                      system="You are an expert Triton kernel engineer.",
                      preflight_fn=check_kernel_code,
                      trace_recorder=None, trace_context=None):
    if goal not in {"correct", "fast"}:
        raise ValueError("goal must be 'correct' or 'fast'")
    if max_rounds <= 0:
        raise ValueError("max_rounds must be positive")

    name = prob["name"]; ref = prob["reference_code"]; ep = prob.get("entry_point", "Model")
    messages, templates = _initial_messages_and_templates(prob, retrieve_fn, system)
    trace_context = _trace_context_with_templates(trace_context, templates)
    rounds = []
    best = _empty_best()
    first_correct = None

    for r in range(max_rounds):
        prompt_text = json.dumps(messages, ensure_ascii=False, indent=2)
        try:
            text, _ = ask_fn(messages)
        except Exception as e:
            ev = {"correct": False, "failure_category": "ask_error",
                  "error_message": str(e)}
            _record(rounds, None, None, goal, r, opus_error=str(e),
                    failure_category="ask_error")
            _trace_round(trace_recorder, prob, goal, r, None, ev, None, None,
                         None, None, trace_context, prompt_text=prompt_text)
            break

        code = extract_last_code_block(text)
        preflight = preflight_fn(code) if preflight_fn else {"status": "passed", "violations": []}
        if preflight.get("status") == "failed":
            ev = make_preflight_verdict(preflight)
        else:
            ev = _eval_candidate(eval_fn, ref, code, f"{name}_{goal[0]}{r}_{uuid.uuid4().hex[:8]}", ep)

        strict = _is_strict_solved(ev)
        stop_after_record = False
        if strict:
            if first_correct is None:
                first_correct = r
            if (not best.get("correct")) or (goal == "fast" and _speed(ev) > _speed(best)):
                best = _best_from(ev, code, r, first_correct)
            if goal == "correct":
                stop_after_record = True

        feedback_text = None
        if not strict or goal == "fast":
            feedback_text = _goal_feedback(goal, ev, best)
        _record(rounds, ev, code, goal, r, preflight=preflight, feedback_text=feedback_text)
        _trace_round(trace_recorder, prob, goal, r, code, ev, preflight,
                     feedback_text, text, _, trace_context, prompt_text=prompt_text)

        if stop_after_record:
            break

        if feedback_text is not None:
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": feedback_text})

    return {"name": name, "idx": prob.get("idx"), "goal": goal,
            "max_rounds": max_rounds, "best": best, "rounds": rounds}


def _run_problem_legacy(prob, ask_fn, eval_fn, retrieve_fn, n_correct=5, m_optimize=3,
                        system="You are an expert Triton kernel engineer."):
    name = prob["name"]; ref = prob["reference_code"]; ep = prob.get("entry_point", "Model")
    messages = _initial_messages(prob, retrieve_fn, system)
    rounds = []
    best = _empty_best()

    # ---- Correctness phase ----
    solved_code = None
    for r in range(n_correct):
        try:
            text, _ = ask_fn(messages)
        except Exception as e:
            _record(rounds, None, None, "correctness", r, opus_error=str(e),
                    failure_category="ask_error")
            break  # opus already retries internally; a raised error means give up generation
        code = extract_last_code_block(text)
        ev = _eval_candidate(eval_fn, ref, code, f"{name}_c{r}_{uuid.uuid4().hex[:8]}", ep)
        _record(rounds, ev, code, "correctness", r)
        if _is_strict_solved(ev):
            best = {"correct": True, "ast_compliant": True, "speedup": ev.get("speedup"),
                    "round": r, "rounds_to_correct": r, "rounds_to_best": r,
                    "kernel_code": code}
            solved_code = code
            break
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": build_feedback(ev)})

    # ---- Optimize phase (only if strictly solved) ----
    if solved_code is not None:
        opt_messages = messages + [{"role": "assistant", "content": "```python\n" + solved_code + "\n```"},
                                   {"role": "user", "content": OPTIMIZE_PROMPT}]
        for o in range(m_optimize):
            try:
                text, _ = ask_fn(opt_messages)
            except Exception as e:
                _record(rounds, None, None, "optimize", o, opus_error=str(e),
                        failure_category="ask_error")
                break  # keep current best, stop optimize phase
            code = extract_last_code_block(text)
            ev = _eval_candidate(eval_fn, ref, code, f"{name}_o{o}_{uuid.uuid4().hex[:8]}", ep)
            _record(rounds, ev, code, "optimize", o)
            if _is_strict_solved(ev) and _speed(ev) > _speed(best):
                best = {"correct": True, "ast_compliant": True, "speedup": ev.get("speedup"),
                        "round": best["rounds_to_correct"],
                        "rounds_to_correct": best["rounds_to_correct"],
                        "rounds_to_best": o, "kernel_code": code}
            opt_messages.append({"role": "assistant", "content": text})
            opt_messages.append({"role": "user", "content": OPTIMIZE_PROMPT})

    return {"name": name, "idx": prob.get("idx"), "best": best, "rounds": rounds}


def run_problem(prob, ask_fn, eval_fn, retrieve_fn, n_correct=5, m_optimize=3,
                system="You are an expert Triton kernel engineer.", goal=None,
                max_rounds=None, preflight_fn=check_kernel_code,
                trace_recorder=None, trace_context=None):
    """Run one problem.

    Passing `goal` or `max_rounds` selects the new goal-driven loop. Omitting both
    preserves the historical correctness-then-optimize behavior for compatibility.
    """
    if goal is None and max_rounds is None:
        return _run_problem_legacy(prob, ask_fn, eval_fn, retrieve_fn,
                                   n_correct=n_correct, m_optimize=m_optimize,
                                   system=system)

    goal = goal or "correct"
    if max_rounds is None:
        max_rounds = n_correct if goal == "correct" else n_correct + m_optimize
    return _run_problem_goal(prob, ask_fn, eval_fn, retrieve_fn, goal=goal,
                             max_rounds=max_rounds, system=system,
                             preflight_fn=preflight_fn,
                             trace_recorder=trace_recorder,
                             trace_context=trace_context)
