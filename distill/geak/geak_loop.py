"""GEAK-style loop: Correctness phase (generate->eval->reflect->regen) then Optimize phase."""
import sys, os, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opus_client import extract_last_code_block   # reuse the existing extractor
from geak.reflector import build_feedback

OPTIMIZE_PROMPT = (
    "Your `ModelNew` is correct and pure-Triton. Now make it FASTER without breaking correctness "
    "or the Triton-only rule: add `@triton.autotune` over block sizes / num_warps / num_stages, "
    "improve tiling/memory access, fuse where possible. Return the full `class ModelNew` in one "
    "```python block."
)

def _is_strict_solved(ev):
    return bool(ev.get("correct")) and bool(ev.get("ast_compliant"))

def run_problem(prob, ask_fn, eval_fn, retrieve_fn, n_correct=5, m_optimize=3,
                system="You are an expert Triton kernel engineer."):
    name = prob["name"]; ref = prob["reference_code"]; ep = prob.get("entry_point", "Model")
    templates = retrieve_fn(name) or []
    tpl_block = ("\n\nReference Triton patterns you may adapt:\n" +
                 "\n---\n".join(templates)) if templates else ""
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": prob["prompt_text"] + tpl_block}]
    rounds = []
    best = {"correct": False, "ast_compliant": None, "speedup": None,
            "round": None, "rounds_to_correct": None, "rounds_to_best": None, "kernel_code": None}

    def _record(ev, code, phase, r):
        rounds.append({"phase": phase, "round": r, "eval": ev, "kernel_code": code})

    # ---- Correctness phase ----
    solved_code = None
    for r in range(n_correct):
        try:
            text, _ = ask_fn(messages)
        except Exception as e:
            rounds.append({"phase": "correctness", "round": r, "opus_error": str(e)})
            break  # opus already retries internally; a raised error means give up generation
        code = extract_last_code_block(text)
        try:
            ev = eval_fn(ref, code, f"{name}_c{r}_{uuid.uuid4().hex[:8]}", ep)
        except Exception as e:
            ev = {"correct": False, "ast_compliant": None, "speedup": None, "compiled": None,
                  "decoy_kernel": None, "error_message": str(e), "diff": None, "ast_violations": None}
        _record(ev, code, "correctness", r)
        if _is_strict_solved(ev):
            best = {"correct": True, "ast_compliant": True, "speedup": ev.get("speedup"),
                    "round": r, "rounds_to_correct": r, "rounds_to_best": r, "kernel_code": code}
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
                rounds.append({"phase": "optimize", "round": o, "opus_error": str(e)})
                break  # keep current best, stop optimize phase
            code = extract_last_code_block(text)
            try:
                ev = eval_fn(ref, code, f"{name}_o{o}_{uuid.uuid4().hex[:8]}", ep)
            except Exception as e:
                rounds.append({"phase": "optimize", "round": o, "eval_error": str(e)})
                break  # keep current best, stop optimize phase
            _record(ev, code, "optimize", o)
            if _is_strict_solved(ev) and (ev.get("speedup") or 0) > (best["speedup"] or 0):
                best = {"correct": True, "ast_compliant": True, "speedup": ev.get("speedup"),
                        "round": best["rounds_to_correct"], "rounds_to_correct": best["rounds_to_correct"],
                        "rounds_to_best": o, "kernel_code": code}
            opt_messages.append({"role": "assistant", "content": text})
            opt_messages.append({"role": "user", "content": OPTIMIZE_PROMPT})

    return {"name": name, "idx": prob.get("idx"), "best": best, "rounds": rounds}
