#!/usr/bin/env python3
"""Stage 0 new-standard pilot: Opus <-> KernelGYM-gpu-newstd (:10908) iterate loop.

Strict Triton-only prompt: every compute operator must be a real @triton.jit kernel.
Evaluates on :10908 (new-standard sandbox: randomized inputs, strict tol, decoy gate).

Per-problem results fields:
  correct       -- from response correctness
  speedup       -- eager speedup (from response speedup)
  ast_compliant -- (not decoy_kernel) from response
  n_rounds      -- number of Opus rounds consumed

Writes to EXP/results/all100_newstd/ (transcripts/ + results.jsonl + summary.md).
"""
import argparse
import datetime
import json
import os
import sys
import uuid
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))   # distill/legacy/
EXP = os.path.dirname(HERE)                          # distill/
sys.path.insert(0, EXP)   # opus_client lives at distill/ top
from opus_client import ask_opus, extract_last_code_block  # noqa: E402

# ── Config ─────────────────────────────────────────────────────────────────────
OPUS_URL = os.environ.get("OPUS_URL", "http://127.0.0.1:8001")
OPUS_MODEL = os.environ.get("OPUS_MODEL", "opus")
KERNELGYM_URL = "http://127.0.0.1:10908"

SYSTEM = (
    "You are an expert Triton kernel engineer. Output one complete runnable Python file "
    "in a single ```python block, last thing in your reply. Optimized module MUST be "
    "`class ModelNew` with the same constructor/forward signature plus "
    "get_inputs()/get_init_inputs(). HARD RULE: implement EVERY operator (matmul, conv, "
    "pooling, normalization, activation, reductions) in real `@triton.jit` kernels. In "
    "`forward` you may use torch ONLY for plumbing (allocation, reshape, dtype, reading "
    "weights) — NO torch operator compute: no nn.Conv/nn.Linear/nn.* layer calls, no F.*, "
    "no torch.matmul/conv/softmax/etc., no `@`, no tensor compute methods "
    "(sum/mean/max/softmax/...), no Python for/while loops over data. Any operator computed "
    "via torch will be rejected as a decoy."
)

# ── KernelGYM :10908 client ────────────────────────────────────────────────────

def evaluate_newstd(reference_code: str, kernel_code: str, *, task_id: str,
                    entry_point: str = "Model",
                    num_correct_trials: int = 5,
                    num_perf_trials: int = 100,
                    timeout: int = 300,
                    client_timeout: int = 600) -> dict:
    """Post to KernelGYM :10908 /evaluate and return the parsed response."""
    payload = {
        "task_id": task_id,
        "reference_code": reference_code,
        "kernel_code": kernel_code,
        # new-std uses toolkit/backend_adapter but also accepts the old names
        "backend": "triton",
        "reference_backend": "pytorch",
        "entry_point": entry_point,
        "workflow": "kernelbench",
        "num_correct_trials": num_correct_trials,
        "num_perf_trials": num_perf_trials,
        "timeout": timeout,
        "priority": "normal",
        "is_valid": False,
        "use_reference_cache": False,
        "verbose_errors": True,
        "enable_profiling": False,
        # enable triton-detection so decoy_kernel is populated
        "enable_triton_detection": True,
        "force_refresh": True,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{KERNELGYM_URL}/evaluate", data=data,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=client_timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    return {
        "status": result.get("status"),
        "compiled": result.get("compiled"),
        "correctness": result.get("correctness"),
        "decoy_kernel": result.get("decoy_kernel"),
        "speedup": result.get("speedup"),
        "reference_runtime": result.get("reference_runtime"),
        "kernel_runtime": result.get("kernel_runtime"),
        "error_message": result.get("error_message"),
        "error_code": result.get("error_code"),
        "metadata": result.get("metadata"),
    }


def health_newstd() -> dict:
    with urllib.request.urlopen(f"{KERNELGYM_URL}/health", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ── Feedback message ───────────────────────────────────────────────────────────

def feedback_msg(ev: dict) -> str:
    err = (ev.get("error_message") or "")[:1800]
    decoy = ev.get("decoy_kernel")
    return (
        "Your previous `ModelNew` was evaluated by KernelGYM (strict Triton-only sandbox):\n"
        f"- compiled: {ev.get('compiled')}\n"
        f"- correctness: {ev.get('correctness')}\n"
        f"- ast_compliant (not a decoy — you wrote real @triton.jit kernels): {not decoy if decoy is not None else None}\n"
        f"- speedup vs pytorch: {ev.get('speedup')}\n"
        f"- error: {err or '(none)'}\n\n"
        "Diagnose and return a corrected, complete `class ModelNew` in a single ```python block.\n"
        "REMINDER — HARD RULE: ALL compute operators MUST use real @triton.jit kernels. "
        "DO NOT call torch.matmul, F.conv2d, nn.Linear, tensor.sum(), tensor.softmax(), etc. "
        "in forward(). Inputs are random — constant-fill tricks will fail correctness checks."
    )


# ── Per-problem runner ─────────────────────────────────────────────────────────

def run_problem(prob: dict, max_rounds: int) -> dict:
    name = prob["name"]
    ref = prob["reference_code"]
    entry_point = prob.get("entry_point", "Model")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prob["prompt_text"]},
    ]
    rounds = []
    best = {"correct": False, "speedup": None, "ast_compliant": None, "round": None}

    for r in range(max_rounds):
        print(f"  [{name}] round {r}: asking Opus...", flush=True)
        try:
            text, thinking = ask_opus(messages)
        except Exception as e:
            print(f"  [{name}] round {r}: Opus call FAILED: {e}", flush=True)
            rounds.append({"round": r, "opus_error": str(e)})
            break
        code = extract_last_code_block(text)
        has_modelnew = "class ModelNew" in code
        print(f"  [{name}] round {r}: got {len(text)} chars, "
              f"code {len(code)} chars, has ModelNew={has_modelnew}; evaluating...",
              flush=True)

        # Unique task_id per round to avoid caching across retries
        task_id = f"{name}_r{r}_{uuid.uuid4().hex[:8]}"
        try:
            ev = evaluate_newstd(ref, code, task_id=task_id, entry_point=entry_point)
        except Exception as e:
            print(f"  [{name}] round {r}: eval FAILED: {e}", flush=True)
            ev = {"status": "client_error", "error_message": str(e),
                  "correctness": None, "speedup": None, "compiled": None,
                  "decoy_kernel": None}

        correct = bool(ev.get("correctness"))
        sp = ev.get("speedup")
        decoy = ev.get("decoy_kernel")
        ast_compliant = (not decoy) if decoy is not None else None

        # Track best: prefer correct + compliant + fast
        if correct and ast_compliant and (best["speedup"] is None or (sp or 0) > (best["speedup"] or 0)):
            best = {"correct": True, "speedup": sp, "ast_compliant": True, "round": r}
        elif correct and not best["correct"]:
            best = {"correct": True, "speedup": sp, "ast_compliant": ast_compliant, "round": r}

        rounds.append({
            "round": r, "has_modelnew": has_modelnew,
            "thinking": thinking, "opus_text": text, "kernel_code": code, "eval": ev,
        })
        print(f"  [{name}] round {r}: correct={correct} speedup={sp} "
              f"compiled={ev.get('compiled')} decoy={decoy} ast_compliant={ast_compliant}",
              flush=True)

        if correct and ast_compliant and sp is not None and sp >= 1.0:
            print(f"  [{name}] SOLVED (strict) at round {r} (speedup {sp:.3f}x)", flush=True)
            break

        # If correct but not compliant, still iterate to get a real kernel
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": feedback_msg(ev)})

    return {
        "name": name, "idx": prob["idx"], "problem_id": prob.get("problem_id"),
        "best": best, "n_rounds": len(rounds), "rounds": rounds,
    }


# ── Summary ────────────────────────────────────────────────────────────────────

def summarize(results: list, run_dir: str):
    n = len(results)
    correct_all = [r for r in results if r["best"]["correct"]]
    compliant_all = [r for r in results if r["best"].get("ast_compliant")]
    correct_and_compliant = [r for r in results if r["best"]["correct"] and r["best"].get("ast_compliant")]
    speedups = [r["best"]["speedup"] for r in correct_all if r["best"]["speedup"] is not None]

    import statistics
    med_sp = statistics.median(speedups) if speedups else 0.0
    max_sp = max(speedups) if speedups else 0.0
    mean_sp = sum(speedups) / len(speedups) if speedups else 0.0

    lines = []
    lines.append("# Stage 0 new-standard pilot summary (strict Triton-only)\n")
    lines.append(f"- problems run: {n}")
    lines.append(f"- ast_compliant (real Triton kernels): {len(compliant_all)}/{n}")
    lines.append(f"- correct: {len(correct_all)}/{n}")
    lines.append(f"- correct AND compliant: {len(correct_and_compliant)}/{n}")
    lines.append(f"- speedup median (among correct): {med_sp:.3f}x")
    lines.append(f"- speedup max (among correct): {max_sp:.3f}x")
    lines.append(f"- speedup mean (among correct): {mean_sp:.3f}x\n")
    lines.append("| problem | correct | ast_compliant | speedup | rounds | first_correct_round |")
    lines.append("|---|---|---|---|---|---|")
    for r in results:
        b = r["best"]
        sp = f"{b['speedup']:.3f}x" if b["speedup"] is not None else "-"
        lines.append(f"| {r['name']} | {b['correct']} | {b.get('ast_compliant')} | {sp} | "
                     f"{r['n_rounds']} | {b['round']} |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(run_dir, "summary.md"), "w") as f:
        f.write(md)
    print("\n" + md)


def load_results(run_dir: str) -> list:
    tdir = os.path.join(run_dir, "transcripts")
    out = []
    for fn in sorted(os.listdir(tdir)):
        if fn.endswith(".json"):
            with open(os.path.join(tdir, fn)) as f:
                out.append(json.load(f))
    out.sort(key=lambda r: r.get("idx", 0))
    return out


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=5)
    ap.add_argument("--problems", default=os.path.join(EXP, "problems", "problems_L2_100.jsonl"))
    ap.add_argument("--out-dir", default=None,
                    help="results dir (default: results/newstd_<timestamp>); reuse + --skip-done to resume")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip problems whose transcript already exists")
    ap.add_argument("--limit", type=int, default=None,
                    help="only run the first N problems (pilot mode)")
    args = ap.parse_args()

    h = health_newstd()
    print("[probe_newstd] KernelGYM :10908 health:", h.get("status"),
          "| gpu:", list(h.get("gpu_status", {}).keys()),
          "| memory_available:", h.get("memory_usage", {}).get("memory_available"))

    with open(args.problems) as f:
        problems = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        problems = problems[:args.limit]
    print(f"[probe_newstd] {len(problems)} problems, max_rounds={args.max_rounds}, limit={args.limit}")

    if args.out_dir:
        run_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(EXP, args.out_dir)
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(EXP, "results", f"newstd_{stamp}")
    tdir = os.path.join(run_dir, "transcripts")
    os.makedirs(tdir, exist_ok=True)

    results_path = os.path.join(run_dir, "results.jsonl")
    mode = "a" if os.path.exists(results_path) else "w"
    with open(results_path, mode) as out:
        for prob in problems:
            tpath = os.path.join(tdir, f"{prob['name']}.json")
            if args.skip_done and os.path.exists(tpath):
                print(f"\n=== {prob['name']} === (skip: already done)", flush=True)
                continue
            print(f"\n=== {prob['name']} ===", flush=True)
            res = run_problem(prob, args.max_rounds)
            with open(tpath, "w") as tf:
                json.dump(res, tf, indent=2)
            slim = {k: v for k, v in res.items() if k != "rounds"}
            slim["round_summary"] = [
                {
                    "round": rd.get("round"),
                    "correct": rd.get("eval", {}).get("correctness"),
                    "speedup": rd.get("eval", {}).get("speedup"),
                    "compiled": rd.get("eval", {}).get("compiled"),
                    "decoy": rd.get("eval", {}).get("decoy_kernel"),
                    "ast_compliant": (not rd.get("eval", {}).get("decoy_kernel"))
                                      if rd.get("eval", {}).get("decoy_kernel") is not None else None,
                }
                for rd in res["rounds"]
            ]
            out.write(json.dumps(slim) + "\n")
            out.flush()

    summarize(load_results(run_dir), run_dir)
    print(f"[probe_newstd] results in {run_dir}")


if __name__ == "__main__":
    main()
