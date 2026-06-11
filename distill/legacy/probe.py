#!/usr/bin/env python3
"""Stage 0 mini-probe: Opus <-> KernelGYM iterate loop on validation problems.

For each problem:
  round 0: Opus sees the dataset prompt verbatim, emits `class ModelNew`.
  KernelGYM evaluates it (correctness + speedup vs pytorch reference).
  On failure, feed compiled/correctness/speedup/error back to Opus and retry,
  up to MAX_ROUNDS. Stop early on correct + speedup >= 1.0x.

Writes results/<run>/results.jsonl, transcripts/, and summary.md.
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))   # distill/legacy/
EXP = os.path.dirname(HERE)                          # distill/
sys.path.insert(0, EXP)   # opus_client lives at distill/ top
sys.path.insert(0, HERE)  # kernelgym_eval is a legacy/ sibling
from opus_client import ask_opus, extract_last_code_block  # noqa: E402
from kernelgym_eval import evaluate, health  # noqa: E402

SYSTEM = (
    "You are an expert CUDA/Triton kernel engineer optimizing PyTorch modules. "
    "Always output one complete, self-contained, runnable Python file in a single "
    "```python code block as the last thing in your reply. The optimized module "
    "MUST be named `class ModelNew` and keep the reference's constructor/forward "
    "signature plus get_inputs()/get_init_inputs(). Use a real custom Triton kernel "
    "for the hot path; do not fall back to the equivalent torch op unless it is "
    "already optimal (e.g. cuDNN conv)."
)


def feedback_msg(ev: dict) -> str:
    err = (ev.get("error_message") or "")[:1800]
    return (
        "Your previous `ModelNew` was evaluated by KernelGYM:\n"
        f"- compiled: {ev.get('compiled')}\n"
        f"- correctness: {ev.get('correctness')}\n"
        f"- decoy_kernel (flagged as not a real custom kernel): {ev.get('decoy_kernel')}\n"
        f"- speedup vs pytorch: {ev.get('speedup')}\n"
        f"- error: {err or '(none)'}\n\n"
        "Diagnose the root cause and return a corrected, complete `class ModelNew` "
        "in a single ```python code block. If it was a decoy, write an actual Triton "
        "kernel rather than calling the torch op."
    )


def run_problem(prob: dict, max_rounds: int) -> dict:
    name = prob["name"]
    ref = prob["reference_code"]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prob["prompt_text"]},
    ]
    rounds = []
    best = {"correct": False, "speedup": None, "round": None}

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
        try:
            ev = evaluate(ref, code, task_id=f"{name}_r{r}")
        except Exception as e:
            print(f"  [{name}] round {r}: eval FAILED: {e}", flush=True)
            ev = {"status": "client_error", "error_message": str(e),
                  "correctness": None, "speedup": None, "compiled": None}

        correct = bool(ev.get("correctness"))
        sp = ev.get("speedup")
        if correct and (best["speedup"] is None or (sp or 0) > (best["speedup"] or 0)):
            best = {"correct": True, "speedup": sp, "round": r}
        elif correct and not best["correct"]:
            best = {"correct": True, "speedup": sp, "round": r}

        rounds.append({
            "round": r, "has_modelnew": has_modelnew,
            "thinking": thinking, "opus_text": text, "kernel_code": code, "eval": ev,
        })
        print(f"  [{name}] round {r}: correct={correct} speedup={sp} "
              f"compiled={ev.get('compiled')} decoy={ev.get('decoy_kernel')}",
              flush=True)

        if correct and sp is not None and sp >= 1.0:
            print(f"  [{name}] SOLVED at round {r} (speedup {sp:.3f}x)", flush=True)
            break

        # otherwise iterate
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": feedback_msg(ev)})

    return {"name": name, "idx": prob["idx"], "problem_id": prob.get("problem_id"),
            "best": best, "n_rounds": len(rounds), "rounds": rounds}


def summarize(results: list, run_dir: str):
    n = len(results)
    rescued = [r for r in results if r["best"]["correct"]]
    fast = [r for r in rescued if (r["best"]["speedup"] or 0) >= 1.0]
    speedups = [r["best"]["speedup"] for r in rescued if r["best"]["speedup"] is not None]
    mean_sp = sum(speedups) / len(speedups) if speedups else 0.0

    lines = []
    lines.append("# Stage 0 mini-probe summary\n")
    lines.append(f"- problems: {n}")
    lines.append(f"- rescue correctness rate: {len(rescued)}/{n} "
                 f"= {100*len(rescued)/n:.0f}%  (target >= 70%)")
    denom = len(rescued) if rescued else 1
    lines.append(f"- Fast@1 >=1.0x rate (among correct): {len(fast)}/{len(rescued)} "
                 f"= {100*len(fast)/denom:.0f}%  (target >= 60%)")
    lines.append(f"- mean speedup (among correct): {mean_sp:.3f}x\n")
    lines.append("| problem | best correct | best speedup | rounds | first-correct round |")
    lines.append("|---|---|---|---|---|")
    for r in results:
        b = r["best"]
        sp = f"{b['speedup']:.3f}x" if b["speedup"] is not None else "-"
        lines.append(f"| {r['name']} | {b['correct']} | {sp} | "
                     f"{r['n_rounds']} | {b['round']} |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(run_dir, "summary.md"), "w") as f:
        f.write(md)
    print("\n" + md)


def load_results(run_dir: str) -> list:
    """Rebuild the results list from per-problem transcripts on disk, so the summary
    covers every completed problem even across multiple (resumed) invocations."""
    tdir = os.path.join(run_dir, "transcripts")
    out = []
    for fn in sorted(os.listdir(tdir)):
        if fn.endswith(".json"):
            with open(os.path.join(tdir, fn)) as f:
                out.append(json.load(f))
    out.sort(key=lambda r: r.get("idx", 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=5)
    ap.add_argument("--problems", default=os.path.join(EXP, "problems", "problems_sample.jsonl"))
    ap.add_argument("--out-dir", default=None,
                    help="results dir (default: results/<timestamp>); reuse + --skip-done to resume")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip problems whose transcript already exists in --out-dir")
    args = ap.parse_args()

    print("[probe] KernelGYM health:", health().get("status"))
    with open(args.problems) as f:
        problems = [json.loads(line) for line in f if line.strip()]
    print(f"[probe] {len(problems)} problems, max_rounds={args.max_rounds}")

    if args.out_dir:
        run_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(EXP, args.out_dir)
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(EXP, "results", stamp)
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
            # full transcript (with code) goes to its own file; jsonl keeps a summary
            with open(tpath, "w") as tf:
                json.dump(res, tf, indent=2)
            slim = {k: v for k, v in res.items() if k != "rounds"}
            slim["round_summary"] = [
                {"round": rd.get("round"), "correct": rd.get("eval", {}).get("correctness"),
                 "speedup": rd.get("eval", {}).get("speedup"),
                 "compiled": rd.get("eval", {}).get("compiled"),
                 "decoy": rd.get("eval", {}).get("decoy_kernel")}
                for rd in res["rounds"]
            ]
            out.write(json.dumps(slim) + "\n")
            out.flush()

    summarize(load_results(run_dir), run_dir)
    print(f"[probe] results in {run_dir}")


if __name__ == "__main__":
    main()
