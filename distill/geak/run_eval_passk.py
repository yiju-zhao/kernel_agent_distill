"""pass@k / Fast@X evaluation for the Opus+Claude-Code GEAK pipeline.

Adopts the drkernel-verl validation metric on the teacher side. For each
problem we draw N INDEPENDENT samples; here one "sample" is a FULL multi-round
GEAK trajectory (run_problem with goal/max_rounds), matching drkernel-verl's
multi-turn sample semantics. Per-trajectory binary indicators (best turn) feed
the unbiased pass@k estimator, averaged across problems.

Indicators reported (each at every requested k):
  correctness            strict pass (correct AND pure-Triton) on the best turn
  correctness_functional numerically correct on any turn (decoy allowed)
  Fast@X                 strict pass AND best-turn speedup >= X (default X in {1.0, 1.2})

Cost warning: N full agentic trajectories per problem. pass@8 over 100 problems
with max_rounds=8 is up to 100*8*8 Claude Code sessions — start with --limit.

Two phases, decoupled and resumable:
  generate  -> one JSON per (problem, sample) under <out>/samples/<name>__s<i>.json
  aggregate -> read all sample files, compute metrics, write report.{json,md}

  # generate + aggregate (default)
  OPUS_URL=... OPUS_MODEL=... python -m geak.run_eval_passk --problems <jsonl> \
      --limit 4 --num-samples 8 --max-rounds 8 --out-dir results/passk_probe

  # re-aggregate existing samples only (no model calls)
  python -m geak.run_eval_passk --aggregate-only --out-dir results/passk_probe
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geak.geak_loop import run_problem
from geak.metrics.fast_at import compute_fast_at_indicators, resolve_thresholds, fast_at_key
from geak.metrics.pass_at_k import pass_at_k_unbiased

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)


# ---------------------------------------------------------------------------
# Pure helpers (no model / no network) — unit-testable in isolation.
# ---------------------------------------------------------------------------
def trajectory_indicators(result, fast_thresholds=(1.0, 1.2)):
    """Binary 0/1 indicators for one trajectory (a run_problem result dict).

    `best` is only populated on a strict pass (correct AND ast_compliant), and
    for goal=fast it holds the fastest strict-pass — i.e. the best-turn speedup.
    Functional correctness scans every recorded round's verdict.
    """
    best = result.get("best") or {}
    rounds = result.get("rounds") or []
    strict = bool(best.get("correct"))
    best_speedup = best.get("speedup") or 0.0
    functional = any(
        bool((rd.get("eval") or {}).get("correct")) for rd in rounds
    )
    indicators = {
        "correctness": 1.0 if strict else 0.0,
        "correctness_functional": 1.0 if functional else 0.0,
    }
    # Fast@X gates on strict correctness (a fast decoy is not a real kernel here),
    # consistent with drkernel-verl's decoy-detection-on validation.
    indicators.update(
        compute_fast_at_indicators(strict, best_speedup, fast_thresholds)
    )
    return indicators


def aggregate_pass_at_k(per_problem_samples, k_list, indicator_keys):
    """per_problem_samples: {problem_name: [indicator_dict, ...]} (one per sample).

    Returns {"per_indicator": {ind: {k: mean_passk}}, "per_problem": {...}, "n_problems": int}.
    pass@k is computed per problem from that problem's n samples, then averaged
    across problems (macro-average, matching drkernel-verl's process_validation).
    """
    per_indicator = {ind: {k: [] for k in k_list} for ind in indicator_keys}
    per_problem = {}
    for name, samples in per_problem_samples.items():
        n = len(samples)
        prob_entry = {"n_samples": n, "pass_at_k": {}}
        for ind in indicator_keys:
            c = sum(1 for s in samples if float(s.get(ind, 0.0)) >= 0.5)
            prob_entry.setdefault("hits", {})[ind] = c
            for k in k_list:
                pk = pass_at_k_unbiased(n, c, k)
                per_indicator[ind][k].append(pk)
                prob_entry["pass_at_k"].setdefault(str(k), {})[ind] = pk
        per_problem[name] = prob_entry

    summary = {
        ind: {
            k: (sum(vals) / len(vals) if vals else 0.0)
            for k, vals in kmap.items()
        }
        for ind, kmap in per_indicator.items()
    }
    return {
        "per_indicator": summary,
        "per_problem": per_problem,
        "n_problems": len(per_problem_samples),
    }


def render_report_md(agg, k_list, indicator_keys, meta):
    lines = ["# pass@k / Fast@X report", ""]
    for key, val in meta.items():
        lines.append(f"- **{key}**: {val}")
    lines.append(f"- **problems**: {agg['n_problems']}")
    lines.append("")
    header = "| indicator | " + " | ".join(f"pass@{k}" for k in k_list) + " |"
    sep = "|" + "---|" * (len(k_list) + 1)
    lines.append(header)
    lines.append(sep)
    for ind in indicator_keys:
        row = [ind] + [f"{agg['per_indicator'][ind][k]:.3f}" for k in k_list]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Generation (calls the model) + orchestration.
# ---------------------------------------------------------------------------
def _sample_path(out, name, i):
    return os.path.join(out, "samples", f"{name}__s{i}.json")


def _load_problems(path, limit):
    probs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return probs[:limit] if limit else probs


def generate_samples(problems, out, num_samples, goal, max_rounds, resume,
                     ask_fn, eval_fn, retrieve_fn, system):
    os.makedirs(os.path.join(out, "samples"), exist_ok=True)
    for p in problems:
        name = p["name"]
        for i in range(num_samples):
            path = _sample_path(out, name, i)
            if resume and os.path.exists(path):
                print(f"    [{name} s{i}] skip (exists)", flush=True)
                continue
            print(f"=== {name} sample {i+1}/{num_samples} ===", flush=True)
            res = run_problem(p, ask_fn, eval_fn, retrieve_fn,
                              goal=goal, max_rounds=max_rounds, system=system)
            json.dump(res, open(path, "w", encoding="utf-8"), indent=2)


def collect_samples(problems, out, fast_thresholds):
    """Read every sample file back and compute its indicators. Returns
    {problem_name: [indicator_dict, ...]}."""
    per_problem = defaultdict(list)
    sample_dir = os.path.join(out, "samples")
    if not os.path.isdir(sample_dir):
        return per_problem
    names = {p["name"] for p in problems} if problems else None
    for fname in sorted(os.listdir(sample_dir)):
        if not fname.endswith(".json") or "__s" not in fname:
            continue
        name = fname.rsplit("__s", 1)[0]
        if names is not None and name not in names:
            continue
        res = json.load(open(os.path.join(sample_dir, fname), encoding="utf-8"))
        per_problem[name].append(trajectory_indicators(res, fast_thresholds))
    return per_problem


def add_args(parser):
    parser.add_argument("--problems",
                        default=os.path.join(EXP, "problems", "problems_L2_100.jsonl"))
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--num-samples", type=int, default=8,
                        help="N independent trajectories per problem (n for pass@k)")
    parser.add_argument("--goal", choices=["correct", "fast"], default="fast")
    parser.add_argument("--max-rounds", type=int, default=8,
                        help="rounds per trajectory (the within-sample feedback budget)")
    parser.add_argument("--k-list", default="1,8",
                        help="comma-separated k for pass@k (e.g. 1,8)")
    parser.add_argument("--fast-thresholds", default="1.0,1.2",
                        help="comma-separated speedup thresholds for Fast@X")
    parser.add_argument("--out-dir", default="results/passk_eval")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="skip generation; only read existing samples and report")
    parser.add_argument("--no-resume", action="store_true",
                        help="regenerate samples even if a sample file exists")
    return parser


def _parse_int_list(text):
    return [int(x) for x in str(text).replace("[", "").replace("]", "").split(",") if x.strip()]


def _parse_float_list(text):
    return [float(x) for x in str(text).replace("[", "").replace("]", "").split(",") if x.strip()]


def main():
    a = add_args(argparse.ArgumentParser()).parse_args()
    out = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(EXP, a.out_dir)
    os.makedirs(out, exist_ok=True)

    # Clamp reported k to the sample count and dedupe: pass_at_k_unbiased clamps
    # k=min(k,n) internally, so an unclamped k>num_samples would compute pass@n
    # but mislabel the column (e.g. "pass@8" for 4 samples). (--aggregate-only
    # uses --num-samples as the intended N; pass it if it differs from generation.)
    k_list = sorted({min(k, a.num_samples) for k in _parse_int_list(a.k_list)})
    fast_thresholds = resolve_thresholds(_parse_float_list(a.fast_thresholds))
    indicator_keys = list(dict.fromkeys(
        ["correctness", "correctness_functional"]
        + [fast_at_key(x) for x in fast_thresholds]))
    problems = _load_problems(a.problems, a.limit)

    if not a.aggregate_only:
        from geak.run_set import ask_fn, make_eval_fn, retrieve, SYSTEM
        eval_fn = make_eval_fn()
        n_traj = len(problems) * a.num_samples
        print(f"[passk] {len(problems)} problems x {a.num_samples} samples = "
              f"{n_traj} trajectories (goal={a.goal}, max_rounds={a.max_rounds}); "
              f"k={k_list}, Fast@{list(fast_thresholds)}", flush=True)
        generate_samples(problems, out, a.num_samples, a.goal, a.max_rounds,
                         resume=not a.no_resume, ask_fn=ask_fn, eval_fn=eval_fn,
                         retrieve_fn=retrieve, system=SYSTEM)

    per_problem_samples = collect_samples(problems, out, fast_thresholds)
    agg = aggregate_pass_at_k(per_problem_samples, k_list, indicator_keys)

    meta = {"problem_set": os.path.basename(a.problems), "goal": a.goal,
            "max_rounds": a.max_rounds, "num_samples": a.num_samples,
            "eval_backend": os.environ.get("EVAL_BACKEND", "local_gpu"),
            "model": os.environ.get("OPUS_MODEL", "opus")}

    json.dump({"meta": meta, "k_list": k_list,
               "fast_thresholds": list(fast_thresholds), **agg},
              open(os.path.join(out, "report.json"), "w", encoding="utf-8"), indent=2)
    md = render_report_md(agg, k_list, indicator_keys, meta)
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(md)
    print(md, flush=True)
    print(f"[passk] wrote {os.path.join(out, 'report.json')} and report.md", flush=True)


if __name__ == "__main__":
    main()
