# pass@k / Fast@X evaluation (Opus+CC pipeline)

Adopts the drkernel-verl RL-side validation metric on the teacher side so the
two are directly comparable. Metric core (`distill/geak/metrics/`) is **ported
verbatim** from `verl-project/uni-agent` (drkernel recipe):
`pass_at_k_unbiased` and `compute_fast_at_indicators`.

## What one "sample" is
A **full multi-round GEAK trajectory** (one `run_problem` with `goal`/`max_rounds`),
matching drkernel-verl's multi-turn sample semantics. For pass@k we draw **N
independent** trajectories per problem (`--num-samples`, the `n` in pass@k).

Two axes, kept separate:
- **k** (pass@k) = number of *independent* trajectories.
- **max_rounds** = the *within-trajectory* feedback budget (analog of the RL
  recipe's `MAX_TURN`).

## Indicators (each reported at every k)
| indicator | definition (best turn of the trajectory) |
|---|---|
| `correctness` | strict pass: correct **AND** pure-Triton |
| `correctness_functional` | numerically correct on any turn (decoy allowed) |
| `Fast@X` | strict pass **AND** best-turn speedup ≥ X (default X ∈ {1.0, 1.2}) |

`Fast@X` gates on strict correctness (a fast decoy is not a real kernel here),
consistent with drkernel-verl's decoy-detection-on validation.

## Estimator
`pass@k = 1 − C(n−c,k)/C(n,k)` (Chen et al. 2021), per problem then
macro-averaged across problems. `k=1` → per-sample success rate `c/n`;
`k≥n` → naive any-of-n.

## Usage
```bash
# generate N trajectories/problem + aggregate (needs the proxy + KernelGYM up)
OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=glm-5.2 \
  python -m geak.run_eval_passk --problems problems/problems_L2_100.jsonl \
  --limit 4 --num-samples 8 --max-rounds 8 --k-list 1,8 \
  --fast-thresholds 1.0,1.2 --out-dir results/passk_probe

# re-aggregate existing samples only (no model calls)
python -m geak.run_eval_passk --aggregate-only --out-dir results/passk_probe
```

Outputs `report.json` (full per-problem breakdown) and `report.md` (summary
table). Generation is resumable: one JSON per `(problem, sample)` under
`<out>/samples/`; existing files are skipped unless `--no-resume`.

**Cost:** N full agentic trajectories per problem. pass@8 over 100 problems at
`max_rounds=8` is up to `100·8·8` Claude Code sessions — start with `--limit`
and the local GPU backend (`:10908`), not the NPU relay.
