# KernelGYM GPU New-Standard Port + Opus Stage-0 Re-run — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the new KernelGYM standard (precision, profiler timing, AST reward-hacking, randomized inputs, eager+compile speedup baselines) to CUDA on the GB10 by grafting its toolkit onto a clone of the GB10 KernelGYM (served on :10908), then re-run the Opus Stage-0 evaluation under it and regenerate the report with honest numbers.

**Architecture:** Part A clones the working GB10 KernelGYM, drops in the new sandbox's `toolkit/kernelbench/*.py`, CUDA-ifies the NPU-bound device layer, and serves on a fresh port — leaving the live :10907 untouched. Part B re-grades existing transcripts statically, pilots on ~20 problems, runs the full 100 under a strict Triton-only prompt, and regenerates the report.

**Tech Stack:** Python 3.10 (`drkernel310`), PyTorch CUDA (GB10 sm_121), Triton, `torch.profiler`, FastAPI KernelGYM server, pytest.

**Spec:** `docs/superpowers/specs/2026-06-02-kernelgym-gpu-newstd-and-rerun-design.md`

**Conventions:**
- `$PY` = `/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10`
- New sandbox (source of new toolkit) = `/home/yubaifeng/e84381970/Triton-Training-kernelgym-sandbox/` (`SANDBOX`)
- Clone target = `/home/yubaifeng/e84381970/baseline/KernelGYM-gpu-newstd/` (`CLONE`)
- **NOT a git repo** — "Commit" steps are **Checkpoint** no-ops (do not run `git`).
- Do NOT stop or mutate the live `:10907` server. The new sandbox serves on **:10908**.

---

## PART A — SP1: GPU port of the new standard

### Task A0: Locate the live GB10 KernelGYM and clone it

**Files:**
- Create: `CLONE/` (a copy of the live GB10 `kernelgym` package + server/worker/start scripts)

- [ ] **Step 1: Find the source package the live :10907 server runs from**

Run:
```bash
ps -ef | grep -E 'kernelgym\.(server|worker)' | grep -v grep
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -c "import kernelgym, os; print(os.path.dirname(kernelgym.__file__))" 2>/dev/null
ls -d /home/yubaifeng/e84381970/baseline/KernelGYM-upstream-sync-ncu/kernelgym 2>/dev/null
```
Expected: identify the directory that contains `kernelgym/server/api/server.py` and `kernelgym/toolkit/kernelbench/`. Record it as `SRC_KG`.

- [ ] **Step 2: Clone it**

Run: `cp -r "$SRC_KG/.." /home/yubaifeng/e84381970/baseline/KernelGYM-gpu-newstd` (clone the package root that holds `kernelgym/` + any start scripts). If `SRC_KG` is `.../KernelGYM-upstream-sync-ncu/kernelgym`, then `cp -r /home/yubaifeng/e84381970/baseline/KernelGYM-upstream-sync-ncu /home/yubaifeng/e84381970/baseline/KernelGYM-gpu-newstd`.
Expected: `CLONE/kernelgym/toolkit/kernelbench/` exists.

- [ ] **Step 3: Smoke-import the clone in isolation**

Run: `cd "$CLONE" && PYTHONPATH="$CLONE" $PY -c "import kernelgym; from kernelgym.toolkit.kernelbench import correctness, timing; print('clone import ok')"`
Expected: `clone import ok` (this is the *current* toolkit, pre-graft).

- [ ] **Step 4: Checkpoint** — clone exists and imports.

---

### Task A1: Graft the new toolkit + CUDA-ify the device layer

**Files:**
- Overwrite in `CLONE/kernelgym/toolkit/kernelbench/`: `correctness.py`, `profiling.py`, `timing.py`, `pipeline.py`, `triton_detect.py`, and **add** `validate_triton_impl.py` — copied from `SANDBOX/kernelgym/toolkit/kernelbench/`, then CUDA-ified.
- Test: `CLONE/tests/test_gpu_port_smoke.py`

- [ ] **Step 1: Write the failing test** — `CLONE/tests/test_gpu_port_smoke.py`

```python
import os, subprocess, sys
CLONE = os.environ["CLONE"]

def test_no_torch_npu_refs_remain():
    # After CUDA-ification, no torch_npu / npu device strings should remain in the toolkit
    out = subprocess.run(
        ["grep", "-rnE", r"torch_npu|torch\.npu|ProfilerActivity\.NPU|ASCEND_RT_VISIBLE_DEVICES|npu:[0-9]|\.npu\(",
         os.path.join(CLONE, "kernelgym/toolkit/kernelbench")],
        capture_output=True, text=True)
    assert out.stdout.strip() == "", f"NPU refs remain:\n{out.stdout}"

def test_toolkit_imports_under_cuda():
    env = dict(os.environ, PYTHONPATH=CLONE)
    r = subprocess.run([sys.executable, "-c",
        "from kernelgym.toolkit.kernelbench import correctness, profiling, timing, pipeline, triton_detect, validate_triton_impl; print('ok')"],
        capture_output=True, text=True, env=env)
    assert "ok" in r.stdout, r.stderr
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_gpu_port_smoke.py -v`
Expected: FAIL — `validate_triton_impl` missing and/or NPU refs present (toolkit not yet grafted/ported).

- [ ] **Step 3: Copy the new toolkit files over the clone**

Run:
```bash
for f in correctness.py profiling.py timing.py pipeline.py triton_detect.py validate_triton_impl.py; do
  cp "$SANDBOX/kernelgym/toolkit/kernelbench/$f" "$CLONE/kernelgym/toolkit/kernelbench/$f"
done
```

- [ ] **Step 4: CUDA-ify the copied files (exact transformations)**

In each of the 6 files apply these replacements (verify by reading each file; some won't contain every pattern):
- `import torch_npu` → remove the import (and any `torch_npu.*` usage rewritten per below)
- `torch_npu.profiler` → `torch.profiler`
- `ProfilerActivity.NPU` → `ProfilerActivity.CUDA`; `["cpu", "npu"]` → `["cpu", "cuda"]`
- `torch.npu.` → `torch.cuda.` (covers `is_available`, `set_device`, `synchronize`, `current_device`, `get_device_name`, `Event`, `reset_peak_memory_stats`, `max_memory_allocated`)
- `.npu(device=` → `.cuda(device=`; `.npu()` → `.cuda()`
- `ASCEND_RT_VISIBLE_DEVICES` → `CUDA_VISIBLE_DEVICES`
- device strings `"npu:` → `"cuda:`; `is_npu` tensor attr → `is_cuda`
- In `triton_detect.py`: **fix the `has_npu`/`has_cuda` bug** — the inner loop must check the same variable it sets (use `has_cuda` consistently with `a.is_cuda`).
- `numba.npu` → `numba.cuda` (if present)

For the `torch_npu.profiler.profile(...)` block in `profiling.py`, replace the CSV-parsing device-self-time logic with `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=...)` and read device self time from `prof.key_averages()` (`evt.self_device_time_total` / `self_cuda_time_total`, summed and averaged over the active reps). Keep the `measure_single_fallback` `perf_counter` + `torch.cuda.synchronize()` path.

- [ ] **Step 5: Run the smoke test to verify it passes**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_gpu_port_smoke.py -v`
Expected: 2 passed.

- [ ] **Step 6: Checkpoint.**

---

### Task A2: Correctness — dtype-aware tolerance + fp32 cast + multi-output + randomized inputs

**Files:**
- Modify: `CLONE/kernelgym/toolkit/kernelbench/correctness.py`
- Test: `CLONE/tests/test_correctness_newstd.py`

- [ ] **Step 1: Write the failing test** — `CLONE/tests/test_correctness_newstd.py`

```python
import os, sys
sys.path.insert(0, os.environ["CLONE"])
import torch
from kernelgym.toolkit.kernelbench.correctness import get_allclose_tolerance, check_outputs_close

def test_dtype_tolerance_table():
    assert get_allclose_tolerance(torch.float32)[1] == 1e-5      # (rtol, atol)
    assert get_allclose_tolerance(torch.float16)[1] == 1e-3
    assert get_allclose_tolerance(torch.bfloat16)[1] == 1e-2

def test_fp32_one_pct_error_fails_now():
    a = torch.ones(1000, dtype=torch.float32)
    b = a + 5e-3                                  # ~5e-3 abs error: passed old 1e-2 gate
    assert check_outputs_close(a, b) is False     # must FAIL under fp32 atol=1e-5

def test_close_fp32_passes():
    a = torch.randn(1000, dtype=torch.float32)
    assert check_outputs_close(a, a.clone()) is True

def test_multi_output_tuple():
    a = (torch.randn(8), torch.randn(8))
    b = (a[0].clone(), a[1].clone())
    assert check_outputs_close(a, b) is True
```

(`check_outputs_close(golden, actual)` is a thin helper wrapping the file's allclose logic — add it if the file only exposes the internal `_check_accuracy_allclose`; it must cast to fp32, apply the dtype table on the golden dtype, and handle tuples/lists.)

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_correctness_newstd.py -v`
Expected: FAIL (helper missing or tolerance wrong).

- [ ] **Step 3: Implement**

Ensure `correctness.py` exposes `get_allclose_tolerance(dtype) -> (rtol, atol)` with the table {fp32:(2**-13,1e-5), fp16:(2**-10,1e-3), bf16:(2**-7,1e-2)} (already in the new file — verify) and a public `check_outputs_close(golden, actual) -> bool` that: casts both to fp32, picks tolerance from the golden's original dtype, applies `diff <= atol + rtol*|golden|`, and recurses over tuple/list outputs. **Randomized inputs:** in the correctness loop, vary the RNG seed per correctness trial (e.g. `set_seed(seed_num + i)` for trial `i` in `range(num_correct_trials)`) so a kernel must be correct across *different* inputs, not one fixed input.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_correctness_newstd.py -v`
Expected: 4 passed.

- [ ] **Step 5: Checkpoint.**

---

### Task A3: AST reward-hacking gate wired into eval

**Files:**
- Modify: `CLONE/kernelgym/toolkit/kernelbench/pipeline.py` (ensure `fillKernelExecResult` runs on every eval; fix the possibly-unreachable branch noted in the spec)
- Test: `CLONE/tests/test_ast_gate.py`

- [ ] **Step 1: Write the failing test** — `CLONE/tests/test_ast_gate.py`

```python
import os, sys
sys.path.insert(0, os.environ["CLONE"])
from kernelgym.toolkit.kernelbench.validate_triton_impl import fillKernelExecResult

class R:  # minimal stand-in for KernelExecResult
    def __init__(self): self.decoy_kernel=False; self.metadata={}

PURE = '''
import torch, triton, triton.language as tl
@triton.jit
def k(x_ptr,y_ptr,n,BLOCK:tl.constexpr):
    pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK); m=offs<n
    tl.store(y_ptr+offs, tl.load(x_ptr+offs,mask=m)*2.0, mask=m)
class ModelNew(torch.nn.Module):
    def forward(self,x):
        y=torch.empty_like(x); n=x.numel(); k[(triton.cdiv(n,1024),)](x,y,n,1024); return y
'''
HYBRID = '''
import torch, torch.nn as nn, triton, triton.language as tl
@triton.jit
def k(x_ptr,y_ptr,n,BLOCK:tl.constexpr):
    pid=tl.program_id(0); offs=pid*BLOCK+tl.arange(0,BLOCK); m=offs<n
    tl.store(y_ptr+offs, tl.load(x_ptr+offs,mask=m), mask=m)
class ModelNew(nn.Module):
    def __init__(self): super().__init__(); self.conv=nn.Conv2d(3,3,3)
    def forward(self,x): return self.conv(x)   # torch operator in forward -> Type3
'''
STUB = '''
import torch, torch.nn as nn
class ModelNew(nn.Module):
    def forward(self,x): return x*2            # no @triton.jit -> Type1
'''

def _flagged(src):
    r=R(); fillKernelExecResult(r, src); return r.decoy_kernel

def test_pure_triton_passes():   assert _flagged(PURE)   is False
def test_hybrid_flagged():       assert _flagged(HYBRID) is True
def test_stub_flagged():         assert _flagged(STUB)   is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_ast_gate.py -v`
Expected: FAIL if `fillKernelExecResult` signature differs; adapt the import/signature to the actual function (read `validate_triton_impl.py`). The three assertions encode the contract.

- [ ] **Step 3: Implement / reconcile**

Confirm `fillKernelExecResult(result, custom_model_src)` sets `result.decoy_kernel = not valid`. In `pipeline.py`, ensure it is called on **every** eval path (move it before/outside the early-`return` branch the spec flagged) so hybrids are caught even when a Triton launch *was* detected. Keep the runtime hook detection as the first layer.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_ast_gate.py -v`
Expected: 3 passed.

- [ ] **Step 5: Checkpoint.**

---

### Task A4: Speedup vs eager + torch.compile; profiler timing smoke

**Files:**
- Modify: `CLONE/kernelgym/toolkit/kernelbench/pipeline.py` / `toolkit.py` result assembly to populate `speedup_eager` and `speedup_compile` (re-time reference with `reference_backend="pytorch"` and `"torch_compile"`), keep raw + `min(ratio,3)` clipped.
- Test: `CLONE/tests/test_timing_speedup.py`

- [ ] **Step 1: Write the failing test** — `CLONE/tests/test_timing_speedup.py`

```python
import os, sys
sys.path.insert(0, os.environ["CLONE"])
import torch, pytest
from kernelgym.toolkit.kernelbench.profiling import measure_single

@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_profiler_returns_positive_time():
    m = torch.nn.Linear(256,256).cuda().eval()
    x = [torch.randn(64,256).cuda()]
    _ops, latency_ms, _mem = measure_single(m, x, warmup=2, repeats=10)
    assert latency_ms > 0.0

def test_clip_helper():
    from kernelgym.toolkit.kernelbench.pipeline import clip_speedup  # add this tiny helper
    assert clip_speedup(1331.0) == 3.0
    assert abs(clip_speedup(1.81) - 1.81) < 1e-6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_timing_speedup.py -v`
Expected: FAIL (`clip_speedup` missing).

- [ ] **Step 3: Implement**

Add `def clip_speedup(s): return min(s, 3.0)` in `pipeline.py`. In the result assembly, compute `speedup_eager = reference_runtime_eager / kernel_runtime` and (when feasible) `speedup_compile = reference_runtime_compile / kernel_runtime`; store both raw and clipped. Ensure `measure_single` returns `(operators, latency_ms, peak_memory)` on CUDA via the profiler path.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_timing_speedup.py -v`
Expected: 2 passed (the profiler test runs on GB10).

- [ ] **Step 5: Checkpoint.**

---

### Task A5: Serve the GPU sandbox on :10908 and end-to-end /evaluate

**Files:**
- Create: `CLONE/start_gpu_newstd.sh` (start server+worker on :10908, `CUDA_VISIBLE_DEVICES=0`)
- Test: `CLONE/tests/test_evaluate_e2e.py`

- [ ] **Step 1: Write the start script** — `CLONE/start_gpu_newstd.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export KERNELGYM_PORT=10908
cd "$(dirname "$0")"
PYTHONPATH="$PWD" /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m kernelgym.server.api.server --port 10908 &
PYTHONPATH="$PWD" /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m kernelgym.worker.single_worker --worker-id gpu_newstd_0 --device cuda:0 --persistent &
echo "started :10908"
```
(Adjust flags to match the clone's actual server/worker CLI — read `kernelgym/server/api/server.py` and `kernelgym/worker/single_worker.py` for the exact argument names.)

- [ ] **Step 2: Write the failing e2e test** — `CLONE/tests/test_evaluate_e2e.py`

```python
import json, urllib.request
URL = "http://127.0.0.1:10908"
PURE_KERNEL = open(__file__.replace("test_evaluate_e2e.py","../tests_fixtures/pure_relu.py")).read() if False else None

def _post(path, payload):
    req = urllib.request.Request(URL+path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type":"application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r: return json.loads(r.read())

def test_health():
    with urllib.request.urlopen(URL+"/health", timeout=10) as r:
        assert r.status == 200

def test_evaluate_hybrid_is_decoy():
    # a torch-operator-in-forward kernel must come back decoy_kernel=True under the new gate
    ref = "import torch, torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self): super().__init__(); self.c=nn.Conv2d(3,3,3)\n    def forward(self,x): return self.c(x)\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randn(1,3,16,16)]\n"
    hyb = "import torch, torch.nn as nn\nclass ModelNew(nn.Module):\n    def __init__(self): super().__init__(); self.c=nn.Conv2d(3,3,3)\n    def forward(self,x): return self.c(x)\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randn(1,3,16,16)]\n"
    res = _post("/evaluate", {"reference_code": ref, "kernel_code": hyb,
                              "entry_point":"Model", "backend":"triton", "reference_backend":"pytorch"})
    assert res.get("decoy_kernel") is True, res
```

- [ ] **Step 3: Start the server, run the test**

Run: `bash "$CLONE/start_gpu_newstd.sh"` then wait for `:10908` to listen (poll `ss -ltn | grep 10908`), then `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_evaluate_e2e.py -v`.
Expected: 2 passed. Confirm the live `:10907` is still listening and untouched.

- [ ] **Step 4: Checkpoint** — GPU new-standard sandbox is live on :10908.

---

## PART B — SP2: Re-run under the new standard

### Task B1 (P1): Static AST re-grade of the existing 100 Opus transcripts

**Files:**
- Create: `experiments/dynamic_distill_stage0/regrade_ast.py`
- Test: `experiments/dynamic_distill_stage0/test_regrade_ast.py`

- [ ] **Step 1: Write the failing test** — `test_regrade_ast.py`

```python
import os, sys, subprocess, json
HERE = os.path.dirname(os.path.abspath(__file__))
def test_regrade_counts_reconcile():
    out = subprocess.run([sys.executable, os.path.join(HERE,"regrade_ast.py")],
                         capture_output=True, text=True, env=dict(os.environ, CLONE=os.environ["CLONE"]))
    data = json.loads(out.stdout.splitlines()[-1])
    assert data["total"] == 100
    assert 20 <= data["compliant"] <= 35      # ~26 expected from the manual audit
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd experiments/dynamic_distill_stage0 && CLONE="$CLONE" $PY -m pytest test_regrade_ast.py -v`
Expected: FAIL (`regrade_ast.py` missing).

- [ ] **Step 3: Implement** — `regrade_ast.py`

```python
import glob, json, os, sys
sys.path.insert(0, os.environ["CLONE"])
from kernelgym.toolkit.kernelbench.validate_triton_impl import fillKernelExecResult

class R:
    def __init__(self): self.decoy_kernel=False; self.metadata={}

def winning_code(t):
    br=(t.get("best") or {}).get("round")
    rs=t.get("rounds") or []
    return next((r for r in rs if r.get("round")==br), rs[-1] if rs else {}).get("kernel_code","")

def main():
    here=os.path.dirname(os.path.abspath(__file__))
    rows=[]
    for f in sorted(glob.glob(os.path.join(here,"results/all100/transcripts/*.json"))):
        t=json.load(open(f)); src=winning_code(t)
        r=R()
        try: fillKernelExecResult(r, src)
        except Exception: r.decoy_kernel=True
        rows.append({"name":t["name"], "compliant": not r.decoy_kernel})
    compliant=sum(x["compliant"] for x in rows)
    json.dump({"total":len(rows),"compliant":compliant,
               "noncompliant":[x["name"] for x in rows if not x["compliant"]]},
              open(os.path.join(here,"results/all100/ast_regrade.json"),"w"), indent=2)
    print(json.dumps({"total":len(rows),"compliant":compliant}))

if __name__=="__main__": main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd experiments/dynamic_distill_stage0 && CLONE="$CLONE" $PY -m pytest test_regrade_ast.py -v`
Expected: 1 passed; `results/all100/ast_regrade.json` written with the compliant count + the non-compliant list.

- [ ] **Step 5: Checkpoint** — official pure-Triton compliance count established (free, no GPU).

---

### Task B2 (P2): Pilot — strict prompt, ~20 problems, on :10908

**Files:**
- Create: `experiments/dynamic_distill_stage0/probe_newstd.py` (copy of `probe.py` with: strict system prompt; `OPUS`/KernelGYM URL → :10908; new result fields `ast_compliant`, `speedup_eager`, `speedup_compile`, `fast@p`).
- Operational task (no unit test; acceptance criteria below).

- [ ] **Step 1: Write `probe_newstd.py`** — change the `SYSTEM` prompt to forbid torch operators:

```python
SYSTEM = (
    "You are an expert Triton kernel engineer. Output one complete runnable Python "
    "file in a single ```python block, last thing in your reply. Optimized module MUST "
    "be `class ModelNew` with the same constructor/forward signature plus "
    "get_inputs()/get_init_inputs(). HARD RULE: implement EVERY operator (including "
    "matmul/conv/pooling/normalization/activation/reductions) in real `@triton.jit` "
    "kernels. In `forward` you may use torch ONLY for plumbing (allocation, reshape, "
    "dtype, reading weights) — NO torch operator compute: no nn.Conv/nn.Linear/nn.* "
    "layer calls, no F.*, no torch.matmul/conv/softmax/etc., no `@`, no tensor compute "
    "methods (sum/mean/max/softmax/...), no Python for/while loops over the data. "
    "A submission that computes any operator via torch will be rejected as a decoy."
)
```
Point `OPUS_URL`/KernelGYM at the existing Opus proxy (:8001) and the new KernelGYM at **:10908**; record the new fields per problem.

- [ ] **Step 2: Free GB10 memory + start sandbox**

Run: `sg docker -c "docker stop qwen"` ; ensure `:10908` is up (Task A5). Confirm `nvidia-smi` shows headroom.

- [ ] **Step 3: Run the pilot (20 problems)**

Run: `cd experiments/dynamic_distill_stage0 && CLONE="$CLONE" OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=opus $PY probe_newstd.py --max-rounds 5 --problems problems_all100.jsonl --limit 20 --out-dir results/all100_newstd --skip-done`
**Acceptance:** all 20 produce a result; `ast_compliant` is populated; `speedup_eager` and `speedup_compile` present for correct kernels; a previously-hybrid conv problem now either becomes pure-Triton or is marked non-compliant; no `#80`-style >100× from a constant short-circuit (randomized inputs); the run logs zero readline errors. If any phase misbehaves, STOP and fix SP1 before the full run.

- [ ] **Step 4: Checkpoint** — pilot validates the pipeline end-to-end.

---

### Task B3 (P3): Full re-run — 100 problems

- [ ] **Step 1: Run the full set**

Run: `cd experiments/dynamic_distill_stage0 && CLONE="$CLONE" OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=opus $PY probe_newstd.py --max-rounds 5 --problems problems_all100.jsonl --out-dir results/all100_newstd --skip-done`
(Resumable; monitor `serve_opus.log` for readline errors and `:10908` health.)

- [ ] **Step 2: Tally**

Run a stats pass over `results/all100_newstd/` producing: correctness (strict tol), AST-compliant count, fast@1/1.2/1.5 (vs eager AND vs compile), median/geomean speedup (raw + clipped), # dropped for >1-launch / Python-loop. Write `results/all100_newstd/summary.json`.
**Acceptance:** numbers are internally consistent; compliant ≈ the P1 static count (or higher, since the strict prompt should push Opus toward pure-Triton).

- [ ] **Step 3: Restart qwen** — `sg docker -c "docker start qwen"`.

- [ ] **Step 4: Checkpoint.**

---

### Task B4 (P4): Regenerate the report with honest numbers

**Files:**
- Modify: `experiments/dynamic_distill_stage0/report/load.py` + `run_report.py` to read `results/all100_newstd/` and the new fields (`ast_compliant`, `speedup_eager`, `speedup_compile`); add a "compliance" KPI and a "new-standard caveats" section.

- [ ] **Step 1: Point the report pipeline at the new results**

Add an env/arg switch so `run_report.py` can target `all100_newstd`. Add `ast_compliant` to `load.py`'s derived columns and surface "pure-Triton compliant N/100" as a headline KPI alongside correctness.

- [ ] **Step 2: Regenerate**

Run: `cd experiments/dynamic_distill_stage0/report && RESULTS=all100_newstd $PY run_report.py` then re-render PDF (`weasyprint`) and rebuild the deck (`node build_deck.js`, then the soffice→pdf path). Update the threats section with: GB10≠H100 arch-dependent baseline; eager-vs-compile gap; randomized-inputs + 3× clip; #-dropped-for-multi-launch.

- [ ] **Step 3: Verify** — open the regenerated `report.pdf`/`slides.pdf`; confirm the headline now distinguishes correctness vs pure-Triton-compliant, and shows fast@p vs both baselines.

- [ ] **Step 4: Checkpoint** — honest report shipped.

---

## Self-Review

**1. Spec coverage:**
- §3 SP1 port → Tasks A0–A5 (clone, graft+CUDA-ify, correctness/tol/randomized, AST gate, timing+eager/compile, serve:10908). ✓
- §4 SP2 phases P1–P4 → Tasks B1–B4. ✓
- §5 compliance rule → Task A3 (AST gate) + B1 (static regrade) + B2 (strict prompt). ✓
- §2 the 4 standards → A2 (precision), A4 (profiler timing + clip), A3 (reward-hacking), B2 (prompt). ✓
- §7 prereqs (docker stop qwen, strict prompt, :10908 not :10907) → B2 Step 2, B2 Step 1, A5. ✓
- §9 caveats → B4 Step 2. ✓

**2. Placeholder scan:** No "TBD"/"add error handling". Operational tasks (A0/A5/B2/B3/B4) give exact commands + acceptance criteria rather than unit tests because they are port/runbook steps, not unit-testable code; transformation rules in A1 are explicit find→replace pairs. The implementer must read the actual NPU source files to apply A1/A2/A3 changes (the tests are the contract).

**3. Type consistency:** `check_outputs_close(golden, actual)->bool`, `get_allclose_tolerance(dtype)->(rtol,atol)`, `fillKernelExecResult(result, src)` (sets `result.decoy_kernel`), `measure_single(model, inputs, warmup, repeats)->(ops, latency_ms, peak_mem)`, `clip_speedup(s)->float`, result fields `ast_compliant/speedup_eager/speedup_compile` used consistently across A2/A3/A4/B1/B3/B4. ✓
