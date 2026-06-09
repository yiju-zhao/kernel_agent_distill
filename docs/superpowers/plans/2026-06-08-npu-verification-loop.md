# NPU verification loop — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the GEAK generate→verify→reflect loop against the Ascend NPU sandbox for the 139 "conv not pass" problems, reusing the existing loop unchanged and routing eval through the cross-site HTTPS queue relay.

**Architecture:** GB10 runs the existing GEAK loop (Opus API) but swaps the local eval call for a `RemoteEvalClient` that enqueues to `code_queue` and waits on `result_queue`. The China server runs a thin worker that pops a task, calls its local NPU KernelGYM `/evaluate` (`:10907`), maps the `EvaluationResult` into the existing verdict-dict shape, and pushes it to `result_queue`. `geak_loop.py` and `reflector.py` are untouched.

**Tech Stack:** Python 3.10 (`$PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10`), pytest, stdlib `urllib`, the relay (`cluster/queue-relay/relay_client.py`), NPU KernelGYM (`sandbox/npu-kernelgym/`, FastAPI `:10907`, Triton-on-Ascend).

**Machine split:** Tasks 1–4 are authored **and unit-tested on GB10** (pure logic, no NPU). Tasks 5–6 are authored/unit-tested on GB10 but **deployed to and integration-tested on the China server** (need live NPU). Task 7 is cross-site bring-up.

`$PY` and test command throughout:
```bash
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
cd /home/yubaifeng/e84381970/drkernel-lab/distill   # for GB10 geak tests
```

---

## File structure

| File | Machine | Responsibility |
|---|---|---|
| `distill/geak/make_npu_problems.py` | GB10 | convert `data/drkernel_python_conv_not_pass/*.py` → `distill/problems_npu_conv.jsonl` (run_set format) |
| `distill/problems_npu_conv.jsonl` | GB10 | generated problem set (artifact) |
| `distill/geak/remote_eval_client.py` | GB10 | `RemoteEvalClient.evaluate(...)` — enqueue/wait via relay; verdict-dict shape |
| `distill/geak/run_set.py` (modify) | GB10 | `EVAL_BACKEND=npu_remote` switch at the `eval_fn` seam |
| `sandbox/npu-kernelgym/npu_verify/mapper.py` | China (tested on GB10) | pure `map_evaluation_result(ev)->verdict` |
| `sandbox/npu-kernelgym/npu_verify_worker.py` | China | dequeue→`/evaluate`→map→enqueue loop (+ testable `process_one`) |
| `sandbox/npu-kernelgym/kernelgym/toolkit/kernelbench/correctness.py` (patch) | China | surface allclose diagnostic into `metadata.correctness_detail` |
| tests under `distill/geak/tests/` and `sandbox/npu-kernelgym/npu_verify/tests/` | GB10 | unit tests |

---

## Task 1: NPU problem-set builder

**Files:**
- Create: `distill/geak/make_npu_problems.py`
- Test: `distill/geak/tests/test_make_npu_problems.py`
- Output (generated): `distill/problems_npu_conv.jsonl`

- [ ] **Step 1: Write the failing test**

```python
# distill/geak/tests/test_make_npu_problems.py
import os, json, tempfile
from geak.make_npu_problems import build_problem, build_all

REF = "import torch\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return x\n"

def test_build_problem_shape():
    p = build_problem("1082", REF)
    assert p["name"] == "1082"
    assert p["entry_point"] == "Model"
    assert p["reference_code"] == REF
    # prompt embeds the reference and asks for a Triton ModelNew on NPU
    assert "ModelNew" in p["prompt_text"]
    assert "Ascend" in p["prompt_text"] or "npu" in p["prompt_text"].lower()
    assert REF.strip() in p["prompt_text"]

def test_build_all_reads_dir(tmp_path):
    d = tmp_path / "probs"; d.mkdir()
    (d / "1082.py").write_text(REF)
    (d / "200.py").write_text(REF)
    probs = build_all(str(d))
    assert len(probs) == 2
    assert {p["name"] for p in probs} == {"1082", "200"}
    assert all("reference_code" in p and "prompt_text" in p for p in probs)
    assert [p["idx"] for p in probs] == [0, 1]   # stable enumerate order (sorted)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest geak/tests/test_make_npu_problems.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'geak.make_npu_problems'`

- [ ] **Step 3: Write minimal implementation**

```python
# distill/geak/make_npu_problems.py
"""Convert the 139 conv-not-pass reference .py files into a run_set-format JSONL.

Each .py is a KernelBench-style torch reference (class Model + get_inputs/get_init_inputs,
already NPU-adapted: device='npu', torch_npu transfer shim). We wrap each into the
{idx,name,reference_code,entry_point,prompt_text} dict run_set.py consumes.

Usage:
    $PY geak/make_npu_problems.py \
        --src ../data/drkernel_python_conv_not_pass \
        --out ../problems_npu_conv.jsonl
"""
import argparse, json, os

PROMPT_TEMPLATE = (
    "You write custom Triton kernels (running on Ascend NPU) to replace the PyTorch "
    "operators in the given architecture to get speedups. Implement `class ModelNew` with "
    "the same constructor/forward signature plus get_inputs()/get_init_inputs(). Every "
    "operator (conv, matmul, pooling, normalization, activation, reductions) MUST be a real "
    "@triton.jit kernel — torch is allowed ONLY for plumbing (alloc/reshape/dtype/weights); "
    "any operator computed via torch is rejected as a decoy. Tensors live on device='npu'. "
    "Inputs are randomized, so constant-fill tricks fail correctness.\n\n"
    "Reference architecture (`Model`):\n```python\n{ref}\n```"
)


def build_problem(name: str, reference_code: str, idx: int = 0) -> dict:
    return {
        "idx": idx,
        "name": name,
        "problem_id": name,
        "data_source": "drkernel_conv_not_pass",
        "entry_point": "Model",
        "reference_code": reference_code,
        "prompt_text": PROMPT_TEMPLATE.format(ref=reference_code.strip()),
    }


def build_all(src_dir: str) -> list:
    names = sorted(
        os.path.splitext(f)[0] for f in os.listdir(src_dir) if f.endswith(".py")
    )
    out = []
    for i, name in enumerate(names):
        with open(os.path.join(src_dir, name + ".py")) as fh:
            ref = fh.read()
        out.append(build_problem(name, ref, i))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    probs = build_all(a.src)
    with open(a.out, "w") as fh:
        for p in probs:
            fh.write(json.dumps(p) + "\n")
    print(f"wrote {len(probs)} problems -> {a.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `$PY -m pytest geak/tests/test_make_npu_problems.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Generate the real problem set + sanity-check**

Run:
```bash
$PY geak/make_npu_problems.py --src ../data/drkernel_python_conv_not_pass --out ../problems_npu_conv.jsonl
$PY -c "import json;ls=[json.loads(l) for l in open('../problems_npu_conv.jsonl')];print(len(ls),'probs; keys:',sorted(ls[0]))"
```
Expected: `139 probs; keys: ['data_source','entry_point','idx','name','problem_id','prompt_text','reference_code']`

- [ ] **Step 6: Commit**

```bash
git add geak/make_npu_problems.py geak/tests/test_make_npu_problems.py ../problems_npu_conv.jsonl
git commit -m "feat(npu): problem-set builder for conv-not-pass + generated problems_npu_conv.jsonl"
```

---

## Task 2: Verdict mapper (NPU EvaluationResult → GEAK verdict dict)

**Files:**
- Create: `sandbox/npu-kernelgym/npu_verify/__init__.py` (empty)
- Create: `sandbox/npu-kernelgym/npu_verify/mapper.py`
- Test: `sandbox/npu-kernelgym/npu_verify/tests/test_mapper.py` (+ empty `npu_verify/tests/__init__.py`)

Run tests from: `cd /home/yubaifeng/e84381970/drkernel-lab/sandbox/npu-kernelgym`

- [ ] **Step 1: Write the failing test**

```python
# sandbox/npu-kernelgym/npu_verify/tests/test_mapper.py
from npu_verify.mapper import map_evaluation_result

def test_compile_fail():
    v = map_evaluation_result({"compiled": False, "correctness": None, "decoy_kernel": False,
                               "metadata": {"compilation_error": "TritonError: bad ptr"}})
    assert v["compiled"] is False
    assert v["correct"] is None
    assert "bad ptr" in v["error_message"]

def test_correctness_fail_surfaces_detail():
    ev = {"compiled": True, "correctness": False, "decoy_kernel": False, "speedup": 0.0,
          "metadata": {"correctness_detail": "max_abs_err=1.2e-01 failed_close_count=37/1024 Position[5]...",
                       "max_difference": ["0.120000"]}}
    v = map_evaluation_result(ev)
    assert v["correct"] is False
    assert v["ast_compliant"] is True
    assert "max_abs_err" in v["error_message"]          # rich locality text passed through
    assert v["diff"] == {"max_abs_err": 0.12}

def test_pass_with_speedup():
    v = map_evaluation_result({"compiled": True, "correctness": True, "decoy_kernel": False,
                               "speedup": 1.8, "metadata": {}})
    assert v["correct"] is True and v["ast_compliant"] is True
    assert v["speedup"] == 1.8
    assert v["error_message"] is None

def test_decoy_sets_ast_noncompliant():
    v = map_evaluation_result({"compiled": True, "correctness": True, "decoy_kernel": True,
                               "speedup": 2.0, "metadata": {}})
    assert v["decoy_kernel"] is True
    assert v["ast_compliant"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest npu_verify/tests/test_mapper.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'npu_verify.mapper'`

- [ ] **Step 3: Write minimal implementation**

```python
# sandbox/npu-kernelgym/npu_verify/mapper.py
"""Map an NPU KernelGYM /evaluate EvaluationResult into the GEAK verdict dict
(same shape as drkernel-lab/distill/geak/eval_client.parse_response), so the GB10
reflector consumes NPU verdicts unchanged."""
from typing import Any, Dict, Optional


def _f(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def map_evaluation_result(ev: Dict[str, Any]) -> Dict[str, Any]:
    md = ev.get("metadata") or {}
    compiled = ev.get("compiled")
    correct = ev.get("correctness")
    decoy = ev.get("decoy_kernel")

    if compiled is False:
        error_message = (md.get("compilation_error") or ev.get("error_message")
                         or "Kernel compilation failed")
    elif correct is False:
        error_message = (md.get("correctness_detail") or md.get("runtime_error")
                         or md.get("correctness_issue") or ev.get("error_message")
                         or "Kernel produced incorrect results")
    else:
        error_message = ev.get("error_message")

    diff = None
    maxd = md.get("max_difference")
    if isinstance(maxd, list) and maxd:
        v = _f(maxd[-1])
        diff = {"max_abs_err": v} if v is not None else None
    elif maxd is not None:
        v = _f(maxd)
        diff = {"max_abs_err": v} if v is not None else None

    return {
        "correct": bool(correct) if correct is not None else None,
        "ast_compliant": (not decoy) if decoy is not None else None,
        "speedup": _f(ev.get("speedup")),
        "compiled": bool(compiled) if compiled is not None else None,
        "decoy_kernel": decoy,
        "error_message": error_message,
        "diff": diff,
        "ast_violations": None,
        "raw": ev,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `$PY -m pytest npu_verify/tests/test_mapper.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add npu_verify/__init__.py npu_verify/mapper.py npu_verify/tests/__init__.py npu_verify/tests/test_mapper.py
git commit -m "feat(npu): EvaluationResult -> GEAK verdict mapper (+tests)"
```

---

## Task 3: RemoteEvalClient (GB10)

**Files:**
- Create: `distill/geak/remote_eval_client.py`
- Test: `distill/geak/tests/test_remote_eval_client.py`

- [ ] **Step 1: Write the failing test** (uses a fake relay — no network)

```python
# distill/geak/tests/test_remote_eval_client.py
from geak.remote_eval_client import RemoteEvalClient

class FakeRelay:
    def __init__(self, scripted_results):
        self.code = []; self.results = list(scripted_results)
    def enqueue(self, q, item):
        (self.code if q == "code_queue" else self.results).append(item)
    def dequeue(self, q):
        if q == "result_queue" and self.results:
            return self.results.pop(0)
        return None

def test_returns_matching_verdict():
    verdict = {"correct": True, "ast_compliant": True, "speedup": 1.5, "compiled": True,
               "decoy_kernel": False, "error_message": None, "diff": None,
               "ast_violations": None, "task_id": "p_c0_abc"}
    rec = RemoteEvalClient(relay=FakeRelay([verdict]), poll=0)
    out = rec.evaluate("ref", "kernel", "p_c0_abc", "Model")
    assert out["correct"] is True and out["speedup"] == 1.5
    assert rec.relay.code[0]["task_id"] == "p_c0_abc"
    assert rec.relay.code[0]["backend"] == "triton"

def test_requeues_other_task_then_matches():
    other = {"task_id": "OTHER", "correct": False}
    mine = {"task_id": "MINE", "correct": True, "compiled": True}
    rec = RemoteEvalClient(relay=FakeRelay([other, mine]), poll=0)
    out = rec.evaluate("r", "k", "MINE", "Model")
    assert out["correct"] is True
    assert any(it.get("task_id") == "OTHER" for it in rec.relay.results) is False  # consumed+requeued+repopped eventually

def test_timeout_returns_synthetic_verdict():
    rec = RemoteEvalClient(relay=FakeRelay([]), timeout=0, poll=0)
    out = rec.evaluate("r", "k", "NOPE", "Model")
    assert out["compiled"] is None
    assert "timed out" in out["error_message"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest geak/tests/test_remote_eval_client.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'geak.remote_eval_client'`

- [ ] **Step 3: Write minimal implementation**

```python
# distill/geak/remote_eval_client.py
"""Drop-in remote replacement for geak.eval_client.evaluate: runs the kernel on the
remote NPU sandbox via the cross-site HTTPS queue relay. Same evaluate(...) signature
and same return-dict shape as eval_client.parse_response.

GB10 env: RELAY_URL=https://47.76.103.20 (direct, no proxy), RELAY_TOKEN=<token>."""
import os
import sys
import time

_RELAY_DIR = "/home/yubaifeng/e84381970/drkernel-lab/cluster/queue-relay"


class RemoteEvalClient:
    def __init__(self, relay=None, code_queue="code_queue", result_queue="result_queue",
                 timeout=1800, poll=2.0):
        if relay is None:
            if _RELAY_DIR not in sys.path:
                sys.path.insert(0, _RELAY_DIR)
            from relay_client import Relay
            relay = Relay(os.environ["RELAY_URL"], os.environ["RELAY_TOKEN"],
                          proxy=os.environ.get("https_proxy"))
        self.relay = relay
        self.code_queue = code_queue
        self.result_queue = result_queue
        self.timeout = timeout
        self.poll = poll

    def evaluate(self, reference_code, kernel_code, task_id, entry_point="Model",
                 reference_backend="pytorch"):
        self.relay.enqueue(self.code_queue, {
            "task_id": task_id,
            "reference_code": reference_code,
            "kernel_code": kernel_code,
            "entry_point": entry_point,
            "backend": "triton",
            "reference_backend": reference_backend,
        })
        deadline = time.time() + self.timeout
        while True:
            item = self.relay.dequeue(self.result_queue)
            if item is not None:
                if item.get("task_id") == task_id:
                    return item
                self.relay.enqueue(self.result_queue, item)  # not ours — put back
            if time.time() >= deadline:
                return {"correct": False, "ast_compliant": None, "speedup": None,
                        "compiled": None, "decoy_kernel": None,
                        "error_message": f"remote eval timed out after {self.timeout}s",
                        "diff": None, "ast_violations": None}
            if self.poll:
                time.sleep(self.poll)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `$PY -m pytest geak/tests/test_remote_eval_client.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add geak/remote_eval_client.py geak/tests/test_remote_eval_client.py
git commit -m "feat(npu): RemoteEvalClient — eval via the cross-site queue relay (+tests)"
```

---

## Task 4: Wire the EVAL_BACKEND switch into run_set.py

**Files:**
- Modify: `distill/geak/run_set.py` (the `eval_fn` definition, lines ~40-41)
- Test: `distill/geak/tests/test_run_set_eval_backend.py`

- [ ] **Step 1: Write the failing test**

```python
# distill/geak/tests/test_run_set_eval_backend.py
import importlib, os

def test_npu_remote_backend_uses_remote_client(monkeypatch):
    captured = {}
    class FakeREC:
        def __init__(self, *a, **k): pass
        def evaluate(self, ref, code, task_id, entry_point="Model", reference_backend="pytorch"):
            captured["called"] = task_id
            return {"correct": True, "compiled": True, "ast_compliant": True, "speedup": 1.0}
    import geak.remote_eval_client as rec_mod
    monkeypatch.setattr(rec_mod, "RemoteEvalClient", FakeREC)
    monkeypatch.setenv("EVAL_BACKEND", "npu_remote")
    rs = importlib.reload(importlib.import_module("geak.run_set"))
    fn = rs.make_eval_fn()
    out = fn("ref", "code", "tid-1", "Model")
    assert captured["called"] == "tid-1" and out["correct"] is True

def test_default_backend_uses_local_evaluate(monkeypatch):
    monkeypatch.delenv("EVAL_BACKEND", raising=False)
    import geak.eval_client as ec
    monkeypatch.setattr(ec, "evaluate", lambda *a, **k: {"correct": False, "src": "local"})
    rs = importlib.reload(importlib.import_module("geak.run_set"))
    fn = rs.make_eval_fn()
    assert fn("r", "c", "t", "Model")["src"] == "local"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `$PY -m pytest geak/tests/test_run_set_eval_backend.py -v`
Expected: FAIL — `AttributeError: module 'geak.run_set' has no attribute 'make_eval_fn'`

- [ ] **Step 3: Edit run_set.py — replace the `eval_fn` def (lines ~40-41) with a factory**

Replace:
```python
def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
    return evaluate(ref, code, task_id, entry_point, reference_backend)
```
with:
```python
def make_eval_fn():
    """Pick the eval backend: default = local GPU sandbox (:10908);
    EVAL_BACKEND=npu_remote = remote NPU sandbox via the queue relay."""
    if os.environ.get("EVAL_BACKEND") == "npu_remote":
        from geak.remote_eval_client import RemoteEvalClient
        client = RemoteEvalClient()

        def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
            return client.evaluate(ref, code, task_id, entry_point, reference_backend)
        return eval_fn

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return evaluate(ref, code, task_id, entry_point, reference_backend)
    return eval_fn
```
And in `main()` change the `run_problem(p, ask_fn, eval_fn, retrieve, ...)` call to build it once before the loop:
```python
    eval_fn = make_eval_fn()
    for p in probs:
        ...
        res = run_problem(p, ask_fn, eval_fn, retrieve,
                          n_correct=a.n_correct, m_optimize=a.m_optimize, system=SYSTEM)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `$PY -m pytest geak/tests/test_run_set_eval_backend.py -v`
Expected: PASS (2 passed). Also run the full geak suite to confirm nothing broke:
`$PY -m pytest geak/tests/ -v` → all pass.

- [ ] **Step 5: Commit**

```bash
git add geak/run_set.py geak/tests/test_run_set_eval_backend.py
git commit -m "feat(npu): EVAL_BACKEND=npu_remote switch in run_set (default unchanged)"
```

---

## Task 5: China NPU verify worker

**Files:**
- Create: `sandbox/npu-kernelgym/npu_verify_worker.py`
- Test: `sandbox/npu-kernelgym/npu_verify/tests/test_worker_process_one.py`

Worker logic is factored into a pure-ish `process_one(relay, task, eval_on_sandbox)` so it is unit-testable on GB10 with fakes; the infinite loop and real HTTP are thin wrappers.

- [ ] **Step 1: Write the failing test**

```python
# sandbox/npu-kernelgym/npu_verify/tests/test_worker_process_one.py
import npu_verify_worker as w

class FakeRelay:
    def __init__(self): self.results = []
    def enqueue(self, q, item): self.results.append((q, item))
    def dequeue(self, q): return None

def test_process_one_maps_and_enqueues():
    relay = FakeRelay()
    task = {"task_id": "T1", "reference_code": "r", "kernel_code": "k", "entry_point": "Model"}
    fake_eval = lambda t: {"compiled": True, "correctness": True, "decoy_kernel": False,
                           "speedup": 1.7, "metadata": {}}
    w.process_one(relay, task, eval_on_sandbox=fake_eval)
    q, item = relay.results[0]
    assert q == "result_queue"
    assert item["task_id"] == "T1" and item["correct"] is True and item["speedup"] == 1.7

def test_process_one_sandbox_error_still_enqueues_failure():
    relay = FakeRelay()
    def boom(t): raise RuntimeError("npu OOM")
    w.process_one(relay, {"task_id": "T2"}, eval_on_sandbox=boom)
    q, item = relay.results[0]
    assert item["task_id"] == "T2" and item["compiled"] is False
    assert "npu OOM" in item["error_message"]
```

- [ ] **Step 2: Run test to verify it fails**

Run (from `sandbox/npu-kernelgym`): `$PY -m pytest npu_verify/tests/test_worker_process_one.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'npu_verify_worker'`

- [ ] **Step 3: Write minimal implementation**

```python
# sandbox/npu-kernelgym/npu_verify_worker.py
#!/usr/bin/env python3
"""China-side NPU verification worker.

Pull kernel tasks from the relay's code_queue, evaluate on the LOCAL NPU KernelGYM
sandbox (:10907), map the verdict into the GEAK shape, push to result_queue.

Run on the China server, after the sandbox is up on :10907:
    source "$HOME/w84449419/npu_login_env.sh"      # https_proxy
    source "$HOME/eason/.relay_env"                 # RELAY_URL (nip.io) + RELAY_TOKEN
    PYTHONPATH="$HOME/eason" /home/anaconda3/bin/python3 npu_verify_worker.py
"""
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from npu_verify.mapper import map_evaluation_result

SANDBOX_URL = os.environ.get("NPU_SANDBOX_URL", "http://localhost:10907")
NUM_CORRECT = int(os.environ.get("NPU_NUM_CORRECT", "5"))
NUM_PERF = int(os.environ.get("NPU_NUM_PERF", "100"))


def eval_on_sandbox(task, timeout=1800):
    body = json.dumps({
        "task_id": task["task_id"],
        "reference_code": task["reference_code"],
        "kernel_code": task["kernel_code"],
        "entry_point": task.get("entry_point", "Model"),
        "backend": task.get("backend", "triton"),
        "num_correct_trials": NUM_CORRECT,
        "num_perf_trials": NUM_PERF,
    }).encode()
    req = urllib.request.Request(f"{SANDBOX_URL}/evaluate", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    # /evaluate returns the EvaluationResult synchronously (see README example2). If a
    # deployment returns a {task_id,status:"pending"} handle instead, poll /results here.
    return resp


def process_one(relay, task, eval_on_sandbox=eval_on_sandbox):
    tid = task.get("task_id", "?")
    try:
        ev = eval_on_sandbox(task)
        verdict = map_evaluation_result(ev)
    except Exception as e:
        verdict = {"correct": False, "ast_compliant": None, "speedup": None,
                   "compiled": False, "decoy_kernel": None,
                   "error_message": f"sandbox error: {e}", "diff": None,
                   "ast_violations": None, "raw": None}
    relay.enqueue("result_queue", {**verdict, "task_id": tid})
    print(f"[npu-worker] {tid} compiled={verdict.get('compiled')} "
          f"correct={verdict.get('correct')} speedup={verdict.get('speedup')}", flush=True)
    return verdict


def main():
    from relay_client import Relay  # PYTHONPATH=$HOME/eason
    relay = Relay(os.environ["RELAY_URL"], os.environ["RELAY_TOKEN"],
                  proxy=os.environ.get("https_proxy"))
    print(f"[npu-worker] up; sandbox={SANDBOX_URL}; polling code_queue", flush=True)
    while True:
        task = relay.dequeue("code_queue")
        if task is None:
            time.sleep(2)
            continue
        process_one(relay, task)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run (from `sandbox/npu-kernelgym`): `$PY -m pytest npu_verify/tests/test_worker_process_one.py -v`
Expected: PASS (2 passed). (`relay_client` is only imported inside `main()`, so the test needs neither relay nor network.)

- [ ] **Step 5: Commit**

```bash
git add npu_verify_worker.py npu_verify/tests/test_worker_process_one.py
git commit -m "feat(npu): China-side verify worker (dequeue->/evaluate->map->enqueue) +tests"
```

---

## Task 6: Patch correctness.py to surface the allclose diagnostic

**Files:**
- Modify: `sandbox/npu-kernelgym/kernelgym/toolkit/kernelbench/correctness.py`

This is a precise edit (no unit test — exercising it needs live NPU model runs; verified by inspection here + Task 7 integration). Two `except AssertionError as e:` blocks discard the rich message `e`.

- [ ] **Step 1: Patch `run_and_check_correctness` (~line 412-420)**

Find:
```python
                        except AssertionError as e:
                            max_diff = torch.max(torch.abs(fw_out - impl_out)).item()
                            avg_diff = torch.mean(torch.abs(fw_out - impl_out)).item()
                            metadata.setdefault("max_difference", []).append(f"{max_diff:.6f}")
                            metadata.setdefault("avg_difference", []).append(f"{avg_diff:.6f}")
                            metadata["correctness_issue"] = "Output mismatch"
                            return KernelExecResult(
                                compiled=True, correctness=False, metadata=metadata
                            )
```
Add the `correctness_detail` line:
```python
                        except AssertionError as e:
                            max_diff = torch.max(torch.abs(fw_out - impl_out)).item()
                            avg_diff = torch.mean(torch.abs(fw_out - impl_out)).item()
                            metadata.setdefault("max_difference", []).append(f"{max_diff:.6f}")
                            metadata.setdefault("avg_difference", []).append(f"{avg_diff:.6f}")
                            metadata["correctness_issue"] = "Output mismatch"
                            metadata["correctness_detail"] = str(e)[:2000]   # surface allclose diagnostic
                            return KernelExecResult(
                                compiled=True, correctness=False, metadata=metadata
                            )
```

- [ ] **Step 2: Patch `run_and_check_correctness_fornpukernel` (~line 532-540) — add detail AND fix the list-subtraction bug**

Find:
```python
                        except AssertionError as e:
                            max_diff = torch.max(torch.abs(output - output_new)).item()
                            avg_diff = torch.mean(torch.abs(output - output_new)).item()
                            metadata.setdefault("max_difference", []).append(f"{max_diff:.6f}")
                            metadata.setdefault("avg_difference", []).append(f"{avg_diff:.6f}")
                            metadata["correctness_issue"] = "Output mismatch"
                            return KernelExecResult(
                                compiled=True, correctness=False, metadata=metadata
                            )
```
Replace with (note `output`/`output_new` are lists here → use the per-tensor `fw_out`/`impl_out`):
```python
                        except AssertionError as e:
                            max_diff = torch.max(torch.abs(fw_out - impl_out)).item()
                            avg_diff = torch.mean(torch.abs(fw_out - impl_out)).item()
                            metadata.setdefault("max_difference", []).append(f"{max_diff:.6f}")
                            metadata.setdefault("avg_difference", []).append(f"{avg_diff:.6f}")
                            metadata["correctness_issue"] = "Output mismatch"
                            metadata["correctness_detail"] = str(e)[:2000]   # surface allclose diagnostic
                            return KernelExecResult(
                                compiled=True, correctness=False, metadata=metadata
                            )
```

- [ ] **Step 3: Verify the edits by inspection**

Run: `grep -n "correctness_detail" sandbox/npu-kernelgym/kernelgym/toolkit/kernelbench/correctness.py`
Expected: 2 matching lines. Also confirm `torch.abs(output - output_new)` no longer appears:
`grep -n "torch.abs(output - output_new)" sandbox/npu-kernelgym/kernelgym/toolkit/kernelbench/correctness.py` → no matches.

- [ ] **Step 4: Commit**

```bash
git add sandbox/npu-kernelgym/kernelgym/toolkit/kernelbench/correctness.py
git commit -m "fix(npu-sandbox): surface allclose diagnostic into metadata.correctness_detail; fix list-sub bug in fornpukernel"
```

---

## Task 7: Cross-site bring-up & integration (China-coordinated)

No new code. Deploy the China-side files and walk the test ladder. **The China steps run on the China server** (you/operator); GB10 steps run here.

- [ ] **Step 1: Deploy China-side files to the China server's sandbox copy**

The new/edited China files live in the GB10 repo: `sandbox/npu-kernelgym/npu_verify/` (mapper + `__init__`), `sandbox/npu-kernelgym/npu_verify_worker.py`, and the `correctness.py` patch. Transfer them to the China server's `NPU-kernelGym` working copy (paste/scp via your channel; GB10↔China have no direct link). Confirm on China:
```bash
ls npu_verify/mapper.py npu_verify_worker.py
grep -c correctness_detail kernelgym/toolkit/kernelbench/correctness.py   # -> 2
```

- [ ] **Step 2: (China) start the NPU sandbox + the worker**

```bash
source "$HOME/w84449419/npu_login_env.sh"; source "$HOME/eason/.relay_env"
# sandbox (in the NPU-kernelGym dir):
bash setup.sh && ./start_all_with_monitor.sh
curl -s http://localhost:10907/health        # sandbox alive
# worker:
PYTHONPATH="$HOME/eason" /home/anaconda3/bin/python3 npu_verify_worker.py    # leave running
```
Expected: worker prints `[npu-worker] up; ... polling code_queue`.

- [ ] **Step 3: (GB10) one-problem smoke through the loop**

```bash
PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
cd /home/yubaifeng/e84381970/drkernel-lab/distill
export RELAY_URL=https://47.76.103.20 RELAY_TOKEN=$(ssh vps 'sudo cat /opt/queue-relay/token.txt')
export EVAL_BACKEND=npu_remote OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=opus
$PY geak/run_set.py --problems ../problems_npu_conv.jsonl --limit 1 \
    --out-dir results/npu_smoke --n-correct 2 --m-optimize 0
```
Expected: GB10 generates a Triton kernel, the China worker logs `[npu-worker] <name>_c0_... compiled=… correct=…`, and `results/npu_smoke/transcripts/<name>.json` is written with per-round `eval` verdicts (incl. `error_message` text on failures). Confirms the full round-trip.

- [ ] **Step 4: (GB10) scale to ~3, then 139**

```bash
$PY geak/run_set.py --problems ../problems_npu_conv.jsonl --limit 3 --out-dir results/npu_pilot --n-correct 5 --m-optimize 2
# then full set (detached/resumable):
OPUS_URL=http://127.0.0.1:8001 OPUS_MODEL=opus EVAL_BACKEND=npu_remote RELAY_URL=https://47.76.103.20 RELAY_TOKEN=<tok> \
  setsid nohup $PY geak/run_set.py --problems ../problems_npu_conv.jsonl --limit 139 --out-dir results/npu_conv_all \
  >> geak/npu_conv_all.log 2>&1 & disown
$PY geak/show.py    # status snapshot
```
Expected: transcripts accumulate; `results/.../results.jsonl` gathers per-problem `best`. (Mutually-exclusive-memory note: stop the `qwen` docker first if up.)

- [ ] **Step 5: Commit any run artifacts you want tracked** (optional — results/ may be large; follow existing `.gitignore`).

---

## Self-review

**Spec coverage:** RemoteEvalClient (Task 3) ✓ · npu_verify_worker (Task 5) ✓ · verdict mapping (Task 2) ✓ · correctness.py max_abs_err patch (Task 6) ✓ · problem loader for the 139 .py (Task 1) ✓ · EVAL_BACKEND switch (Task 4) ✓ · error handling: worker-never-drops (Task 5 impl + test) ✓, RemoteEvalClient timeout (Task 3 impl + test) ✓ · test ladder worker→1→3→139 (Task 7) ✓ · reflector/geak_loop reused unchanged ✓ (no task modifies them).

**Placeholder scan:** every code step shows full code; commands have expected output; no TBD/TODO. China integration steps (Task 7) are concrete commands, not placeholders.

**Type consistency:** verdict dict keys (`correct, ast_compliant, speedup, compiled, decoy_kernel, error_message, diff, ast_violations`) are identical across mapper (Task 2), RemoteEvalClient timeout path (Task 3), worker error path (Task 5), and match `geak_loop.py:44-45` + `eval_client.parse_response`. `make_eval_fn()` (Task 4) ↔ used by test (Task 4) and main loop. `process_one(relay, task, eval_on_sandbox=...)` signature ↔ test (Task 5). `map_evaluation_result(ev)` ↔ tests (Task 2) and worker (Task 5).

**Cross-machine caveat:** Tasks 1–4 fully testable on GB10; Task 2 & 5 unit logic on GB10, deployed to China; Task 6 verified by inspection + Task 7 integration; Task 7 needs live NPU (operator-run).
