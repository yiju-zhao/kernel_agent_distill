# GEAK-style Triton Loop (v1) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wrap the `:10908` new-standard sandbox in a GEAK-style loop (Generator → rich Reflector → Evaluator → Optimizer + RAG knowledge injection) to measure and raise Opus's pure-Triton ceiling on an 8-problem GEMM/Matmul fast set, with no model training.

**Architecture:** A new `geak/` package reusing the existing Opus client (`:8001`) and a thin `:10908` eval client. Per problem: a Correctness phase (generate → eval → rich-reflect → regen) then an Optimize phase (autotune/config search, keep fastest correct+compliant). One small sandbox change exposes a numerical diff for the Reflector.

**Tech Stack:** Python 3.10 (`drkernel310`), the `:10908` KernelGYM sandbox, the `:8001` claude-server Opus proxy, Triton, pytest.

**Spec:** `docs/superpowers/specs/2026-06-03-geak-style-triton-loop-design.md`

**Conventions:**
- `$PY` = `/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10`
- `EXP` = `/home/yubaifeng/e84381970/experiments/dynamic_distill_stage0`
- `CLONE` = `/home/yubaifeng/e84381970/baseline/KernelGYM-gpu-newstd` (the `:10908` sandbox source)
- NOT a git repo — "Commit" steps are **Checkpoint** no-ops (no `git`).
- Tests: pytest. Unit tests for `geak/` use `sys.path.insert(0, EXP)`. The sandbox-tweak test uses `PYTHONPATH=CLONE`.
- Most tasks need NO GPU (mock clients / direct function tests). Only Task G6 (integration) uses GPU + Opus + must run after the basic pilot finishes.

---

### Task G0: Scaffold `geak/` package + the 8-problem fast set

**Files:**
- Create: `EXP/geak/__init__.py` (empty), `EXP/geak/tests/__init__.py` (empty)
- Create: `EXP/geak/make_fastset.py`
- Test: `EXP/geak/tests/test_fastset.py`

- [ ] **Step 1: Write the failing test** — `EXP/geak/tests/test_fastset.py`

```python
import os, sys, json, subprocess
EXP = "/home/yubaifeng/e84381970/experiments/dynamic_distill_stage0"
def test_fastset_has_8_gemm_matmul():
    subprocess.run([sys.executable, os.path.join(EXP, "geak/make_fastset.py")], check=True)
    rows = [json.loads(l) for l in open(os.path.join(EXP, "geak/fastset.jsonl")) if l.strip()]
    assert len(rows) == 8
    for r in rows:
        assert any(k in r["name"] for k in ("Gemm", "Matmul")), r["name"]
        assert "reference_code" in r and "prompt_text" in r and "name" in r
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_fastset.py -v`
Expected: FAIL (`make_fastset.py` missing).

- [ ] **Step 3: Implement** — `EXP/geak/make_fastset.py`

```python
"""Select the 8-problem GEMM/Matmul fast set from problems_all100.jsonl."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
# 5 that were B1-compliant (measure Optimizer speedup lift) + 3 B1 non-compliant
# (measure whether rich feedback + RAG converts them). Confirm names exist in the source.
WANT = [
    "12_Gemm_Multiply_LeakyReLU", "29_Matmul_Mish_Mish", "40_Matmul_Scaling_ResidualAdd",
    "63_Gemm_ReLU_Divide", "76_Gemm_Add_ReLU",
    "30_Gemm_GroupNorm_Hardtanh", "59_Matmul_Swish_Scaling", "62_Matmul_GroupNorm_LeakyReLU_Sum",
]
def main():
    src = os.path.join(EXP, "problems_all100.jsonl")
    by_name = {json.loads(l)["name"]: json.loads(l) for l in open(src) if l.strip()}
    missing = [w for w in WANT if w not in by_name]
    if missing:
        raise SystemExit(f"fast-set names not found in {src}: {missing}")
    with open(os.path.join(HERE, "fastset.jsonl"), "w") as f:
        for w in WANT:
            f.write(json.dumps(by_name[w]) + "\n")
    print(f"wrote {len(WANT)} problems to geak/fastset.jsonl")
if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_fastset.py -v`
Expected: 1 passed. (If any WANT name is absent in `problems_all100.jsonl`, the script raises with the missing list — swap it for another same-category problem from `results/all100/ast_regrade.json` and re-run.)

- [ ] **Step 5: Checkpoint.**

---

### Task G1: Sandbox tweak — emit `max_abs_err` + mismatch on correctness failure

**Files:**
- Modify: `CLONE/kernelgym/toolkit/kernelbench/correctness.py` (add `outputs_diff`; attach to result on failure)
- Test: `CLONE/tests/test_outputs_diff.py`

- [ ] **Step 1: Write the failing test** — `CLONE/tests/test_outputs_diff.py`

```python
import os, sys
sys.path.insert(0, os.environ["CLONE"])
import torch
from kernelgym.toolkit.kernelbench.correctness import outputs_diff

def test_diff_reports_max_abs_err():
    g = torch.ones(1000, dtype=torch.float32)
    a = g.clone(); a[7] += 5e-3
    d = outputs_diff(g, a)
    assert abs(d["max_abs_err"] - 5e-3) < 1e-4
    assert d["n_mismatch"] >= 1
    assert d["first_bad_index"] == 7

def test_diff_zero_when_equal():
    g = torch.randn(64)
    d = outputs_diff(g, g.clone())
    assert d["max_abs_err"] == 0.0 and d["n_mismatch"] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_outputs_diff.py -v`
Expected: FAIL (`outputs_diff` not defined).

- [ ] **Step 3: Implement** — add to `CLONE/kernelgym/toolkit/kernelbench/correctness.py`

```python
def outputs_diff(golden, actual):
    """Numerical diff summary for Reflector feedback. Casts to float32; flattens.
    Returns max_abs_err, n_mismatch (beyond the dtype tolerance), frac_mismatch, first_bad_index."""
    import torch
    g = golden.detach().float().flatten()
    a = actual.detach().float().flatten()
    n = min(g.numel(), a.numel())
    g, a = g[:n], a[:n]
    diff = (a - g).abs()
    rtol, atol = get_allclose_tolerance(golden.dtype)
    bad = diff > (atol + rtol * g.abs())
    idx = torch.nonzero(bad, as_tuple=False)
    return {
        "max_abs_err": float(diff.max()) if n else 0.0,
        "n_mismatch": int(bad.sum()),
        "frac_mismatch": float(bad.float().mean()) if n else 0.0,
        "first_bad_index": int(idx[0].item()) if idx.numel() else -1,
    }
```
Then in the correctness-check path (where a failure is recorded), when outputs are tensors and the check fails, compute `outputs_diff(golden, actual)` and attach it to the result metadata under key `diff` so it flows into the `/evaluate` response. (Read `run_and_check_correctness` / the result assembly; attach without breaking the multi-output/tuple path — for tuples, diff the first element and note index.)

- [ ] **Step 4: Run test to verify it passes**

Run: `cd "$CLONE" && CLONE="$CLONE" $PY -m pytest tests/test_outputs_diff.py -v`
Expected: 2 passed.

- [ ] **Step 5: Checkpoint.** (Restart `:10908` later in G6 so the running server picks up this change.)

---

### Task G2: `reflector.py` — rich feedback builder

**Files:**
- Create: `EXP/geak/reflector.py`
- Test: `EXP/geak/tests/test_reflector.py`

- [ ] **Step 1: Write the failing test** — `EXP/geak/tests/test_reflector.py`

```python
import os, sys
sys.path.insert(0, "/home/yubaifeng/e84381970/experiments/dynamic_distill_stage0")
from geak.reflector import build_feedback

def test_ast_violation_surfaced():
    ev = {"compiled": True, "correctness": True, "decoy_kernel": True, "speedup": None,
          "error_message": "Type 3: forbidden torch op",
          "metadata": {"ast_violations": ["line 65: self.conv_transpose(...)"]}}
    msg = build_feedback(ev)
    assert "self.conv_transpose" in msg and ("65" in msg)
    assert "triton" in msg.lower()

def test_numerical_diff_surfaced():
    ev = {"compiled": True, "correctness": False, "decoy_kernel": False, "speedup": None,
          "diff": {"max_abs_err": 0.0312, "n_mismatch": 41, "frac_mismatch": 0.04, "first_bad_index": 7}}
    msg = build_feedback(ev)
    assert "0.0312" in msg or "3.12e-02" in msg or "max_abs_err" in msg
    assert "7" in msg

def test_compile_error_surfaced():
    ev = {"compiled": False, "correctness": None, "decoy_kernel": None,
          "error_message": "triton.CompilationError: invalid use of tl.dot"}
    msg = build_feedback(ev)
    assert "CompilationError" in msg or "tl.dot" in msg
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_reflector.py -v`
Expected: FAIL (`geak.reflector` missing).

- [ ] **Step 3: Implement** — `EXP/geak/reflector.py`

```python
"""Reflector: turn a :10908 eval result into targeted, actionable feedback."""

HARD_RULE = ("HARD RULE: implement EVERY operator in real @triton.jit kernels. In forward() "
             "torch is allowed ONLY for plumbing (alloc/reshape/dtype/weights) — no nn.* layer "
             "calls, no F.*, no torch.matmul/conv/softmax, no `@`, no tensor compute methods. "
             "Inputs are randomized — constant-fill tricks fail correctness.")

def build_feedback(ev: dict) -> str:
    lines = ["Your previous `ModelNew` was evaluated by the strict Triton-only sandbox:"]
    lines.append(f"- compiled: {ev.get('compiled')}")
    lines.append(f"- correctness: {ev.get('correctness')}")
    decoy = ev.get("decoy_kernel")
    lines.append(f"- pure-Triton (not decoy): {(not decoy) if decoy is not None else None}")
    lines.append(f"- speedup vs pytorch: {ev.get('speedup')}")

    if ev.get("compiled") is False and ev.get("error_message"):
        lines.append(f"\nCOMPILE/RUNTIME ERROR — fix this first:\n{ev['error_message'][:1500]}")

    viol = (ev.get("metadata") or {}).get("ast_violations")
    if decoy and viol:
        lines.append("\nPURE-TRITON VIOLATIONS — move each of these into a @triton.jit kernel:")
        for v in viol[:8]:
            lines.append(f"  - {v}")

    d = ev.get("diff")
    if ev.get("correctness") is False and d:
        lines.append(f"\nNUMERICAL MISMATCH: max_abs_err={d.get('max_abs_err')}, "
                     f"n_mismatch={d.get('n_mismatch')} (frac {d.get('frac_mismatch')}), "
                     f"first_bad_index={d.get('first_bad_index')}. Your kernel computes the wrong "
                     "values — check indexing/masking/accumulation around that region.")
    elif ev.get("correctness") is False and ev.get("error_message"):
        lines.append(f"\nERROR: {ev['error_message'][:1200]}")

    lines.append(f"\nReturn a corrected, complete `class ModelNew` in one ```python block. {HARD_RULE}")
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_reflector.py -v`
Expected: 3 passed.

- [ ] **Step 5: Checkpoint.**

---

### Task G3: `rag.py` — Triton template store + retrieval

**Files:**
- Create: `EXP/geak/rag.py`
- Create: `EXP/geak/templates/` with at least: `matmul_epilogue.py`, `reduction.py`, `softmax.py`, `elementwise.py` (each a short, correct, pure-Triton reference snippet with a one-line header comment naming the pattern)
- Test: `EXP/geak/tests/test_rag.py`

- [ ] **Step 1: Write the failing test** — `EXP/geak/tests/test_rag.py`

```python
import os, sys
sys.path.insert(0, "/home/yubaifeng/e84381970/experiments/dynamic_distill_stage0")
from geak.rag import retrieve

def test_gemm_retrieves_matmul_template():
    out = retrieve("63_Gemm_ReLU_Divide")
    assert any("tl.dot" in t for t in out)          # matmul epilogue template present

def test_matmul_retrieves_matmul_template():
    out = retrieve("29_Matmul_Mish_Mish")
    assert any("tl.dot" in t for t in out)

def test_unknown_returns_list():
    out = retrieve("999_Nonexistent_Op")
    assert isinstance(out, list)                     # never crashes; may be empty/generic
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_rag.py -v`
Expected: FAIL (`geak.rag` missing).

- [ ] **Step 3: Implement** — `EXP/geak/rag.py` (and add the template files)

```python
"""Tiny keyword-based RAG over a flat store of pure-Triton reference templates."""
import os, glob
HERE = os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(HERE, "templates")

# op-keyword -> template filename(s). Keyword match is case-insensitive on the problem name.
_MAP = {
    "gemm": ["matmul_epilogue.py"], "matmul": ["matmul_epilogue.py"], "bmm": ["matmul_epilogue.py"],
    "softmax": ["softmax.py"], "logsumexp": ["softmax.py"],
    "sum": ["reduction.py"], "mean": ["reduction.py"], "max": ["reduction.py"], "min": ["reduction.py"],
}

def _load(fn):
    p = os.path.join(TPL_DIR, fn)
    return open(p).read() if os.path.exists(p) else ""

def retrieve(problem_name: str, max_templates: int = 2) -> list:
    name = problem_name.lower()
    files, seen = [], set()
    for kw, fns in _MAP.items():
        if kw in name:
            for fn in fns:
                if fn not in seen:
                    seen.add(fn); files.append(fn)
    if not files:                                    # generic fallback: elementwise fusion
        files = ["elementwise.py"]
    out = [_load(fn) for fn in files[:max_templates]]
    return [t for t in out if t]
```
The template files must each contain a complete, correct, pure-Triton snippet. `matmul_epilogue.py` MUST contain a `@triton.jit` matmul using `tl.dot` with a fused epilogue (this is what `test_rag.py` checks for via the `tl.dot` substring). Keep each ≤ ~60 lines, adapted from Triton's official matmul tutorial / a permissively-licensed source, with a header comment naming the pattern.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_rag.py -v`
Expected: 3 passed.

- [ ] **Step 5: Checkpoint.**

---

### Task G4: `eval_client.py` — `:10908` request builder + parser

**Files:**
- Create: `EXP/geak/eval_client.py`
- Test: `EXP/geak/tests/test_eval_client.py`

- [ ] **Step 1: Write the failing test** — `EXP/geak/tests/test_eval_client.py`

```python
import os, sys
sys.path.insert(0, "/home/yubaifeng/e84381970/experiments/dynamic_distill_stage0")
from geak.eval_client import build_request, parse_response

def test_build_request_has_required_fields():
    req = build_request(ref="R", kernel="K", task_id="t1", entry_point="Model",
                        reference_backend="pytorch")
    for k in ("task_id", "reference_code", "kernel_code", "entry_point", "backend",
              "reference_backend", "workflow"):
        assert k in req
    assert req["backend"] == "triton" and req["workflow"] == "kernelbench"
    assert req["reference_backend"] == "pytorch"

def test_parse_response_normalizes():
    raw = {"decoy_kernel": True, "correctness": True, "speedup": 2.5, "compiled": True,
           "metadata": {"ast_violations": ["line 9: F.linear"]}, "diff": None}
    r = parse_response(raw)
    assert r["ast_compliant"] is False and r["correct"] is True and r["speedup"] == 2.5
    assert r["ast_violations"] == ["line 9: F.linear"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_eval_client.py -v`
Expected: FAIL (`geak.eval_client` missing).

- [ ] **Step 3: Implement** — `EXP/geak/eval_client.py`

```python
"""Thin client for the :10908 new-standard KernelGYM /evaluate."""
import json, urllib.request
KERNELGYM_URL = "http://127.0.0.1:10908"

def build_request(ref, kernel, task_id, entry_point="Model", reference_backend="pytorch"):
    return {
        "task_id": task_id, "reference_code": ref, "kernel_code": kernel,
        "entry_point": entry_point, "backend": "triton",
        "reference_backend": reference_backend, "workflow": "kernelbench",
    }

def parse_response(raw: dict) -> dict:
    decoy = raw.get("decoy_kernel")
    return {
        "correct": bool(raw.get("correctness")),
        "ast_compliant": (not decoy) if decoy is not None else None,
        "speedup": raw.get("speedup"),
        "compiled": raw.get("compiled"),
        "decoy_kernel": decoy,
        "error_message": raw.get("error_message"),
        "diff": raw.get("diff"),
        "ast_violations": (raw.get("metadata") or {}).get("ast_violations"),
        "raw": raw,
    }

def evaluate(ref, kernel, task_id, entry_point="Model", reference_backend="pytorch", timeout=600):
    req = build_request(ref, kernel, task_id, entry_point, reference_backend)
    r = urllib.request.Request(f"{KERNELGYM_URL}/evaluate", data=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return parse_response(json.loads(resp.read()))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_eval_client.py -v`
Expected: 2 passed. (Note: `parse_response` keys — `correct`, `ast_compliant`, `speedup`, `error_message`, `diff`, `ast_violations` — are the contract used by `reflector.build_feedback` and `geak_loop`.)

- [ ] **Step 5: Checkpoint.**

---

### Task G5: `geak_loop.py` — orchestrator (Correctness phase → Optimize phase), mock-tested

**Files:**
- Create: `EXP/geak/geak_loop.py`
- Test: `EXP/geak/tests/test_geak_loop.py`

- [ ] **Step 1: Write the failing test** — `EXP/geak/tests/test_geak_loop.py`

```python
import os, sys
sys.path.insert(0, "/home/yubaifeng/e84381970/experiments/dynamic_distill_stage0")
from geak.geak_loop import run_problem

PROB = {"name": "12_Gemm_Multiply_LeakyReLU", "reference_code": "ref", "prompt_text": "do it",
        "entry_point": "Model", "idx": 0}

def _ask_factory(scripted):
    calls = {"n": 0}
    def ask(messages):
        i = min(calls["n"], len(scripted) - 1); calls["n"] += 1
        return scripted[i], ""      # (text, thinking)
    return ask, calls

def test_correctness_phase_then_optimize_keeps_fastest():
    # round 0 fails (not compliant), round 1 correct+compliant @1.2x, optimize round gives @2.0x
    ask, _ = _ask_factory(["```python\nclass ModelNew\n# v0\n```",
                           "```python\nclass ModelNew\n# v1\n```",
                           "```python\nclass ModelNew\n# v2 autotuned\n```"])
    evals = iter([
        {"correct": False, "ast_compliant": False, "speedup": None, "compiled": True,
         "decoy_kernel": True, "ast_violations": ["line 9: F.linear"], "diff": None, "error_message": None},
        {"correct": True, "ast_compliant": True, "speedup": 1.2, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None},
        {"correct": True, "ast_compliant": True, "speedup": 2.0, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None},
    ])
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return next(evals)
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda n: ["TPL"], n_correct=5, m_optimize=2)
    assert res["best"]["correct"] and res["best"]["ast_compliant"]
    assert res["best"]["speedup"] == 2.0          # optimize phase kept the faster candidate
    assert res["best"]["rounds_to_correct"] == 1

def test_optimize_rejects_faster_but_incorrect():
    ask, _ = _ask_factory(["```python\nclass ModelNew\n# v1\n```",
                           "```python\nclass ModelNew\n# v2 fast but wrong\n```"])
    evals = iter([
        {"correct": True, "ast_compliant": True, "speedup": 1.5, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": None, "error_message": None},
        {"correct": False, "ast_compliant": True, "speedup": 9.9, "compiled": True,
         "decoy_kernel": False, "ast_violations": None, "diff": {"max_abs_err": 1.0, "n_mismatch": 5,
         "frac_mismatch": 0.1, "first_bad_index": 3}, "error_message": None},
    ])
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return next(evals)
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda n: [], n_correct=5, m_optimize=1)
    assert res["best"]["speedup"] == 1.5          # the 9.9x incorrect candidate was rejected
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_geak_loop.py -v`
Expected: FAIL (`geak.geak_loop` missing).

- [ ] **Step 3: Implement** — `EXP/geak/geak_loop.py`

```python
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
        text, _ = ask_fn(messages)
        code = extract_last_code_block(text)
        ev = eval_fn(ref, code, f"{name}_c{r}_{uuid.uuid4().hex[:8]}", ep)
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
            text, _ = ask_fn(opt_messages)
            code = extract_last_code_block(text)
            ev = eval_fn(ref, code, f"{name}_o{o}_{uuid.uuid4().hex[:8]}", ep)
            _record(ev, code, "optimize", o)
            if _is_strict_solved(ev) and (ev.get("speedup") or 0) > (best["speedup"] or 0):
                best = {"correct": True, "ast_compliant": True, "speedup": ev.get("speedup"),
                        "round": best["rounds_to_correct"], "rounds_to_correct": best["rounds_to_correct"],
                        "rounds_to_best": o, "kernel_code": code}
            opt_messages.append({"role": "assistant", "content": text})
            opt_messages.append({"role": "user", "content": OPTIMIZE_PROMPT})

    return {"name": name, "idx": prob.get("idx"), "best": best, "rounds": rounds}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd "$EXP" && $PY -m pytest geak/tests/test_geak_loop.py -v`
Expected: 2 passed.

- [ ] **Step 5: Run the full geak unit suite**

Run: `cd "$EXP" && $PY -m pytest geak/tests/ -v`
Expected: all pass (fastset, reflector, rag, eval_client, geak_loop).

- [ ] **Step 6: Checkpoint** — the GEAK loop is built and unit-verified with mocks (no GPU/API used yet).

---

### Task G6: Integration run on the 8-problem fast set (GPU + Opus; AFTER the pilot)

**Files:**
- Create: `EXP/geak/run_fastset.py` (driver: loads `fastset.jsonl`, runs `run_problem` with the real `ask_opus` + `eval_client.evaluate` + `rag.retrieve`, writes `results/geak_fastset/`)
- Create: `EXP/geak/compare_vs_basic.py` (per-problem GEAK vs basic-loop comparison)

> Operational task — acceptance criteria, not a unit test. Uses GPU + the claude server.

- [ ] **Step 1: Gate — ensure the basic pilot is NOT running**

Run: `pgrep -f probe_newstd.py && echo "PILOT STILL RUNNING — wait or pause" || echo "clear to run"`. Do not proceed until clear (they share `:8001`/`:10908`).

- [ ] **Step 2: Prereqs**

`sg docker -c "docker stop qwen"` (GB10 memory); confirm `:10908` `/health` 200 and `:8001` up; **restart `:10908`** so it picks up the G1 `outputs_diff` change: `pkill -f 'kernelgym.server.api.server' on :10908 worker/server for the clone, then `bash "$CLONE/start_gpu_newstd.sh"` (do NOT touch the live :10907).

- [ ] **Step 3: Write `EXP/geak/run_fastset.py`**

```python
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opus_client import ask_opus
from geak.eval_client import evaluate
from geak.rag import retrieve
from geak.geak_loop import run_problem

HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
OUT = os.path.join(EXP, "results", "geak_fastset"); os.makedirs(os.path.join(OUT, "transcripts"), exist_ok=True)

def ask_fn(messages): return ask_opus(messages)
def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
    return evaluate(ref, code, task_id, entry_point, reference_backend)

def main():
    probs = [json.loads(l) for l in open(os.path.join(HERE, "fastset.jsonl")) if l.strip()]
    results = []
    for p in probs:
        print(f"=== {p['name']} ===", flush=True)
        res = run_problem(p, ask_fn, eval_fn, retrieve)
        json.dump(res, open(os.path.join(OUT, "transcripts", p["name"] + ".json"), "w"), indent=2)
        results.append({"name": p["name"], **res["best"]})
        with open(os.path.join(OUT, "results.jsonl"), "a") as f:
            f.write(json.dumps({"name": p["name"], "best": res["best"]}) + "\n")
        print(f"  best: {res['best']}", flush=True)
    print("DONE", len(results))

if __name__ == "__main__": main()
```

- [ ] **Step 4: Run the fast set (detached, watched)**

Launch detached (survives session) and watch:
```bash
cd "$EXP" && setsid nohup $PY geak/run_fastset.py >> geak/run_fastset.log 2>&1 & disown
```
Then poll until `geak/results/geak_fastset/results.jsonl` has 8 lines (or the process exits).
**Acceptance:** all 8 produce a `best`; for the 5 B1-compliant problems, `correct & ast_compliant` holds and the Optimize phase's `rounds_to_best > rounds_to_correct` on at least some (i.e. it found a faster version); for the 3 B1-non-compliant, report how many flipped to `correct & ast_compliant`; no constant-fill hack scores absurd speedup (randomized inputs).

- [ ] **Step 5: Compare vs basic loop** — `EXP/geak/compare_vs_basic.py`

Build a table: for each fast-set problem, basic-loop result (from `results/all100_newstd/` if present, else the original `results/all100/` for the compliant ones) vs GEAK-loop result — correct+compliant, speedup, rounds. Print the deltas (this is the "ceiling lift" answer). Print median/geomean speedup for each loop on the shared set.

- [ ] **Step 6: Restart qwen** — `sg docker -c "docker start qwen"`.

- [ ] **Step 7: Checkpoint** — fast-set ceiling measured; GEAK-vs-basic delta in hand.

---

## Self-Review

**1. Spec coverage:**
- §3 units: `geak_loop`→G5, `reflector`→G2, `rag`→G3, `eval_client`→G4, sandbox tweak→G1, fast set→G0. ✓
- §4 phases (Correctness→Optimize, autotune): G5 `run_problem`. ✓
- §5 metrics/output: G6 `run_fastset.py` + `compare_vs_basic.py`. ✓
- §6 validation set (5 compliant + 3 non-compliant GEMM/Matmul): G0. ✓
- §7 concurrency (not with pilot): G6 Step 1 gate. ✓
- §9 testing (reflector/rag/diff/loop-mock/integration): G2/G3/G1/G5/G6. ✓
- §10 prereqs (qwen stop, :10908 restart for the tweak, :8001): G6 Step 2. ✓
- §8 out-of-scope (pass@k, conv, training): none added. ✓

**2. Placeholder scan:** Operational steps (G6) give exact commands + acceptance criteria; all code steps contain complete code. Template files (G3) are described with a concrete content contract (must contain `@triton.jit` + `tl.dot`); the implementer adapts from the Triton matmul tutorial. No "TBD"/"handle edge cases".

**3. Type consistency:** the eval-result dict keys (`correct`, `ast_compliant`, `speedup`, `compiled`, `decoy_kernel`, `error_message`, `diff`, `ast_violations`) are produced by `eval_client.parse_response` (G4), consumed identically by `reflector.build_feedback` (G2) and `geak_loop.run_problem` (G5), and the mock tests in G5 use the same keys. `outputs_diff` (G1) returns `max_abs_err/n_mismatch/frac_mismatch/first_bad_index`, matching the `diff` dict the Reflector reads. `run_problem(prob, ask_fn, eval_fn, retrieve_fn, n_correct, m_optimize)` signature matches G6's driver call. ✓
