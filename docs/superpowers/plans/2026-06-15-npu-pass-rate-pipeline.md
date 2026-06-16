# NPU Pass Rate Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve NPU strict pass rate by adding static decoy rejection, reference-code-aware RAG, Triton-Ascend templates, structured feedback, and remote infra retry handling.

**Architecture:** Keep the current `distill/geak` loop and relay worker architecture. Add small focused modules for preflight checks and verdict classification, then wire them into `geak_loop.py`, `reflector.py`, `rag.py`, and `remote_eval_client.py` through backwards-compatible interfaces.

**Tech Stack:** Python stdlib (`ast`, `re`, `json`, `time`), pytest, existing `distill/geak` modules, existing queue relay client.

---

## File Structure

- Create `distill/geak/preflight.py`: local AST-based static gate for forbidden compute calls.
- Create `distill/geak/verdicts.py`: categorizes eval verdicts and extracts structured details from sandbox errors.
- Modify `distill/geak/reflector.py`: uses verdict categories to produce targeted feedback.
- Modify `distill/geak/rag.py`: retrieves templates from `reference_code`, not only problem names.
- Modify `distill/geak/geak_loop.py`: runs preflight before remote eval, records preflight/category/feedback metadata, calls richer RAG.
- Modify `distill/geak/remote_eval_client.py`: retries infra failures before returning synthetic timeout verdicts.
- Modify `distill/geak/run_set.py`: hardens the system prompt and passes through the improved loop behavior.
- Create `distill/geak/skills/triton_ascend/SKILL.md`: concise local skill text for Ascend Triton constraints.
- Create `distill/geak/skills/triton_ascend/gotchas.md`: small gotcha list for prompt injection.
- Create template files under `distill/geak/skills/triton_ascend/templates/`.
- Create tests:
  - `distill/geak/tests/test_preflight.py`
  - `distill/geak/tests/test_verdicts.py`
  - extend `distill/geak/tests/test_reflector.py`
  - extend `distill/geak/tests/test_rag.py`
  - extend `distill/geak/tests/test_geak_loop.py`
  - extend `distill/geak/tests/test_remote_eval_client.py`

---

### Task 1: Static Preflight Gate

**Files:**
- Create: `distill/geak/preflight.py`
- Create: `distill/geak/tests/test_preflight.py`

- [ ] **Step 1: Write failing tests for forbidden compute detection**

Create `distill/geak/tests/test_preflight.py`:

```python
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.preflight import check_kernel_code, make_preflight_verdict


def test_rejects_nn_conv_in_forward():
    code = '''
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(3, 64, 3)
    def forward(self, x):
        return self.conv(x)
'''
    result = check_kernel_code(code)
    assert result["status"] == "failed"
    assert any("self.conv" in v["text"] for v in result["violations"])


def test_rejects_embedding_and_torch_compute():
    code = '''
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 64)
    def forward(self, x):
        y = self.embedding(x)
        return torch.relu(y)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("self.embedding" in t for t in texts)
    assert any("torch.relu" in t for t in texts)


def test_rejects_functional_and_tensor_compute_methods():
    code = '''
import torch
import torch.nn.functional as F
class ModelNew:
    def forward(self, x, w, b):
        y = F.conv1d(x, w, b, padding=1)
        return y.mean(dim=1)
'''
    result = check_kernel_code(code)
    texts = [v["text"] for v in result["violations"]]
    assert result["status"] == "failed"
    assert any("F.conv1d" in t for t in texts)
    assert any(".mean" in t for t in texts)


def test_allows_parameter_allocation_and_shape_plumbing():
    code = '''
import torch
import torch.nn as nn
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(64, 3, 3))
    def forward(self, x):
        n, c, w = x.shape
        out = torch.empty((n, 64, w - 2), device=x.device, dtype=x.dtype)
        return out
'''
    result = check_kernel_code(code)
    assert result == {"status": "passed", "violations": []}


def test_preflight_verdict_shape():
    result = {"status": "failed", "violations": [{"line": 7, "text": "self.conv(x)"}]}
    verdict = make_preflight_verdict(result)
    assert verdict["correct"] is False
    assert verdict["ast_compliant"] is False
    assert verdict["decoy_kernel"] is True
    assert verdict["ast_violations"] == ["line 7: self.conv(x)"]
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_preflight.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.preflight'`.

- [ ] **Step 3: Implement `distill/geak/preflight.py`**

Create `distill/geak/preflight.py`:

```python
"""Static preflight checks for generated ModelNew code.

This catches obvious pure-Triton rule violations before a candidate consumes
remote NPU sandbox time.
"""
import ast


TORCH_COMPUTE_FUNCS = {
    "relu", "abs", "clamp", "matmul", "mm", "bmm", "sum", "mean", "max",
    "min", "softmax", "tanh", "sigmoid", "conv1d", "conv2d", "conv3d",
}
TENSOR_COMPUTE_METHODS = {
    "sum", "mean", "max", "min", "softmax", "relu", "abs", "clamp",
    "tanh", "sigmoid", "matmul",
}
NN_FORBIDDEN_CLASSES = {
    "Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d",
    "ConvTranspose3d", "Linear", "Embedding", "ReLU", "Tanh", "Sigmoid",
    "AvgPool1d", "AvgPool2d", "AvgPool3d", "MaxPool1d", "MaxPool2d",
    "MaxPool3d",
}
TORCH_ALLOWED_FUNCS = {"empty", "empty_like", "zeros", "zeros_like", "randn", "randint"}


def _attr_path(node):
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    if isinstance(cur, ast.Call):
        inner = _attr_path(cur.func)
        return inner + "." + ".".join(reversed(parts)) if inner else ".".join(reversed(parts))
    return ""


def _call_text(node):
    try:
        return ast.unparse(node)
    except Exception:
        return "<unparseable call>"


def _violation(node, text):
    return {"line": getattr(node, "lineno", 0), "text": text}


class _Visitor(ast.NodeVisitor):
    def __init__(self):
        self.violations = []
        self._in_forward = False
        self._module_attrs = set()

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call):
            path = _attr_path(node.value.func)
            if path.startswith("nn.") and path.split(".")[-1] in NN_FORBIDDEN_CLASSES:
                for target in node.targets:
                    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                        if target.value.id == "self":
                            self._module_attrs.add(target.attr)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        old = self._in_forward
        self._in_forward = node.name == "forward"
        self.generic_visit(node)
        self._in_forward = old

    def visit_Call(self, node):
        path = _attr_path(node.func)
        name = path.split(".")[-1] if path else ""
        if path.startswith("nn.") and name in NN_FORBIDDEN_CLASSES:
            self.violations.append(_violation(node, _call_text(node)))
        elif path.startswith("F."):
            self.violations.append(_violation(node, _call_text(node)))
        elif path.startswith("torch.") and name in TORCH_COMPUTE_FUNCS and name not in TORCH_ALLOWED_FUNCS:
            self.violations.append(_violation(node, _call_text(node)))
        elif self._in_forward and path.startswith("self.") and name in self._module_attrs:
            self.violations.append(_violation(node, _call_text(node)))
        elif isinstance(node.func, ast.Attribute) and name in TENSOR_COMPUTE_METHODS:
            self.violations.append(_violation(node, _call_text(node)))
        self.generic_visit(node)


def check_kernel_code(kernel_code):
    try:
        tree = ast.parse(kernel_code)
    except SyntaxError as e:
        return {"status": "failed", "violations": [{"line": e.lineno or 0, "text": str(e)}]}
    visitor = _Visitor()
    visitor.visit(tree)
    if visitor.violations:
        return {"status": "failed", "violations": visitor.violations}
    return {"status": "passed", "violations": []}


def make_preflight_verdict(result):
    violations = [f"line {v.get('line', 0)}: {v.get('text', '')}" for v in result.get("violations", [])]
    return {
        "correct": False,
        "ast_compliant": False,
        "speedup": None,
        "compiled": None,
        "decoy_kernel": True,
        "error_message": "Static preflight rejected forbidden compute: " + "; ".join(violations[:8]),
        "diff": None,
        "ast_violations": violations,
        "raw": None,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_preflight.py -q
```

Expected: PASS, 5 tests.

- [ ] **Step 5: Commit**

```bash
git add distill/geak/preflight.py distill/geak/tests/test_preflight.py
git commit -m "Add NPU candidate preflight gate"
```

---

### Task 2: Verdict Classifier And Targeted Feedback

**Files:**
- Create: `distill/geak/verdicts.py`
- Modify: `distill/geak/reflector.py`
- Create: `distill/geak/tests/test_verdicts.py`
- Modify: `distill/geak/tests/test_reflector.py`

- [ ] **Step 1: Write failing verdict classifier tests**

Create `distill/geak/tests/test_verdicts.py`:

```python
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.verdicts import classify_verdict, extract_error_details


def test_classifies_static_decoy():
    ev = {"decoy_kernel": True, "ast_violations": ["line 7: self.conv(x)"], "correct": False}
    assert classify_verdict(ev) == "static_decoy"


def test_classifies_output_mismatch_and_extracts_pass_rate():
    ev = {
        "compiled": True,
        "correct": False,
        "decoy_kernel": False,
        "error_message": "Validation failed: output mismatch:\\n  pass_rate=53.072166%\\n  failed_close_count=492074/1048576\\n  max_abs_err=3.4e-04",
    }
    assert classify_verdict(ev) == "output_mismatch"
    details = extract_error_details(ev)
    assert details["pass_rate"] == 53.072166
    assert details["failed_close_count"] == "492074/1048576"


def test_classifies_grid_limit_and_ub_overflow():
    assert classify_verdict({"error_message": "RuntimeError: grid should be less than 65536!"}) == "grid_limit"
    assert classify_verdict({"error_message": "error: ub overflow, requires 2228224 bits"}) == "ub_overflow"


def test_classifies_infra_errors():
    assert classify_verdict({"compiled": None, "error_message": "remote eval timed out after 1800s"}) == "remote_timeout_or_disconnect"
    assert classify_verdict({"compiled": None, "error_message": "Remote end closed connection without response"}) == "remote_timeout_or_disconnect"


def test_classifies_cann_env_error():
    ev = {"error_message": "ModuleNotFoundError: No module named 'tbe'\\nGEInitialize failed"}
    assert classify_verdict(ev) == "cann_env_runtime"
```

- [ ] **Step 2: Write failing reflector tests for targeted messages**

Append to `distill/geak/tests/test_reflector.py`:

```python

def test_reflector_gives_grid_limit_hint():
    ev = {"compiled": True, "correct": False, "decoy_kernel": False,
          "error_message": 'RuntimeError: grid should be less than 65536!'}
    msg = build_feedback(ev)
    assert "65536" in msg
    assert "split" in msg.lower() or "grid" in msg.lower()


def test_reflector_gives_decoy_forbidden_calls():
    ev = {"compiled": None, "correct": False, "decoy_kernel": True,
          "ast_violations": ["line 9: self.conv(x)", "line 10: torch.relu(y)"],
          "error_message": "Static preflight rejected forbidden compute"}
    msg = build_feedback(ev)
    assert "self.conv" in msg
    assert "torch.relu" in msg
    assert "@triton.jit" in msg
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_verdicts.py distill/geak/tests/test_reflector.py -q
```

Expected: FAIL with missing `geak.verdicts` and missing targeted wording.

- [ ] **Step 4: Implement `distill/geak/verdicts.py`**

Create `distill/geak/verdicts.py`:

```python
"""Classify eval verdicts and extract compact error details for feedback."""
import re


def _error(ev):
    return str(ev.get("error_message") or "")


def classify_verdict(ev):
    err = _error(ev)
    low = err.lower()
    if ev.get("correct") and ev.get("ast_compliant"):
        return "pass"
    if ev.get("decoy_kernel") or ev.get("ast_compliant") is False:
        if ev.get("ast_violations") or "static preflight" in low:
            return "static_decoy"
    if "remote eval timed out" in low or "remote end closed" in low or "tunnel connection failed" in low:
        return "remote_timeout_or_disconnect"
    if "no module named 'tbe'" in low or "geinitialize failed" in low or "aclsetcompileopt" in low:
        return "cann_env_runtime"
    if "grid should be less than 65536" in low:
        return "grid_limit"
    if "ub overflow" in low:
        return "ub_overflow"
    if "output mismatch" in low:
        return "output_mismatch"
    if ev.get("compiled") is False:
        return "compile_error"
    if "traceback" in low:
        return "runtime_error"
    if ev.get("correct") is False:
        return "correctness_fail"
    return "unknown"


def _search(pattern, text):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def extract_error_details(ev):
    err = _error(ev)
    details = {}
    pass_rate = _search(r"pass_rate=([0-9.]+)%", err)
    if pass_rate is not None:
        details["pass_rate"] = float(pass_rate)
    failed = _search(r"failed_close_count=([0-9]+/[0-9]+)", err)
    if failed:
        details["failed_close_count"] = failed
    max_abs = _search(r"max_abs_err=([0-9.eE+-]+)", err)
    if max_abs:
        details["max_abs_err"] = max_abs
    mean_abs = _search(r"mean_abs_err=([0-9.eE+-]+)", err)
    if mean_abs:
        details["mean_abs_err"] = mean_abs
    return details


def is_infra_failure(ev):
    return classify_verdict(ev) in {"remote_timeout_or_disconnect", "cann_env_runtime"}
```

- [ ] **Step 5: Modify `distill/geak/reflector.py`**

Replace the current `build_feedback` body with category-specific text while preserving `HARD_RULE`:

```python
from geak.verdicts import classify_verdict, extract_error_details


def build_feedback(ev: dict) -> str:
    category = classify_verdict(ev)
    lines = ["Your previous `ModelNew` was evaluated by the strict Triton-only sandbox:"]
    lines.append(f"- compiled: {ev.get('compiled')}")
    lines.append(f"- correct: {ev.get('correct')}")
    decoy = ev.get("decoy_kernel")
    lines.append(f"- pure-Triton (not decoy): {(not decoy) if decoy is not None else None}")
    lines.append(f"- speedup vs pytorch: {ev.get('speedup')}")
    lines.append(f"- failure_category: {category}")

    if category == "static_decoy":
        lines.append("\nPURE-TRITON VIOLATIONS — replace every listed compute call with @triton.jit kernels:")
        for v in (ev.get("ast_violations") or [])[:10]:
            lines.append(f"  - {v}")
        lines.append("Do not call nn.Conv/Embedding/ModuleDict modules, F.*, torch compute, or tensor compute methods in forward().")
    elif category == "output_mismatch":
        d = extract_error_details(ev)
        lines.append("\nNUMERICAL MISMATCH — the kernel ran but computed wrong values.")
        if d:
            lines.append(f"Details: {d}")
        lines.append("Check output shape, padding, stride, dilation, masks, accumulation order, bias, activation order, and fp32/tf32 rounding.")
        if ev.get("error_message"):
            lines.append(ev["error_message"][:1600])
    elif category == "grid_limit":
        lines.append("\nASCEND GRID LIMIT — split the launch so no grid dimension exceeds 65535. Move large dimensions into another program_id axis or tile more work per program.")
        lines.append((ev.get("error_message") or "")[:1200])
    elif category == "ub_overflow":
        lines.append("\nASCEND UB OVERFLOW — reduce BLOCK sizes, accumulator footprint, or per-program tile shape. Prefer smaller BLOCK_OC/BLOCK_OW/BLOCK_K over compiler failure.")
        lines.append((ev.get("error_message") or "")[:1200])
    elif category == "cann_env_runtime":
        lines.append("\nCANN/TBE runtime failure — this may be infrastructure noise. If rewriting, avoid unusual torch_npu precision mode calls and keep kernels simple.")
        lines.append((ev.get("error_message") or "")[:1200])
    elif category == "remote_timeout_or_disconnect":
        lines.append("\nREMOTE INFRA FAILURE — the evaluator did not return a candidate verdict. Keep the candidate logic stable; this failure is not proof the kernel math is wrong.")
        lines.append((ev.get("error_message") or "")[:1200])
    elif category in {"compile_error", "runtime_error"}:
        lines.append("\nCOMPILE/RUNTIME ERROR — fix this first:")
        lines.append((ev.get("error_message") or "")[:1800])
    elif ev.get("error_message"):
        lines.append(f"\nERROR: {ev['error_message'][:1200]}")

    lines.append(f"\nReturn a corrected, complete `class ModelNew` in one ```python block. {HARD_RULE}")
    return "\n".join(lines)
```

- [ ] **Step 6: Run tests to verify they pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_verdicts.py distill/geak/tests/test_reflector.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add distill/geak/verdicts.py distill/geak/reflector.py distill/geak/tests/test_verdicts.py distill/geak/tests/test_reflector.py
git commit -m "Classify NPU eval failures for feedback"
```

---

### Task 3: Reference-Code-Aware RAG And Triton-Ascend Bundle

**Files:**
- Modify: `distill/geak/rag.py`
- Modify: `distill/geak/tests/test_rag.py`
- Create: `distill/geak/skills/triton_ascend/SKILL.md`
- Create: `distill/geak/skills/triton_ascend/gotchas.md`
- Create: `distill/geak/skills/triton_ascend/templates/conv1d.py`
- Create: `distill/geak/skills/triton_ascend/templates/conv2d.py`
- Create: `distill/geak/skills/triton_ascend/templates/conv3d.py`
- Create: `distill/geak/skills/triton_ascend/templates/embedding_gather.py`
- Create: `distill/geak/skills/triton_ascend/templates/elementwise_epilogue.py`
- Create: `distill/geak/skills/triton_ascend/templates/module_dict_unroll.py`

- [ ] **Step 1: Write failing RAG tests**

Append to `distill/geak/tests/test_rag.py`:

```python

def test_numeric_conv1d_problem_uses_reference_code():
    ref = "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self):\n        self.conv1d = nn.Conv1d(3, 64, 3)\n"
    out = retrieve("173", reference_code=ref)
    joined = "\n".join(out)
    assert "Conv1d template" in joined
    assert "Ascend Triton gotchas" in joined


def test_embedding_problem_uses_embedding_template():
    ref = "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self):\n        self.embedding = nn.Embedding(10, 64)\n"
    out = retrieve("1532", reference_code=ref)
    assert any("embedding_gather_kernel" in t for t in out)


def test_module_dict_problem_uses_unroll_template():
    ref = "import torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self, module_dict):\n        self.module_dict = nn.ModuleDict(module_dict)\n"
    out = retrieve("1420", reference_code=ref)
    assert any("ModuleDict unroll" in t for t in out)
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_rag.py -q
```

Expected: FAIL because `retrieve()` does not accept `reference_code` and the new templates do not exist.

- [ ] **Step 3: Create Triton-Ascend skill files**

Create `distill/geak/skills/triton_ascend/SKILL.md`:

```markdown
# Triton-Ascend Kernel Generation

Use these rules when writing `ModelNew` for Ascend NPU:

- Every compute operator must be implemented by `@triton.jit`.
- `torch` and `nn` are allowed only for parameter storage, tensor allocation, shape plumbing, and reading weights.
- Avoid launch grid dimensions above 65535.
- Reduce tile sizes if the compiler reports UB overflow.
- Use fp32 accumulators for convolutions and reductions.
- Always mask padding and tail lanes.
- Do not call `nn.Conv*`, `nn.Embedding`, `F.*`, torch compute functions, or tensor compute methods in `forward`.
```

Create `distill/geak/skills/triton_ascend/gotchas.md`:

```markdown
# Ascend Triton Gotchas

- If you see `grid should be less than 65536`, split work across another `program_id` axis or increase work per program.
- If you see `ub overflow`, reduce `BLOCK_OC`, `BLOCK_OW`, `BLOCK_K`, or accumulator rank.
- Keep padding and tail loads masked; clamp addresses only when the lane is masked out.
- For Conv1d/2d/3d, calculate output shape exactly from stride, padding, dilation, and kernel size.
- For ModuleDict references, unroll the known modules and call Triton wrappers on their weights and biases.
- For Embedding, use a Triton gather kernel over integer ids.
```

- [ ] **Step 4: Create minimal template files**

Create `distill/geak/skills/triton_ascend/templates/conv1d.py`:

```python
# Conv1d template: pure Triton, no nn.Conv1d call in forward.
# Use a grid shaped as (N, ceil(OW / BLOCK_OW)) and keep each dimension below 65535.
@triton.jit
def conv1d_kernel(X, W, B, Y, W_IN, OW, IC: tl.constexpr, OC: tl.constexpr, KW: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_OC: tl.constexpr, BLOCK_OW: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // tl.cdiv(OW, BLOCK_OW)
    ow_block = pid % tl.cdiv(OW, BLOCK_OW)
    oc = tl.arange(0, BLOCK_OC)
    ow = ow_block * BLOCK_OW + tl.arange(0, BLOCK_OW)
    acc = tl.zeros((BLOCK_OC, BLOCK_OW), dtype=tl.float32)
    for ic in tl.static_range(0, IC):
        for kw in tl.static_range(0, KW):
            iw = ow + kw
            x = tl.load(X + n * IC * W_IN + ic * W_IN + iw, mask=ow < OW, other=0.0)
            w = tl.load(W + oc * IC * KW + ic * KW + kw, mask=oc < OC, other=0.0)
            acc += w[:, None] * x[None, :]
    if HAS_BIAS:
        b = tl.load(B + oc, mask=oc < OC, other=0.0)
        acc += b[:, None]
    tl.store(Y + n * OC * OW + oc[:, None] * OW + ow[None, :], acc, mask=(oc[:, None] < OC) & (ow[None, :] < OW))
```

Create `distill/geak/skills/triton_ascend/templates/conv2d.py` by copying the existing `distill/geak/templates/conv.py` content and adding this header:

```python
# Conv2d template for Ascend NPU. Keep grid axes below 65535 and reduce BLOCK_W on UB overflow.
```

Create `distill/geak/skills/triton_ascend/templates/conv3d.py`:

```python
# Conv3d template guidance:
# Add a depth loop and depth program_id to the Conv2d skeleton.
# Keep the accumulator rank low: avoid BLOCK_OD x BLOCK_OH x BLOCK_OW x BLOCK_OC tiles.
# Prefer one output depth row or one output spatial strip per program.
```

Create `distill/geak/skills/triton_ascend/templates/embedding_gather.py`:

```python
# Embedding template: replace nn.Embedding with a Triton gather.
@triton.jit
def embedding_gather_kernel(Ids, Weight, Out, M, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    ids = tl.load(Ids + m, mask=m < M, other=0)
    vals = tl.load(Weight + ids[:, None] * D + d[None, :], mask=(m[:, None] < M) & (d[None, :] < D), other=0.0)
    tl.store(Out + m[:, None] * D + d[None, :], vals, mask=(m[:, None] < M) & (d[None, :] < D))
```

Create `distill/geak/skills/triton_ascend/templates/elementwise_epilogue.py`:

```python
# Fuse simple elementwise ops into the producing kernel epilogue:
# ReLU: acc = tl.maximum(acc, 0.0)
# abs: acc = tl.abs(acc)
# clamp min/max: acc = tl.minimum(tl.maximum(acc, min_value), max_value)
# tanh: acc = 2.0 / (1.0 + tl.exp(-2.0 * acc)) - 1.0
```

Create `distill/geak/skills/triton_ascend/templates/module_dict_unroll.py`:

```python
# ModuleDict unroll guidance:
# Do not iterate `for module in self.module_dict.values(): x = module(x)`.
# Read known entries by key, for example `self.module_dict["conv1"].weight`, and call Triton wrappers.
# For conv/relu/conv/relu, call conv2d wrapper twice and fuse ReLU in each conv epilogue.
```

- [ ] **Step 5: Modify `distill/geak/rag.py`**

Add reference-code classification while keeping `retrieve(problem_name)` compatible:

```python
SKILL_DIR = os.path.join(HERE, "skills", "triton_ascend")
ASCEND_TPL_DIR = os.path.join(SKILL_DIR, "templates")


def classify_reference_code(reference_code: str) -> list:
    text = reference_code or ""
    ops = []
    checks = [
        ("conv1d", "Conv1d" in text or "F.conv1d" in text),
        ("conv2d", "Conv2d" in text or "F.conv2d" in text),
        ("conv3d", "Conv3d" in text or "F.conv3d" in text),
        ("embedding", "Embedding" in text),
        ("module_dict", "ModuleDict" in text),
        ("elementwise", any(s in text for s in ("torch.relu", "ReLU", "torch.abs", "torch.clamp", "Tanh"))),
    ]
    for op, present in checks:
        if present and op not in ops:
            ops.append(op)
    return ops


def _load_skill_file(rel):
    p = os.path.join(SKILL_DIR, rel)
    return open(p).read() if os.path.exists(p) else ""


def retrieve(problem_name: str, reference_code: str = None, max_templates: int = 4) -> list:
    files = []
    if reference_code:
        ops = classify_reference_code(reference_code)
        op_files = {
            "conv1d": ["conv1d.py"],
            "conv2d": ["conv2d.py"],
            "conv3d": ["conv3d.py"],
            "embedding": ["embedding_gather.py"],
            "module_dict": ["module_dict_unroll.py"],
            "elementwise": ["elementwise_epilogue.py"],
        }
        for op in ops:
            files.extend(op_files.get(op, []))
        loaded = [_load_skill_file("gotchas.md")]
        for fn in files[:max_templates]:
            p = os.path.join(ASCEND_TPL_DIR, fn)
            if os.path.exists(p):
                loaded.append(open(p).read())
        return [t for t in loaded if t]
    return _retrieve_by_name(problem_name, max_templates=max_templates)
```

Keep the existing name-based retrieval by moving its current body into `_retrieve_by_name()`.

- [ ] **Step 6: Run RAG tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_rag.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add distill/geak/rag.py distill/geak/tests/test_rag.py distill/geak/skills/triton_ascend
git commit -m "Add reference-code RAG for NPU kernels"
```

---

### Task 4: GEAK Loop Integration

**Files:**
- Modify: `distill/geak/geak_loop.py`
- Modify: `distill/geak/tests/test_geak_loop.py`

- [ ] **Step 1: Write failing loop tests**

Append to `distill/geak/tests/test_geak_loop.py`:

```python

def test_preflight_failure_skips_eval_and_records_metadata():
    ask, calls = _ask_factory(["```python\nclass ModelNew:\n    def forward(self, x):\n        return torch.relu(x)\n```"])
    eval_calls = {"n": 0}
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        eval_calls["n"] += 1
        return {"correct": True, "ast_compliant": True, "speedup": 1.0}
    def preflight_fn(code):
        return {"status": "failed", "violations": [{"line": 3, "text": "torch.relu(x)"}]}
    res = run_problem(PROB, ask, eval_fn, retrieve_fn=lambda name, ref=None: [], goal="correct", max_rounds=1, preflight_fn=preflight_fn)
    assert eval_calls["n"] == 0
    assert res["rounds"][0]["preflight"]["status"] == "failed"
    assert res["rounds"][0]["failure_category"] == "static_decoy"


def test_retrieve_gets_reference_code():
    seen = {}
    ask, calls = _ask_factory(["```python\nclass ModelNew\n```"])
    def retrieve_fn(name, reference_code=None):
        seen["name"] = name
        seen["reference_code"] = reference_code
        return ["TPL"]
    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "speedup": 1.0, "compiled": True, "decoy_kernel": False}
    run_problem(PROB, ask, eval_fn, retrieve_fn=retrieve_fn, goal="correct", max_rounds=1)
    assert seen["name"] == PROB["name"]
    assert seen["reference_code"] == PROB["reference_code"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_geak_loop.py -q
```

Expected: FAIL because `run_problem()` does not accept `preflight_fn` and RAG is called with one argument.

- [ ] **Step 3: Modify `distill/geak/geak_loop.py`**

Add imports:

```python
from geak.preflight import check_kernel_code, make_preflight_verdict
from geak.verdicts import classify_verdict, is_infra_failure
```

Add helper functions:

```python
def _retrieve_templates(retrieve_fn, name, ref):
    try:
        return retrieve_fn(name, ref)
    except TypeError:
        return retrieve_fn(name)


def _initial_messages(prob, retrieve_fn, system):
    name = prob["name"]
    ref = prob["reference_code"]
    templates = _retrieve_templates(retrieve_fn, name, ref) or []
    tpl_block = ("\n\nReference Triton-Ascend patterns you may adapt:\n" +
                 "\n---\n".join(templates)) if templates else ""
    return [{"role": "system", "content": system},
            {"role": "user", "content": prob["prompt_text"] + tpl_block}]
```

Replace `_record()` with:

```python
def _record(rounds, ev, code, phase, r, preflight=None, feedback_text=None):
    rounds.append({
        "phase": phase,
        "round": r,
        "eval": ev,
        "kernel_code": code,
        "preflight": preflight,
        "failure_category": classify_verdict(ev),
        "feedback_text": feedback_text,
    })
```

Change `_run_problem_goal()` signature:

```python
def _run_problem_goal(prob, ask_fn, eval_fn, retrieve_fn, goal, max_rounds,
                      system="You are an expert Triton kernel engineer.",
                      preflight_fn=check_kernel_code):
```

Inside the round loop, before `_eval_candidate()`:

```python
        preflight = preflight_fn(code) if preflight_fn else {"status": "passed", "violations": []}
        if preflight.get("status") == "failed":
            ev = make_preflight_verdict(preflight)
        else:
            ev = _eval_candidate(eval_fn, ref, code, f"{name}_{goal[0]}{r}_{uuid.uuid4().hex[:8]}", ep)
```

After strict-pass logic, create and record feedback:

```python
        feedback_text = None
        if not strict or goal == "fast":
            feedback_text = _goal_feedback(goal, ev, best)
        _record(rounds, ev, code, goal, r, preflight=preflight, feedback_text=feedback_text)
```

Then append `feedback_text` to messages only when it is not `None`:

```python
        if feedback_text is not None:
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": feedback_text})
```

Update `run_problem()` signature to accept `preflight_fn=check_kernel_code` and pass it into goal mode. For legacy mode, pass the same argument or leave legacy unchanged if not used by NPU runs.

- [ ] **Step 4: Run loop tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_geak_loop.py -q
```

Expected: PASS.

- [ ] **Step 5: Run the core test slice**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_geak_loop.py distill/geak/tests/test_preflight.py distill/geak/tests/test_verdicts.py distill/geak/tests/test_reflector.py distill/geak/tests/test_rag.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add distill/geak/geak_loop.py distill/geak/tests/test_geak_loop.py
git commit -m "Run NPU preflight before remote eval"
```

---

### Task 5: Remote Infra Retry Handling

**Files:**
- Modify: `distill/geak/remote_eval_client.py`
- Modify: `distill/geak/tests/test_remote_eval_client.py`

- [ ] **Step 1: Write failing remote retry tests**

Append to `distill/geak/tests/test_remote_eval_client.py`:

```python

class FlakyRelay(FakeRelay):
    def __init__(self):
        super().__init__([{"task_id": "MINE", "correct": True, "compiled": True, "ast_compliant": True}])
        self.dequeue_calls = 0

    def dequeue(self, q):
        self.dequeue_calls += 1
        if self.dequeue_calls == 1:
            raise ConnectionError("Remote end closed connection without response")
        return super().dequeue(q)


def test_retries_transient_dequeue_error_without_new_code_enqueue():
    relay = FlakyRelay()
    rec = RemoteEvalClient(relay=relay, timeout=2, poll=0, infra_retries=1)
    out = rec.evaluate("ref", "kernel", "MINE", "Model")
    assert out["correct"] is True
    assert len(relay.code) == 1
    assert relay.dequeue_calls == 2


def test_timeout_verdict_marks_infra_failure():
    rec = RemoteEvalClient(relay=FakeRelay([]), timeout=0, poll=0, infra_retries=0)
    out = rec.evaluate("r", "k", "NOPE", "Model")
    assert out["compiled"] is None
    assert out["infra_failure"] is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_remote_eval_client.py -q
```

Expected: FAIL because `infra_retries` and `infra_failure` are not implemented.

- [ ] **Step 3: Modify `distill/geak/remote_eval_client.py`**

Update constructor:

```python
def __init__(self, relay=None, code_queue="code_queue", result_queue="result_queue",
             timeout=1800, poll=2.0, infra_retries=2):
    self.infra_retries = infra_retries
```

Add helper:

```python
def _infra_error_message(exc):
    text = str(exc)
    markers = ("Remote end closed", "Tunnel connection failed", "timed out", "407", "403", "504")
    return text if any(m in text for m in markers) else None
```

Inside `evaluate()`, keep a retry counter around `dequeue()`:

```python
        infra_errors = 0
        while True:
            try:
                item = self.relay.dequeue(self.result_queue)
            except Exception as e:
                msg = _infra_error_message(e)
                if msg and infra_errors < self.infra_retries:
                    infra_errors += 1
                    if self.poll:
                        time.sleep(self.poll)
                    continue
                return {"correct": False, "ast_compliant": None, "speedup": None,
                        "compiled": None, "decoy_kernel": None,
                        "error_message": msg or str(e), "diff": None,
                        "ast_violations": None, "infra_failure": bool(msg)}
```

Update timeout return:

```python
                return {"correct": False, "ast_compliant": None, "speedup": None,
                        "compiled": None, "decoy_kernel": None,
                        "error_message": f"remote eval timed out after {self.timeout}s",
                        "diff": None, "ast_violations": None,
                        "infra_failure": True}
```

- [ ] **Step 4: Run remote eval tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_remote_eval_client.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add distill/geak/remote_eval_client.py distill/geak/tests/test_remote_eval_client.py
git commit -m "Retry transient remote eval failures"
```

---

### Task 6: Prompt Hardening And Operational Validation

**Files:**
- Modify: `distill/geak/run_set.py`
- Modify: `distill/geak/tests/test_run_set_eval_backend.py`
- Optional create: `distill/geak/tests/test_run_set_prompt.py`

- [ ] **Step 1: Write failing prompt test**

Create `distill/geak/tests/test_run_set_prompt.py`:

```python
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.run_set import SYSTEM


def test_system_prompt_names_npu_failure_constraints():
    assert "nn.Conv" in SYSTEM
    assert "nn.Embedding" in SYSTEM
    assert "ModuleDict" in SYSTEM
    assert "65535" in SYSTEM or "65536" in SYSTEM
    assert "UB" in SYSTEM or "ub overflow" in SYSTEM.lower()
    assert "self-audit" in SYSTEM.lower() or "Before returning code" in SYSTEM
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_run_set_prompt.py -q
```

Expected: FAIL because current prompt does not include the new Ascend-specific checklist.

- [ ] **Step 3: Modify `distill/geak/run_set.py` system prompt**

Replace `SYSTEM` with:

```python
SYSTEM = (
    "You are an expert Triton-Ascend NPU kernel engineer. Output one complete runnable Python file "
    "in a single ```python block, last thing in your reply. The optimized module MUST be `class ModelNew` "
    "with the same constructor/forward signature plus get_inputs()/get_init_inputs(). HARD RULE: implement "
    "EVERY compute operator in real @triton.jit kernels. In forward you may use torch ONLY for plumbing: "
    "allocation, shape reads, dtype/device plumbing, reshape/view/permute, and reading weights/bias. "
    "Forbidden compute: no nn.Conv/nn.Linear/nn.Embedding/nn.Module calls, no ModuleDict execution loop, "
    "no F.*, no torch.relu/abs/clamp/matmul/conv/softmax/sum/mean/max/tanh, no `@`, and no tensor compute "
    "methods such as .sum/.mean/.max/.relu/.abs/.clamp. For Conv1d/2d/3d, exactly handle stride, padding, "
    "dilation, bias, output shape, masks, and activation order. For Embedding, use a Triton gather kernel. "
    "For ModuleDict, unroll known modules and pass their weights through Triton wrappers. Ascend constraints: "
    "keep each launch grid dimension below 65536; if UB overflow occurs, reduce BLOCK sizes and accumulator "
    "footprint. Before returning code, self-audit: no forbidden compute remains; every reference operator is "
    "implemented by Triton or a fused Triton epilogue; masks cover padding and tails; grid dimensions are safe. "
    "Inputs are randomized, so constant-fill tricks fail correctness."
)
```

- [ ] **Step 4: Run prompt test**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_run_set_prompt.py -q
```

Expected: PASS.

- [ ] **Step 5: Run full GEAK unit suite**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add distill/geak/run_set.py distill/geak/tests/test_run_set_prompt.py
git commit -m "Harden NPU generation prompt"
```

- [ ] **Step 7: Operational smoke test without CN sandbox**

Run a fake loop test by executing only unit tests and syntax checks:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m py_compile distill/geak/preflight.py distill/geak/verdicts.py distill/geak/geak_loop.py distill/geak/rag.py distill/geak/reflector.py distill/geak/remote_eval_client.py distill/geak/run_set.py
```

Expected: exit 0.

- [ ] **Step 8: CN validation run**

After code is pushed and CN worker is updated, run a new experiment with a clean output directory:

```bash
OUT_NAME=npu_conv10_xhigh_correct_r3_staticrag_$(date +%Y%m%d_%H%M%S) \
EVAL_BACKEND=npu_remote \
RELAY_URL=https://47.76.103.20.nip.io \
RELAY_TOKEN="$RELAY_TOKEN" \
OPUS_URL=http://127.0.0.1:8001 \
bash distill/geak/run_npu_conv10_xhigh.sh
```

Expected:

- `results.jsonl` reaches 10 lines.
- Decoy round count drops below the baseline.
- Infra failures are marked with `infra_failure=True` or `failure_category=remote_timeout_or_disconnect`.
- Strict pass rate is compared against baseline 3/10.

---

## Self-Review Checklist

- Spec coverage: static gate, RAG, Triton-Ascend bundle, feedback classifier, infra retry, transcript metadata, prompt hardening, and validation are each mapped to tasks.
- No placeholder text is intentionally left in task steps.
- Types are consistent: preflight result uses `{"status": "...", "violations": [...]}`; synthetic verdicts use existing eval verdict keys; failure categories come from `geak.verdicts.classify_verdict`.
- Backwards compatibility is preserved where current tests rely on `retrieve(problem_name)` and `run_problem()` without a preflight function.
