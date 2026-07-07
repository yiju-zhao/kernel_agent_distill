"""Local correctness gate: run a generated ModelNew against the torch reference on
the GB10 GPU (cheap, ~seconds) BEFORE shipping to the expensive Ascend eval. Catches
indexing + boundary bugs and returns LOCALIZED feedback (boundary vs interior).

Device caveat: GB10 is CUDA sm_121, not Ascend, so this validates the *algorithm/
indexing* (device-independent) — it does NOT reproduce Ascend compile/UB behaviour.
Use it to gate correctness-logic; the real Ascend eval still confirms compile+perf.
"""
import importlib.util
import os
import re
import tempfile
import uuid

import torch

RTOL = 1.220703125e-4  # 2**-13, matches the CN grader
ATOL = 1.0e-5


def _prep(code):
    code = re.sub(r"device\s*=\s*['\"]npu['\"]", "device='cuda'", code)
    code = code.replace(".npu()", ".cuda()")
    return code


def _exec(code):
    # @triton.jit needs a real source file (inspect.getsourcefile), so write+import.
    path = os.path.join(tempfile.gettempdir(), f"lpc_{uuid.uuid4().hex}.py")
    with open(path, "w") as f:
        f.write(_prep(code))
    name = "lpc_" + os.path.basename(path)[4:-3]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return vars(mod)


def _to_cuda(x):
    return x.cuda() if torch.is_tensor(x) else x


def _shape_copy(ref_state, new):
    """Best-effort weight alignment when param names don't match: copy by shape."""
    new_state = new.state_dict()
    used = set()
    for nk, nv in new_state.items():
        for rk, rv in ref_state.items():
            if rk not in used and rv.shape == nv.shape:
                nv.copy_(rv)
                used.add(rk)
                break


def _boundary_fraction(bad):
    """Fraction of wrong elements that lie on the outer 1-px ring of the last 2 dims."""
    if bad.dim() < 2:
        return 0.0
    border = torch.zeros_like(bad, dtype=torch.bool)
    border[..., 0, :] = True
    border[..., -1, :] = True
    border[..., :, 0] = True
    border[..., :, -1] = True
    tot = bad.sum().item()
    if tot == 0:
        return 0.0
    return (bad & border).sum().item() / tot


def local_correctness(reference_code, kernel_code, entry_point="Model"):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        rns = _exec(reference_code)
        kns = _exec(kernel_code)
        if "ModelNew" not in kns:
            return {"compiled": False, "correct": False, "pass_rate": 0.0,
                    "error_message": "local: no ModelNew class in kernel"}
        init = rns["get_init_inputs"]()
        ref = rns[entry_point](*init).cuda().eval()
        new = kns["ModelNew"](*init).cuda().eval()
        try:
            new.load_state_dict(ref.state_dict())
        except Exception:
            _shape_copy(ref.state_dict(), new)
        inputs = [_to_cuda(x) for x in rns["get_inputs"]()]
        with torch.no_grad():
            y_ref = ref(*inputs)
            y_new = new(*inputs)
    except Exception as e:
        return {"compiled": False, "correct": False, "pass_rate": 0.0,
                "error_message": f"local exec/compile error: {type(e).__name__}: {e}"}

    if not torch.is_tensor(y_new) or y_new.shape != y_ref.shape:
        got = tuple(y_new.shape) if torch.is_tensor(y_new) else type(y_new).__name__
        return {"compiled": True, "correct": False, "pass_rate": 0.0,
                "error_message": f"local: output shape mismatch {got} vs ref {tuple(y_ref.shape)}"}

    ok = torch.isclose(y_new.float(), y_ref.float(), rtol=RTOL, atol=ATOL)
    pass_rate = ok.float().mean().item() * 100.0
    if bool(ok.all()):
        return {"compiled": True, "correct": True, "pass_rate": pass_rate, "error_message": ""}

    bad = ~ok
    bf = _boundary_fraction(bad)
    n_bad, total = int(bad.sum().item()), bad.numel()
    if bf >= 0.8:
        where = "on the OUTPUT BOUNDARY ring — a padding/halo bug (mask AND address-clamp the borders)"
    elif pass_rate < 60.0:
        where = "STRUCTURAL/interior — an indexing bug (re-derive the (n,oh,ow)/(ic,kh,kw) decode; use vector FMA not tl.dot)"
    else:
        where = "mixed interior+boundary — re-check both index decode and padding"
    return {"compiled": True, "correct": False, "pass_rate": pass_rate,
            "boundary_fraction": bf,
            "error_message": (f"local mismatch: pass_rate={pass_rate:.3f}% ({n_bad}/{total} wrong); "
                              f"failures are {where}; boundary_fraction={bf:.2f}")}


# Borderline kernels (>= this pass_rate but not exact-allclose) are fp32
# accumulation-order rounding, not real bugs — CUDA rounding != Ascend rounding, so
# ship them to the real grader instead of blocking them locally.
PASSTHROUGH_PASS_RATE = 99.9


def _uses_tldot(code):
    return any("tl.dot(" in ln.split("#")[0] for ln in (code or "").splitlines())


def make_local_gated_eval(eval_fn, checker=local_correctness, force_vector=False):
    """Wrap an Ascend eval_fn with a GB10 local correctness gate: kernels that are
    already wrong in logic are caught locally (~seconds) with LOCALIZED feedback and
    never shipped to the expensive Ascend eval. Only logic-correct (or borderline
    fp32-rounding) kernels go to Ascend, which then confirms compile + strict-pass +
    speed. Cuts the gross-wrong failure buckets out of the slow loop."""
    def gated(reference_code, kernel_code, task_id, entry_point="Model", reference_backend="pytorch"):
        if force_vector and _uses_tldot(kernel_code):
            # Phase 2 enforcement: on the hard set fp32 tl.dot times out (507014) and
            # unfolded GEMM grids hit the 65535 limit. Reject statically (no eval) and
            # push the model onto the vector-FMA path (folded grid, always runs).
            return {
                "correct": False, "compiled": True, "ast_compliant": True, "decoy_kernel": False,
                "speedup": 0.0, "diff": None, "ast_violations": None,
                "failure_category": "tldot_forbidden",
                "error_message": "LOCAL GATE: tl.dot is disabled for conv on this hard set — fp32 tl.dot "
                                 "TIMES OUT on the Ascend Cube and unfolded GEMM grids exceed 65535. Rewrite "
                                 "with a per-tap rank-1 vector FMA (acc += w[:, None] * x[None, :], fp32) and "
                                 "a FOLDED 1-D launch grid (e.g. grid=(N*OH,)) — see the vector-FMA template.",
            }
        lv = checker(reference_code, kernel_code, entry_point)
        if lv.get("_skip"):
            return eval_fn(reference_code, kernel_code, task_id, entry_point, reference_backend)
        if not lv.get("correct") and (lv.get("pass_rate") or 0.0) < PASSTHROUGH_PASS_RATE:
            return {
                "correct": False,
                "compiled": lv.get("compiled", False),
                "ast_compliant": True,
                "decoy_kernel": False,
                "speedup": 0.0,
                "diff": None,
                "ast_violations": None,
                "failure_category": "local_precheck_fail",
                "error_message": "LOCAL PRE-CHECK (GB10, not shipped to Ascend): "
                                 + (lv.get("error_message") or ""),
                "local_precheck": lv,
            }
        return eval_fn(reference_code, kernel_code, task_id, entry_point, reference_backend)
    return gated


def local_correctness_safe(reference_code, kernel_code, entry_point="Model", timeout=120):
    """Isolated variant: runs local_correctness in a child process with a timeout, so a
    hanging/segfaulting generated kernel cannot take down an autonomous run."""
    import json as _json
    import subprocess
    import sys as _sys
    payload = _json.dumps({"ref": reference_code, "kernel": kernel_code, "entry": entry_point})
    p = os.path.join(tempfile.gettempdir(), f"lpc_in_{uuid.uuid4().hex}.json")
    with open(p, "w") as f:
        f.write(payload)
    try:
        out = subprocess.run([_sys.executable, "-m", "geak.local_precheck", p],
                             capture_output=True, text=True, timeout=timeout,
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    except subprocess.TimeoutExpired:
        return {"compiled": True, "correct": False, "pass_rate": 0.0,
                "error_message": f"local timeout after {timeout}s (kernel likely hangs/too slow) — simplify"}
    except Exception as e:  # noqa
        return {"compiled": None, "correct": None, "error_message": f"local runner error: {e}", "_skip": True}
    line = (out.stdout or "").strip().splitlines()
    for ln in reversed(line):
        if ln.startswith("{"):
            try:
                return _json.loads(ln)
            except Exception:  # noqa
                break
    return {"compiled": None, "correct": None,
            "error_message": f"local runner no-verdict (rc={out.returncode}): {(out.stderr or '')[:200]}",
            "_skip": True}


if __name__ == "__main__":
    import json as _json
    import sys as _sys
    data = _json.load(open(_sys.argv[1]))
    v = local_correctness(data["ref"], data["kernel"], data.get("entry", "Model"))
    print(_json.dumps(v))
