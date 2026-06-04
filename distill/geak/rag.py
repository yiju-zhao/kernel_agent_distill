"""Tiny keyword-based RAG over a flat store of pure-Triton reference templates."""
import os, glob
HERE = os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(HERE, "templates")

# op-keyword -> template filename(s). Keyword match is case-insensitive on the problem name.
_MAP = {
    # conv FIRST so conv problems get the pure-Triton conv skeleton + matmul (im2col) reference
    # before generic reductions; substring match catches Conv2d/Conv3d/ConvTranspose{2,3}d.
    "conv": ["conv.py", "matmul_epilogue.py"],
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
