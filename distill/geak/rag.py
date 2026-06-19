"""Tiny keyword-based RAG over a flat store of pure-Triton reference templates."""
import os, glob, re
HERE = os.path.dirname(os.path.abspath(__file__))
TPL_DIR = os.path.join(HERE, "templates")
SKILL_DIR = os.path.join(HERE, "skills", "triton_ascend")
ASCEND_TPL_DIR = os.path.join(SKILL_DIR, "templates")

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

def classify_reference_code(reference_code: str) -> list:
    text = reference_code or ""
    lower = text.lower()
    ops = []
    elementwise_names = (
        "relu", "abs", "clamp", "tanh", "sigmoid", "gelu", "silu",
        "add", "mul", "div", "exp", "sqrt",
    )
    checks = [
        ("convtranspose1d", bool(re.search(r"(?:\b|\.)convtranspose1d\s*\(", lower) or
                                  re.search(r"(?:\b|\.)conv_transpose1d\s*\(", lower))),
        ("convtranspose2d", bool(re.search(r"(?:\b|\.)convtranspose2d\s*\(", lower) or
                                  re.search(r"(?:\b|\.)conv_transpose2d\s*\(", lower))),
        ("convtranspose3d", bool(re.search(r"(?:\b|\.)convtranspose3d\s*\(", lower) or
                                  re.search(r"(?:\b|\.)conv_transpose3d\s*\(", lower))),
        ("conv1d", bool(re.search(r"(?:\b|\.)conv1d\s*\(", lower))),
        ("conv2d", bool(re.search(r"(?:\b|\.)conv2d\s*\(", lower))),
        ("conv3d", bool(re.search(r"(?:\b|\.)conv3d\s*\(", lower))),
        ("embedding", bool(re.search(r"(?:\b|\.)embedding\s*\(", lower))),
        ("module_dict", bool(re.search(r"(?:\b|\.)moduledict\s*\(", lower))),
        ("elementwise", any(
            re.search(r"(?:\b|\.)" + re.escape(name) + r"\s*\(", lower)
            for name in elementwise_names
        )),
    ]
    for op, present in checks:
        if present and op not in ops:
            ops.append(op)
    return ops

def _load_skill_file(rel):
    p = os.path.join(SKILL_DIR, rel)
    return open(p).read() if os.path.exists(p) else ""

def _retrieve_by_name(problem_name: str, max_templates: int = 2) -> list:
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

def _dedupe_texts(texts):
    out, seen = [], set()
    for text in texts:
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out

def retrieve(problem_name: str, reference_code: str = None, max_templates: int = 4) -> list:
    if isinstance(reference_code, int) and max_templates == 4:
        max_templates = reference_code
        reference_code = None

    files = []
    if reference_code:
        ops = classify_reference_code(reference_code)
        op_files = {
            "convtranspose1d": ["conv1d.py"],
            "convtranspose2d": ["conv2d.py"],
            "convtranspose3d": ["conv3d.py"],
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
        loaded.extend(_retrieve_by_name(problem_name, max_templates=max_templates))
        return _dedupe_texts(loaded)
    return _retrieve_by_name(problem_name, max_templates=max_templates)
