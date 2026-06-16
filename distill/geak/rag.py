"""Tiny keyword-based RAG over a flat store of pure-Triton reference templates."""
import os, glob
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

def retrieve(problem_name: str, reference_code: str = None, max_templates: int = 4) -> list:
    if isinstance(reference_code, int) and max_templates == 4:
        max_templates = reference_code
        reference_code = None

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
