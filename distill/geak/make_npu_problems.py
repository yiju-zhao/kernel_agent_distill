"""Convert the 139 conv-not-pass reference .py files into a run_set-format JSONL.

Each .py is a KernelBench-style torch reference (class Model + get_inputs/get_init_inputs,
already NPU-adapted: device='npu', torch_npu transfer shim). We wrap each into the
{idx,name,reference_code,entry_point,prompt_text} dict run_set.py consumes.

Usage:
    PY=/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10
    $PY geak/make_npu_problems.py \
        --src ../data/drkernel_python_conv_not_pass \
        --out ../problems/problems_npu_conv.jsonl
"""
import argparse
import json
import os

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
