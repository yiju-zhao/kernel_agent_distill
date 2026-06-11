#!/usr/bin/env python3
"""Pick ~5 mixed-difficulty problems from the validation parquet for the Stage 0 probe.

The validation set is KernelBench level-2 (fused ops). We deterministically pick a
spread of GEMM/matmul + conv problems, guaranteeing at least one hard op
(ConvTranspose3d). Each problem keeps the dataset's own prompt verbatim — that is
exactly what the 8B sees, so feeding it to Opus tests "Opus on the same task".

Output: problems.jsonl, one row per problem:
    {idx, name, problem_id, data_source, entry_point, reference_code, prompt_text}
"""
import argparse
import json
import os

import pandas as pd

PARQUET = "/home/yubaifeng/e84381970/third_party/KernelGYM/drkernel/data/hkust-nlp/validation_data_thinking.parquet"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "problems", "problems.jsonl")

# Substrings matched against extra_info["name"]; first match wins. Mixed difficulty,
# >=1 hard op. Edit this list to change the probe set.
TARGETS = [
    "76_Gemm_Add_ReLU",                  # simple gemm fusion
    "12_Gemm_Multiply_LeakyReLU",        # gemm + elementwise
    "99_Matmul_GELU_Softmax",            # matmul + softmax (reduction)
    "1_Conv2D_ReLU_BiasAdd",             # conv2d (medium)
    "100_ConvTranspose3d_Clamp_Min_Divide",  # transposed 3D conv (hard)
]


def prompt_to_text(prompt) -> str:
    # `prompt` is an ndarray/list of {"role","content"} dicts.
    return "\n\n".join(m["content"] for m in prompt)


def row_to_problem(df, i: int) -> dict:
    row = df.iloc[i]
    ei = row["extra_info"]
    return {
        "idx": int(i),
        "name": ei["name"],
        "problem_id": ei.get("problem_id"),
        "data_source": row["data_source"],
        "entry_point": "Model",  # kernel must define ModelNew (entry_point + "New")
        "reference_code": row["reward_model"]["ground_truth"],
        "prompt_text": prompt_to_text(row["prompt"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="emit every problem in the parquet, ignoring TARGETS")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    df = pd.read_parquet(PARQUET)

    if args.all:
        selected = [row_to_problem(df, i) for i in range(len(df))]
    else:
        by_name = {df.iloc[i]["extra_info"]["name"]: i for i in range(len(df))}
        selected = []
        for target in TARGETS:
            match = next((n for n in by_name if target in n), None)
            if match is None:
                print(f"[select] WARN: no problem matching '{target}', skipping")
                continue
            selected.append(row_to_problem(df, by_name[match]))

    with open(args.out, "w") as f:
        for p in selected:
            f.write(json.dumps(p) + "\n")

    print(f"[select] wrote {len(selected)} problems -> {args.out}")
    for p in selected:
        print(f"  - [{p['idx']:>3}] {p['name']}")


if __name__ == "__main__":
    main()
