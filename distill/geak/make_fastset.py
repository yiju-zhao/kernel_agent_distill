"""Select the 8-problem GEMM/Matmul fast set from problems/problems_L2_100.jsonl."""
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
    src = os.path.join(EXP, "problems", "problems_L2_100.jsonl")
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
