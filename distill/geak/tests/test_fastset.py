import os, sys, json, subprocess
EXP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def test_fastset_has_8_gemm_matmul():
    subprocess.run([sys.executable, os.path.join(EXP, "geak/make_fastset.py")], check=True)
    rows = [json.loads(l) for l in open(os.path.join(EXP, "geak/fastset.jsonl")) if l.strip()]
    assert len(rows) == 8
    for r in rows:
        assert any(k in r["name"] for k in ("Gemm", "Matmul")), r["name"]
        assert "reference_code" in r and "prompt_text" in r and "name" in r
