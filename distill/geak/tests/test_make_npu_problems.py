import json
from geak.make_npu_problems import build_problem, build_all

REF = "import torch\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return x\n"


def test_build_problem_shape():
    p = build_problem("1082", REF)
    assert p["name"] == "1082"
    assert p["entry_point"] == "Model"
    assert p["reference_code"] == REF
    # prompt embeds the reference and asks for a Triton ModelNew on NPU
    assert "ModelNew" in p["prompt_text"]
    assert "Ascend" in p["prompt_text"] or "npu" in p["prompt_text"].lower()
    assert REF.strip() in p["prompt_text"]


def test_build_all_reads_dir(tmp_path):
    d = tmp_path / "probs"
    d.mkdir()
    (d / "1082.py").write_text(REF)
    (d / "200.py").write_text(REF)
    probs = build_all(str(d))
    assert len(probs) == 2
    assert {p["name"] for p in probs} == {"1082", "200"}
    assert all("reference_code" in p and "prompt_text" in p for p in probs)
    assert [p["idx"] for p in probs] == [0, 1]  # stable sorted order, enumerated
