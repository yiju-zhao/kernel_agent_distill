# distill/geak/tests/test_run_round_batch_cli.py
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geak import run_round_batch as cli


class FakeRelay:
    def __init__(self): self.q = {}
    def enqueue(self, q, i): self.q.setdefault(q, []).append(i); return len(self.q[q])
    def dequeue(self, q, wait=0):
        v = self.q.get(q, []); return v.pop(0) if v else None
    def stats(self): return {k: len(v) for k, v in self.q.items()}


def test_build_ctx_loads_problems(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"), system="sys", goal="correct")
    assert "p1" in ctx["problems"]
    assert ctx["problems"]["p1"]["problem_id"] == "p1"
    assert callable(ctx["ask_fn"]) and callable(ctx["retrieve_fn"])


def test_build_ctx_sets_host_id(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"), system="sys", goal="correct",
                        host_id="gb10a")
    assert ctx["host_id"] == "gb10a"


def test_build_ctx_defaults_host_id_empty(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"))
    assert ctx["host_id"] == ""


def test_build_ctx_sets_server_id(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"), system="sys", goal="correct",
                        host_id="gb10a", server_id="S1")
    assert ctx["server_id"] == "S1"


def test_build_ctx_defaults_server_id_empty(tmp_path):
    pj = tmp_path / "p.jsonl"
    pj.write_text(json.dumps({"name": "p1", "reference_code": "ref",
                              "entry_point": "Model", "prompt_text": "go"}) + "\n")
    ctx = cli.build_ctx(str(pj), str(tmp_path / "t.db"), FakeRelay(),
                        str(tmp_path / "state"))
    assert ctx["server_id"] == ""
