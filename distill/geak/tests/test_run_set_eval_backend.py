import importlib


def test_npu_remote_backend_uses_remote_client(monkeypatch):
    captured = {}

    class FakeREC:
        def __init__(self, *a, **k):
            pass

        def evaluate(self, ref, code, task_id, entry_point="Model", reference_backend="pytorch"):
            captured["called"] = task_id
            return {"correct": True, "compiled": True, "ast_compliant": True, "speedup": 1.0}

    import geak.remote_eval_client as rec_mod
    monkeypatch.setattr(rec_mod, "RemoteEvalClient", FakeREC)
    monkeypatch.setenv("EVAL_BACKEND", "npu_remote")
    rs = importlib.reload(importlib.import_module("geak.run_set"))
    fn = rs.make_eval_fn()
    out = fn("ref", "code", "tid-1", "Model")
    assert captured["called"] == "tid-1" and out["correct"] is True


def test_npu_remote_backend_passes_host_and_server_id_from_env(monkeypatch):
    captured = {}

    class FakeREC:
        def __init__(self, *a, **k):
            captured["kwargs"] = k

        def evaluate(self, *a, **k):
            return {"correct": True}

    import geak.remote_eval_client as rec_mod
    monkeypatch.setattr(rec_mod, "RemoteEvalClient", FakeREC)
    monkeypatch.setenv("EVAL_BACKEND", "npu_remote")
    monkeypatch.setenv("RELAY_HOST_ID", "gb10a")
    monkeypatch.setenv("RELAY_SERVER_ID", "S1")
    rs = importlib.reload(importlib.import_module("geak.run_set"))
    rs.make_eval_fn()
    assert captured["kwargs"].get("host_id") == "gb10a"
    assert captured["kwargs"].get("server_id") == "S1"


def test_default_backend_uses_local_evaluate(monkeypatch):
    monkeypatch.delenv("EVAL_BACKEND", raising=False)
    import geak.eval_client as ec
    monkeypatch.setattr(ec, "evaluate", lambda *a, **k: {"correct": False, "src": "local"})
    rs = importlib.reload(importlib.import_module("geak.run_set"))
    fn = rs.make_eval_fn()
    assert fn("r", "c", "t", "Model")["src"] == "local"
