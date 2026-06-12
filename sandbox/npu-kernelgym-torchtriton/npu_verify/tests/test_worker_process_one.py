import npu_verify_worker as w


class FakeRelay:
    def __init__(self):
        self.results = []

    def enqueue(self, q, item):
        self.results.append((q, item))

    def dequeue(self, q):
        return None


def test_process_one_maps_and_enqueues():
    relay = FakeRelay()
    task = {"task_id": "T1", "reference_code": "r", "kernel_code": "k", "entry_point": "Model"}
    fake_eval = lambda t: {"compiled": True, "correctness": True, "decoy_kernel": False,
                           "speedup": 1.7, "metadata": {}}
    w.process_one(relay, task, eval_on_sandbox=fake_eval)
    q, item = relay.results[0]
    assert q == "result_queue"
    assert item["task_id"] == "T1" and item["correct"] is True and item["speedup"] == 1.7


def test_process_one_sandbox_error_still_enqueues_failure():
    relay = FakeRelay()

    def boom(t):
        raise RuntimeError("npu OOM")

    w.process_one(relay, {"task_id": "T2"}, eval_on_sandbox=boom)
    q, item = relay.results[0]
    assert item["task_id"] == "T2" and item["compiled"] is False
    assert "npu OOM" in item["error_message"]


def test_read_env_api_port(tmp_path):
    f = tmp_path / ".env"
    f.write_text("REDIS_PORT=6390\nAPI_PORT=10920\nMETRICS_PORT=8010\n")
    assert w._read_env_api_port(str(f)) == 10920


def test_read_env_api_port_absent(tmp_path):
    f = tmp_path / ".env"
    f.write_text("REDIS_PORT=6390\n")  # no API_PORT line
    assert w._read_env_api_port(str(f)) is None
    assert w._read_env_api_port(str(tmp_path / "nope.env")) is None  # missing file


def test_resolve_url_explicit_override_wins(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("API_PORT=10920\n")
    monkeypatch.setenv("NPU_SANDBOX_URL", "http://localhost:9999")
    assert w.resolve_sandbox_url(str(f)) == "http://localhost:9999"


def test_resolve_url_from_env_api_port(tmp_path, monkeypatch):
    monkeypatch.delenv("NPU_SANDBOX_URL", raising=False)
    f = tmp_path / ".env"
    f.write_text("API_PORT=10920\n")
    assert w.resolve_sandbox_url(str(f)) == "http://localhost:10920"


def test_resolve_url_default_when_no_env(tmp_path, monkeypatch):
    monkeypatch.delenv("NPU_SANDBOX_URL", raising=False)
    assert w.resolve_sandbox_url(str(tmp_path / "nope.env")) == "http://localhost:10907"


def test_eval_on_sandbox_defaults_to_torch_backend_and_no_triton_detection(monkeypatch):
    import json

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"compiled": true, "correctness": true, "decoy_kernel": false}'

    def fake_urlopen(req, timeout):
        captured.update(json.loads(req.data.decode()))
        return FakeResponse()

    monkeypatch.setattr(w.urllib.request, "urlopen", fake_urlopen)

    w.eval_on_sandbox(
        {
            "task_id": "T-payload",
            "reference_code": "ref",
            "kernel_code": "kernel",
            "entry_point": "Model",
        }
    )

    assert captured["backend"] == "torch"
    assert captured["run_triton_detection"] is False
