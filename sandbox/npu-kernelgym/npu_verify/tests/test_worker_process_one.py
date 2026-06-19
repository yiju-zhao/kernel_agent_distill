import json
import os

import pytest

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


def test_process_one_compacts_large_raw_payload(monkeypatch):
    relay = FakeRelay()
    task = {"task_id": "T-compact", "reference_code": "r", "kernel_code": "k", "entry_point": "Model"}
    fake_eval = lambda t: {
        "compiled": True,
        "correctness": False,
        "decoy_kernel": False,
        "speedup": 0.0,
        "metadata": {
            "correctness_detail": "x" * 7000,
            "profiling": {"kernels": list(range(200))},
            "max_difference": ["1.0"],
        },
    }

    w.process_one(relay, task, eval_on_sandbox=fake_eval)
    _q, item = relay.results[0]

    assert item["task_id"] == "T-compact"
    assert item["raw_truncated"] is True
    assert "profiling" not in item["raw"]["metadata"]
    assert len(item["error_message"]) < 6100
    assert len(item["raw"]["metadata"]["correctness_detail"]) < 6100


def test_process_one_sandbox_error_still_enqueues_failure():
    relay = FakeRelay()

    def boom(t):
        raise RuntimeError("npu OOM")

    w.process_one(relay, {"task_id": "T2"}, eval_on_sandbox=boom)
    q, item = relay.results[0]
    assert item["task_id"] == "T2" and item["compiled"] is False
    assert "npu OOM" in item["error_message"]


def test_process_one_spools_result_when_enqueue_fails(tmp_path):
    class FailingRelay(FakeRelay):
        def enqueue(self, q, item):
            raise RuntimeError("407 proxy auth")

    task = {"task_id": "T-spool", "reference_code": "r", "kernel_code": "k", "entry_point": "Model"}
    fake_eval = lambda t: {"compiled": True, "correctness": True, "decoy_kernel": False,
                           "speedup": 2.0, "metadata": {}}

    with pytest.raises(RuntimeError, match="407 proxy auth"):
        w.process_one(FailingRelay(), task, eval_on_sandbox=fake_eval, pending_dir=str(tmp_path))

    pending = list(tmp_path.glob("*.json"))
    assert len(pending) == 1
    item = json.loads(pending[0].read_text())
    assert item["task_id"] == "T-spool"
    assert item["correct"] is True
    assert item["speedup"] == 2.0


def test_flush_pending_results_enqueues_and_deletes(tmp_path):
    item = {"task_id": "T-pending", "correct": True}
    w.save_pending_result(str(tmp_path), item)

    relay = FakeRelay()
    assert w.flush_pending_results(relay, str(tmp_path)) == 1

    assert relay.results == [("result_queue", item)]
    assert list(tmp_path.glob("*.json")) == []


def test_flush_pending_results_compacts_existing_large_pending(tmp_path):
    item = {
        "task_id": "T-big-pending",
        "correct": False,
        "error_message": "y" * 7000,
        "raw": {
            "compiled": True,
            "correctness": False,
            "metadata": {
                "correctness_detail": "z" * 7000,
                "profiling": {"kernels": list(range(200))},
            },
        },
    }
    w.save_pending_result(str(tmp_path), item)

    relay = FakeRelay()
    assert w.flush_pending_results(relay, str(tmp_path)) == 1

    _q, sent = relay.results[0]
    assert sent["task_id"] == "T-big-pending"
    assert sent["raw_truncated"] is True
    assert "profiling" not in sent["raw"]["metadata"]
    assert len(sent["error_message"]) < 6100
    assert list(tmp_path.glob("*.json")) == []


def test_flush_pending_results_keeps_file_on_enqueue_failure(tmp_path):
    class FailingRelay(FakeRelay):
        def enqueue(self, q, item):
            raise RuntimeError("407 proxy auth")

    item = {"task_id": "T-stays", "correct": False}
    w.save_pending_result(str(tmp_path), item)

    with pytest.raises(RuntimeError, match="407 proxy auth"):
        w.flush_pending_results(FailingRelay(), str(tmp_path))

    assert len(list(tmp_path.glob("*.json"))) == 1


def test_run_poll_once_does_not_dequeue_when_pending_flush_fails(tmp_path):
    class FailingRelay(FakeRelay):
        def __init__(self):
            super().__init__()
            self.dequeue_calls = 0

        def enqueue(self, q, item):
            raise RuntimeError("407 proxy auth")

        def dequeue(self, q, wait=0):
            self.dequeue_calls += 1
            return None

    item = {"task_id": "T-blocks-new-work", "correct": False}
    w.save_pending_result(str(tmp_path), item)

    relay = FailingRelay()
    with pytest.raises(RuntimeError, match="407 proxy auth"):
        w.run_poll_once(relay, pending_dir=str(tmp_path), wait=0)

    assert relay.dequeue_calls == 0


def test_load_env_file_updates_proxy_vars(tmp_path, monkeypatch):
    env_file = tmp_path / ".relay.env"
    env_file.write_text(
        "# relay worker env\n"
        "export https_proxy=\"http://proxy.example:7788\"\n"
        "RELAY_DEQUEUE_WAIT=5\n"
    )
    monkeypatch.delenv("https_proxy", raising=False)
    monkeypatch.delenv("RELAY_DEQUEUE_WAIT", raising=False)

    w.load_env_file(str(env_file))

    assert os.environ["https_proxy"] == "http://proxy.example:7788"
    assert os.environ["RELAY_DEQUEUE_WAIT"] == "5"


def test_run_poll_once_uses_runtime_dequeue_wait(tmp_path, monkeypatch):
    class RecordingRelay(FakeRelay):
        def __init__(self):
            super().__init__()
            self.wait = None

        def dequeue(self, q, wait=0):
            self.wait = wait
            return None

    monkeypatch.setenv("RELAY_DEQUEUE_WAIT", "5")
    relay = RecordingRelay()

    assert w.run_poll_once(relay, pending_dir=str(tmp_path)) is False
    assert relay.wait == 5.0


def test_run_poll_loop_sleeps_after_empty_dequeue(tmp_path, monkeypatch):
    class EmptyRelay(FakeRelay):
        def __init__(self):
            super().__init__()
            self.dequeue_calls = 0

        def dequeue(self, q, wait=0):
            self.dequeue_calls += 1
            return None

    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setenv("RELAY_IDLE_SLEEP", "7")
    monkeypatch.setattr(w.time, "sleep", fake_sleep)
    relay = EmptyRelay()

    with pytest.raises(KeyboardInterrupt):
        w.run_poll_loop(relay, pending_dir=str(tmp_path))

    assert relay.dequeue_calls == 1
    assert sleeps == [7.0]


def test_run_poll_loop_uses_runtime_error_sleep(tmp_path, monkeypatch):
    class ErrorRelay(FakeRelay):
        def dequeue(self, q, wait=0):
            raise RuntimeError("407 proxy auth")

    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setenv("RELAY_ERROR_SLEEP", "13")
    monkeypatch.setattr(w.time, "sleep", fake_sleep)

    with pytest.raises(KeyboardInterrupt):
        w.run_poll_loop(ErrorRelay(), pending_dir=str(tmp_path))

    assert sleeps == [13.0]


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


def test_env_flag_true_values(monkeypatch):
    monkeypatch.setenv("RELAY_STREAM", "1")
    assert w._env_flag("RELAY_STREAM") is True
    monkeypatch.setenv("RELAY_STREAM", "true")
    assert w._env_flag("RELAY_STREAM") is True
    monkeypatch.setenv("RELAY_STREAM", "yes")
    assert w._env_flag("RELAY_STREAM") is True


def test_env_flag_false_values(monkeypatch):
    monkeypatch.delenv("RELAY_STREAM", raising=False)
    assert w._env_flag("RELAY_STREAM") is False
    monkeypatch.setenv("RELAY_STREAM", "0")
    assert w._env_flag("RELAY_STREAM") is False
    monkeypatch.setenv("RELAY_STREAM", "false")
    assert w._env_flag("RELAY_STREAM") is False


def test_handle_stream_event_ignores_heartbeat():
    calls = []
    handled = w.handle_stream_event(
        FakeRelay(),
        {"type": "heartbeat", "ts": 1.0},
        process_one_fn=lambda relay, task: calls.append(task),
    )
    assert handled is False
    assert calls == []


def test_handle_stream_event_processes_item():
    calls = []
    task = {"task_id": "T-stream"}
    handled = w.handle_stream_event(
        FakeRelay(),
        {"type": "item", "item": task},
        process_one_fn=lambda relay, task: calls.append(task),
    )
    assert handled is True
    assert calls == [task]


def test_run_stream_consumes_events():
    class StreamRelay(FakeRelay):
        def stream_dequeue(self, q):
            assert q == "code_queue"
            yield {"type": "heartbeat", "ts": 1.0}
            yield {"type": "item", "item": {"task_id": "T1"}}

    calls = []
    w.run_stream(
        StreamRelay(),
        process_one_fn=lambda relay, task: calls.append(task["task_id"]),
    )

    assert calls == ["T1"]
