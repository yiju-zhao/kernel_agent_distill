from test_shim_server import load_shim


def test_control_queues_are_whitelisted():
    shim = load_shim()
    assert {"code_ctrl", "result_ctrl"} <= shim.ALLOWED_QUEUES


def test_control_queue_enqueue_dequeue_roundtrip(monkeypatch, tmp_path):
    shim = load_shim()
    monkeypatch.setattr(shim, "DB", str(tmp_path / "queue.db"))
    shim._db().close()
    shim.enqueue("code_ctrl", {"batch_id": "r0", "count": 2})
    assert shim.qlen("code_ctrl") == 1
    assert shim.dequeue("code_ctrl") == {"batch_id": "r0", "count": 2}
