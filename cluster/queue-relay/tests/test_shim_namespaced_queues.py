from test_shim_server import load_shim


def test_is_allowed_queue_accepts_bare_and_namespaced():
    shim = load_shim()
    assert shim.is_allowed_queue("code_queue")
    assert shim.is_allowed_queue("result_ctrl")
    assert shim.is_allowed_queue("code_ctrl:gb10a")
    assert shim.is_allowed_queue("result_queue:GB10-b_1")


def test_is_allowed_queue_rejects_bad():
    shim = load_shim()
    assert not shim.is_allowed_queue("evil")
    assert not shim.is_allowed_queue("code_queue:bad:name")     # two colons
    assert not shim.is_allowed_queue("code_queue:")             # empty host
    assert not shim.is_allowed_queue("code_queue:" + "x" * 65)  # host too long
    assert not shim.is_allowed_queue("other_queue:gb10a")       # not a known base
    assert not shim.is_allowed_queue("code_queue:bad host")     # space


def test_namespaced_enqueue_dequeue_and_live_stats(monkeypatch, tmp_path):
    shim = load_shim()
    monkeypatch.setattr(shim, "DB", str(tmp_path / "queue.db"))
    shim._db().close()
    shim.enqueue("code_queue:gb10a", {"task_id": "p1#r0"})
    s = shim.live_queue_stats()
    assert s["code_queue:gb10a"] == 1
    assert s["code_queue"] == 0                         # bare base always present at 0
    assert shim.dequeue("code_queue:gb10a") == {"task_id": "p1#r0"}
    assert "code_queue:gb10a" not in shim.live_queue_stats()   # drained-empty queue drops out
