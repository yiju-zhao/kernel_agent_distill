from test_shim_server import load_shim


def test_is_allowed_queue_accepts_bare_and_namespaced():
    shim = load_shim()
    assert shim.is_allowed_queue("code_queue")
    assert shim.is_allowed_queue("result_ctrl")
    assert shim.is_allowed_queue("code_ctrl:gb10a")
    assert shim.is_allowed_queue("result_queue:GB10-b_1")
    assert shim.is_allowed_queue("code_queue:S1:gb10a")        # server-addressed
    assert shim.is_allowed_queue("code_ctrl:srv-1:GB10-b_1")   # both ids, full charset


def test_is_allowed_queue_rejects_bad():
    shim = load_shim()
    assert not shim.is_allowed_queue("evil")
    assert not shim.is_allowed_queue("code_queue:a:b:c")        # three segments
    assert not shim.is_allowed_queue("code_queue:")             # empty 1st segment
    assert not shim.is_allowed_queue("code_queue:S1:")          # empty 2nd segment
    assert not shim.is_allowed_queue("code_queue::a")           # empty 1st, present 2nd
    assert not shim.is_allowed_queue("code_queue:" + "x" * 65)  # 1st too long
    assert not shim.is_allowed_queue("code_queue:S1:" + "x" * 65)  # 2nd too long
    assert not shim.is_allowed_queue("other_queue:gb10a")       # not a known base
    assert not shim.is_allowed_queue("code_queue:bad host")     # space
    assert not shim.is_allowed_queue("code_queue:S1:bad host")  # space in 2nd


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
    shim.enqueue("code_queue:S1:gb10a", {"task_id": "p2#r0"})
    assert shim.live_queue_stats()["code_queue:S1:gb10a"] == 1
    assert shim.dequeue("code_queue:S1:gb10a") == {"task_id": "p2#r0"}
    assert "code_queue:S1:gb10a" not in shim.live_queue_stats()


def test_debug_queues_allowed():
    shim = load_shim()
    assert shim.is_allowed_queue("debug_q")
    assert shim.is_allowed_queue("debug_resp")
    assert shim.is_allowed_queue("debug_q:S1")
    assert shim.is_allowed_queue("debug_resp:S1")
    assert not shim.is_allowed_queue("debug_q:bad id")   # space -> rejected
    assert not shim.is_allowed_queue("debug_nope")
