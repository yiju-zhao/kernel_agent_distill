import io
import json
import socket
import ssl
import sys
from pathlib import Path
from unittest import mock


def load_shim():
    path = Path(__file__).resolve().parents[1] / "shim.py"
    sys.modules.pop("queue_relay_shim_under_test", None)
    spec = __import__("importlib.util").util.spec_from_file_location(
        "queue_relay_shim_under_test", path
    )
    module = __import__("importlib.util").util.module_from_spec(spec)
    with mock.patch("builtins.open", mock.mock_open(read_data="test-token\n")):
        spec.loader.exec_module(module)
    return module


class FakeTLSContext:
    def __init__(self, wrapped=None, error=None):
        self.wrapped = wrapped or FakeWrappedSocket()
        self.error = error
        self.wrap_calls = []

    def wrap_socket(self, request, server_side):
        self.wrap_calls.append((request, server_side))
        if self.error:
            raise self.error
        return self.wrapped


class FakeWrappedSocket:
    def __init__(self):
        self.timeouts = []

    def settimeout(self, timeout):
        self.timeouts.append(timeout)


class FakeListenSocket:
    def __init__(self):
        self.options = []
        self.bound = None
        self.backlog = None
        self.closed = False

    def setsockopt(self, *args):
        self.options.append(args)

    def bind(self, address):
        self.bound = address

    def listen(self, backlog):
        self.backlog = backlog

    def getsockname(self):
        return self.bound

    def close(self):
        self.closed = True


def test_build_server_keeps_listening_socket_plain_until_accept():
    shim = load_shim()
    ctx = FakeTLSContext()
    listener = FakeListenSocket()
    with mock.patch("socket.socket", lambda *args, **kwargs: listener):
        server = shim.build_server(("127.0.0.1", 0), ctx)
    try:
        assert server.socket is listener
        assert ctx.wrap_calls == []
    finally:
        server.server_close()


def test_tls_handshake_runs_inside_worker_thread():
    shim = load_shim()
    wrapped = FakeWrappedSocket()
    ctx = FakeTLSContext(wrapped=wrapped)
    listener = FakeListenSocket()
    with mock.patch("socket.socket", lambda *args, **kwargs: listener):
        server = shim.build_server(("127.0.0.1", 0), ctx)
    raw_sock, peer_sock = socket.socketpair()
    finished = []
    closed = []
    try:
        server.finish_request = lambda request, addr: finished.append((request, addr))
        server.shutdown_request = lambda request: closed.append(request)

        server.process_request_thread(raw_sock, ("client", 1234))

        assert ctx.wrap_calls == [(raw_sock, True)]
        assert finished == [(wrapped, ("client", 1234))]
        assert closed == [wrapped]
    finally:
        raw_sock.close()
        peer_sock.close()
        server.server_close()


def test_tls_handshake_failure_stays_in_worker_thread():
    shim = load_shim()
    raw_sock, peer_sock = socket.socketpair()
    ctx = FakeTLSContext(error=ssl.SSLError("bad handshake"))
    listener = FakeListenSocket()
    with mock.patch("socket.socket", lambda *args, **kwargs: listener):
        server = shim.build_server(("127.0.0.1", 0), ctx)
    finished = []
    closed = []
    try:
        server.finish_request = lambda request, addr: finished.append((request, addr))
        server.shutdown_request = lambda request: closed.append(request)

        server.process_request_thread(raw_sock, ("client", 1234))

        assert ctx.wrap_calls == [(raw_sock, True)]
        assert finished == []
        assert closed == [raw_sock]
    finally:
        raw_sock.close()
        peer_sock.close()
        server.server_close()


def test_send_closes_http_connection():
    shim = load_shim()
    handler = shim.H.__new__(shim.H)
    headers = {}
    handler.wfile = io.BytesIO()
    handler.send_response = lambda code: setattr(handler, "code", code)
    handler.send_header = lambda key, value: headers.setdefault(key, value)
    handler.end_headers = lambda: None

    handler._send(200, {"ok": True})

    assert handler.code == 200
    assert headers["Connection"] == "close"
    assert handler.close_connection is True
    assert handler.wfile.getvalue() == b'{"ok": true}'


class BrokenPipeBuffer(io.BytesIO):
    def write(self, data):
        raise BrokenPipeError("client disconnected")


def test_stream_event_writes_chunked_ndjson_line():
    shim = load_shim()
    handler = shim.H.__new__(shim.H)
    handler.wfile = io.BytesIO()

    handler._write_stream_event({"type": "heartbeat", "ts": 1.25})

    raw = handler.wfile.getvalue()
    size, payload, trailer = raw.split(b"\r\n", 2)
    assert int(size, 16) == len(payload)
    assert json.loads(payload.decode()) == {"type": "heartbeat", "ts": 1.25}
    assert payload.endswith(b"\n")
    assert trailer == b""


def test_stream_headers_use_chunked_ndjson():
    shim = load_shim()
    handler = shim.H.__new__(shim.H)
    headers = {}
    handler.wfile = io.BytesIO()
    handler.send_response = lambda code: setattr(handler, "code", code)
    handler.send_header = lambda key, value: headers.setdefault(key, value)
    handler.end_headers = lambda: None

    handler._send_stream_headers()

    assert handler.code == 200
    assert headers["Content-Type"] == "application/x-ndjson"
    assert headers["Transfer-Encoding"] == "chunked"
    assert headers["Connection"] == "keep-alive"
    assert handler.close_connection is True


def test_stream_event_disconnect_returns_false():
    shim = load_shim()
    handler = shim.H.__new__(shim.H)
    handler.wfile = BrokenPipeBuffer()

    assert handler._write_stream_event({"type": "heartbeat"}) is False


def test_stream_dequeue_emits_existing_item_and_removes_it(monkeypatch, tmp_path):
    shim = load_shim()
    monkeypatch.setattr(shim, "STREAM_HEARTBEAT", 0.001)
    monkeypatch.setattr(shim, "DB", str(tmp_path / "queue.db"))
    shim._db().close()
    shim.enqueue("code_queue", {"task_id": "T-stream"})

    handler = shim.H.__new__(shim.H)
    handler.wfile = io.BytesIO()
    handler.close_connection = False
    handler.send_response = lambda code: setattr(handler, "code", code)
    handler.send_header = lambda key, value: None
    handler.end_headers = lambda: None

    events = []

    def fake_write(event):
        events.append(event)
        return len(events) < 2

    handler._write_stream_event = fake_write

    handler._stream_dequeue("code_queue")

    assert events[0] == {"type": "item", "item": {"task_id": "T-stream"}}
    assert events[1]["type"] == "heartbeat"
    assert shim.qlen("code_queue") == 0


def test_stream_dequeue_emits_heartbeat_when_empty(monkeypatch, tmp_path):
    shim = load_shim()
    monkeypatch.setattr(shim, "DB", str(tmp_path / "queue.db"))
    monkeypatch.setattr(shim, "STREAM_HEARTBEAT", 0.001)
    shim._db().close()

    handler = shim.H.__new__(shim.H)
    handler.wfile = io.BytesIO()
    handler.close_connection = False
    handler.send_response = lambda code: setattr(handler, "code", code)
    handler.send_header = lambda key, value: None
    handler.end_headers = lambda: None

    calls = {"n": 0}

    def fake_write(event):
        calls["n"] += 1
        return calls["n"] < 2

    handler._write_stream_event = fake_write

    handler._stream_dequeue("code_queue")

    assert calls["n"] == 2


def test_stream_dequeue_does_not_prefetch_second_item_before_result(monkeypatch, tmp_path):
    shim = load_shim()
    monkeypatch.setattr(shim, "DB", str(tmp_path / "queue.db"))
    monkeypatch.setattr(shim, "STREAM_HEARTBEAT", 0.001)
    shim._db().close()
    shim.enqueue("code_queue", {"task_id": "T1"})
    shim.enqueue("code_queue", {"task_id": "T2"})

    handler = shim.H.__new__(shim.H)
    handler.wfile = io.BytesIO()
    handler.close_connection = False
    handler.send_response = lambda code: setattr(handler, "code", code)
    handler.send_header = lambda key, value: None
    handler.end_headers = lambda: None

    events = []

    def fake_write(event):
        events.append(event)
        return len(events) < 3

    handler._write_stream_event = fake_write

    handler._stream_dequeue("code_queue")

    assert events[0] == {"type": "item", "item": {"task_id": "T1"}}
    assert events[1]["type"] == "heartbeat"
    assert events[2]["type"] == "heartbeat"
    assert shim.qlen("code_queue") == 1
