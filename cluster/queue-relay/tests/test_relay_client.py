import json
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relay_client import Relay


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self.lines)


class FakeOpener:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def open(self, req, timeout):
        self.requests.append((req, timeout))
        return self.response


def test_stream_dequeue_yields_json_events():
    response = FakeResponse([
        b'{"type":"heartbeat","ts":1.0}\n',
        b"\n",
        b'{"type":"item","item":{"task_id":"T1"}}\n',
    ])
    opener = FakeOpener(response)
    relay = Relay("https://relay.example", "tok")
    relay._op = opener

    events = list(relay.stream_dequeue("code_queue"))

    assert events == [
        {"type": "heartbeat", "ts": 1.0},
        {"type": "item", "item": {"task_id": "T1"}},
    ]
    req, timeout = opener.requests[0]
    assert req.full_url == "https://relay.example/stream_dequeue"
    assert req.get_method() == "POST"
    assert json.loads(req.data.decode()) == {"queue": "code_queue"}
    assert req.headers["Authorization"] == "Bearer tok"
    assert timeout == relay.timeout
