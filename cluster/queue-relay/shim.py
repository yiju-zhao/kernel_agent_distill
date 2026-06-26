#!/usr/bin/env python3
"""Cross-site HTTPS queue relay (stdlib only) — runs on the relay VPS.

A tiny, token-authenticated, durable (SQLite) FIFO queue exposed over HTTPS.
It moves a code-generation -> verification -> feedback pipeline across a
corporate MITM gateway that blocks raw tunnels/bare-IP but allows ordinary
HTTPS to a *hostname* (see docs/distributed-inference-verification.md).

Endpoints (JSON):
  GET  /health                      -> {"ok": true}                (no auth)
  GET  /stats                       -> {"code_queue": n, ...}      (auth)
  POST /enqueue {"queue","item"}    -> {"ok": true, "id": <int>}   (auth)
  POST /dequeue {"queue","wait"?}   -> {"item": <obj|null>}        (auth)

Auth: header  Authorization: Bearer <TOKEN>   (TOKEN from token.txt beside this file)
Only queues in ALLOWED_QUEUES are accepted.
"""
import http.server, ssl, json, sqlite3, threading, time, os, hmac, re

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "queue.db")
TOKEN = open(os.path.join(BASE, "token.txt")).read().strip()
ALLOWED_QUEUES = {"code_queue", "result_queue", "code_ctrl", "result_ctrl",
                  "debug_q", "debug_resp"}
PORT = 443

_QUEUE_RE = re.compile(r"^(code_queue|code_ctrl|result_queue|result_ctrl|debug_q|debug_resp):[A-Za-z0-9_-]{1,64}(:[A-Za-z0-9_-]{1,64})?$")


def is_allowed_queue(name):
    """Accept the four bare base queues, `{base}:{host_id}`, or `{base}:{server_id}:{host_id}`."""
    return name in ALLOWED_QUEUES or bool(_QUEUE_RE.match(name))


def live_queue_stats():
    """Report every queue currently holding items, plus the bare bases at 0
    (so the drainer can discover active hosts from code_ctrl:* keys)."""
    c = _db()
    rows = c.execute("SELECT qname, COUNT(*) FROM q GROUP BY qname").fetchall()
    c.close()
    stats = {qn: 0 for qn in ALLOWED_QUEUES}
    for qname, n in rows:
        if is_allowed_queue(qname):
            stats[qname] = n
    return stats

_lock = threading.Lock()
_cv = threading.Condition(_lock)
MAX_DEQUEUE_WAIT = 55.0
TLS_HANDSHAKE_TIMEOUT = float(os.environ.get("RELAY_TLS_HANDSHAKE_TIMEOUT", "10"))
HTTP_REQUEST_TIMEOUT = float(os.environ.get("RELAY_HTTP_REQUEST_TIMEOUT", "70"))
LISTEN_BACKLOG = int(os.environ.get("RELAY_LISTEN_BACKLOG", "128"))
STREAM_HEARTBEAT = float(os.environ.get("RELAY_STREAM_HEARTBEAT", "20"))
_queue_versions = {q: 0 for q in ALLOWED_QUEUES}


def _db():
    c = sqlite3.connect(DB, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute(
        "CREATE TABLE IF NOT EXISTS q ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, qname TEXT, body TEXT, ts REAL)"
    )
    return c


def enqueue(qname, item):
    with _cv:
        c = _db()
        cur = c.execute(
            "INSERT INTO q(qname, body, ts) VALUES(?,?,?)",
            (qname, json.dumps(item), time.time()),
        )
        c.commit()
        rid = cur.lastrowid
        c.close()
        _queue_versions[qname] = _queue_versions.get(qname, 0) + 1
        _cv.notify_all()
    return rid


def _dequeue_unlocked(qname):
    c = _db()
    row = c.execute(
        "SELECT id, body FROM q WHERE qname=? ORDER BY id LIMIT 1", (qname,)
    ).fetchone()
    if row:
        c.execute("DELETE FROM q WHERE id=?", (row[0],))
        c.commit()
    c.close()
    return json.loads(row[1]) if row else None


def dequeue(qname):
    with _lock:
        return _dequeue_unlocked(qname)


def dequeue_wait(qname, wait):
    wait = max(0.0, min(float(wait or 0.0), MAX_DEQUEUE_WAIT))
    deadline = time.time() + wait
    with _cv:
        item = _dequeue_unlocked(qname)
        while item is None:
            remaining = deadline - time.time()
            if remaining <= 0:
                return None
            _cv.wait(timeout=remaining)
            item = _dequeue_unlocked(qname)
        return item


def qlen(qname):
    c = _db()
    n = c.execute("SELECT COUNT(*) FROM q WHERE qname=?", (qname,)).fetchone()[0]
    c.close()
    return n


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.close_connection = True
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b)

    def _send_stream_headers(self):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

    def _write_stream_event(self, obj):
        payload = (json.dumps(obj) + "\n").encode()
        chunk = ("%x\r\n" % len(payload)).encode() + payload + b"\r\n"
        try:
            self.wfile.write(chunk)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError):
            return False

    def _stream_dequeue(self, qname):
        self._send_stream_headers()
        ack_qname = "result_queue" if qname == "code_queue" else None
        pending_ack_version = None
        while True:
            with _cv:
                if ack_qname and pending_ack_version is not None:
                    _cv.wait(timeout=STREAM_HEARTBEAT)
                    if _queue_versions.get(ack_qname, 0) == pending_ack_version:
                        event = {"type": "heartbeat", "ts": time.time()}
                    else:
                        pending_ack_version = None
                        item = _dequeue_unlocked(qname)
                        if item is None:
                            event = {"type": "heartbeat", "ts": time.time()}
                        else:
                            event = {"type": "item", "item": item}
                            pending_ack_version = _queue_versions.get(ack_qname, 0)
                else:
                    item = _dequeue_unlocked(qname)
                    if item is None:
                        _cv.wait(timeout=STREAM_HEARTBEAT)
                        item = _dequeue_unlocked(qname)
                    if item is None:
                        event = {"type": "heartbeat", "ts": time.time()}
                    else:
                        event = {"type": "item", "item": item}
                        if ack_qname:
                            pending_ack_version = _queue_versions.get(ack_qname, 0)
            if not self._write_stream_event(event):
                return

    def _auth(self):
        return hmac.compare_digest(
            self.headers.get("Authorization", ""), "Bearer " + TOKEN
        )

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n > 0 else {}

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True})
        if not self._auth():
            return self._send(401, {"error": "unauthorized"})
        if self.path == "/stats":
            return self._send(200, live_queue_stats())
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._auth():
            return self._send(401, {"error": "unauthorized"})
        try:
            body = self._read_json()
        except Exception as e:
            return self._send(400, {"error": "bad json: %s" % e})
        q = body.get("queue")
        if not is_allowed_queue(q):
            return self._send(400, {"error": "unknown queue"})
        if self.path == "/enqueue":
            item = body.get("item")
            if item is None:
                return self._send(400, {"error": "missing item"})
            return self._send(200, {"ok": True, "id": enqueue(q, item)})
        if self.path == "/dequeue":
            return self._send(200, {"item": dequeue_wait(q, body.get("wait", 0))})
        if self.path == "/stream_dequeue":
            return self._stream_dequeue(q)
        return self._send(404, {"error": "not found"})

    def log_message(self, *a):
        pass


class TS(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = LISTEN_BACKLOG

    def __init__(self, server_address, handler_cls, tls_context):
        self.tls_context = tls_context
        super().__init__(server_address, handler_cls)

    def process_request_thread(self, request, client_address):
        wrapped = request
        try:
            request.settimeout(TLS_HANDSHAKE_TIMEOUT)
            wrapped = self.tls_context.wrap_socket(request, server_side=True)
            wrapped.settimeout(HTTP_REQUEST_TIMEOUT)
            self.finish_request(wrapped, client_address)
        except (ssl.SSLError, TimeoutError, OSError):
            pass
        except Exception:
            self.handle_error(wrapped, client_address)
        finally:
            self.shutdown_request(wrapped)


def build_server(address=("0.0.0.0", PORT), tls_context=None):
    if tls_context is None:
        tls_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls_context.load_cert_chain(
            os.path.join(BASE, "cert.pem"), os.path.join(BASE, "key.pem")
        )
    return TS(address, H, tls_context)


def main():
    _db().close()
    srv = build_server(("0.0.0.0", PORT))
    srv.serve_forever()


if __name__ == "__main__":
    main()
