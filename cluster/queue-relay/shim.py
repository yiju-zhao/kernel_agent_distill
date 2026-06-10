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
import http.server, ssl, json, sqlite3, threading, time, os, hmac

BASE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(BASE, "queue.db")
TOKEN = open(os.path.join(BASE, "token.txt")).read().strip()
ALLOWED_QUEUES = {"code_queue", "result_queue"}
PORT = 443

_lock = threading.Lock()
_cv = threading.Condition(_lock)
MAX_DEQUEUE_WAIT = 55.0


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
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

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
            return self._send(200, {q: qlen(q) for q in sorted(ALLOWED_QUEUES)})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._auth():
            return self._send(401, {"error": "unauthorized"})
        try:
            body = self._read_json()
        except Exception as e:
            return self._send(400, {"error": "bad json: %s" % e})
        q = body.get("queue")
        if q not in ALLOWED_QUEUES:
            return self._send(400, {"error": "unknown queue"})
        if self.path == "/enqueue":
            item = body.get("item")
            if item is None:
                return self._send(400, {"error": "missing item"})
            return self._send(200, {"ok": True, "id": enqueue(q, item)})
        if self.path == "/dequeue":
            return self._send(200, {"item": dequeue_wait(q, body.get("wait", 0))})
        return self._send(404, {"error": "not found"})

    def log_message(self, *a):
        pass


class TS(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    _db().close()
    srv = TS(("0.0.0.0", PORT), H)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(os.path.join(BASE, "cert.pem"), os.path.join(BASE, "key.pem"))
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
