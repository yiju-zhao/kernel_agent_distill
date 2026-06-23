"""SQLite tracking DB for the round-based batch relay pipeline.

Source of truth for task_id<->problem<->batch alignment, idempotent verdict
application, and lost-task detection. Small + queryable; the bulky GEAK
conversation lives in a per-problem state file referenced by problems.state_path.
"""
import json
import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS problems(
  problem_id TEXT PRIMARY KEY, name TEXT, status TEXT DEFAULT 'open',
  round INTEGER DEFAULT 0, best_speedup REAL, best_kernel TEXT,
  state_path TEXT, solved_at REAL);
CREATE TABLE IF NOT EXISTS batches(
  batch_id TEXT PRIMARY KEY, round INTEGER, status TEXT DEFAULT 'building',
  n_tasks INTEGER, committed_at REAL, results_done_at REAL);
CREATE TABLE IF NOT EXISTS tasks(
  task_id TEXT PRIMARY KEY, batch_id TEXT, problem_id TEXT, round INTEGER,
  status TEXT DEFAULT 'submitted', verdict_json TEXT, enqueued INTEGER DEFAULT 0,
  submitted_at REAL, verified_at REAL);
"""


def connect(path):
    c = sqlite3.connect(path, timeout=30)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def _now(now):
    return time.time() if now is None else now


def upsert_problem(c, problem_id, name, state_path=None):
    c.execute("INSERT OR IGNORE INTO problems(problem_id, name, state_path) VALUES(?,?,?)",
              (problem_id, name, state_path))
    c.commit()


def open_problems(c):
    return [dict(r) for r in c.execute(
        "SELECT * FROM problems WHERE status='open' ORDER BY problem_id")]


def create_batch(c, batch_id, round_k, task_specs, now=None):
    now = _now(now)
    c.execute("INSERT OR REPLACE INTO batches(batch_id, round, status, n_tasks, committed_at) "
              "VALUES(?,?,?,?,?)", (batch_id, round_k, "building", len(task_specs), None))
    for t in task_specs:
        c.execute("INSERT OR REPLACE INTO tasks(task_id, batch_id, problem_id, round, status, "
                  "enqueued, submitted_at) VALUES(?,?,?,?, 'submitted', 0, ?)",
                  (t["task_id"], batch_id, t["problem_id"], round_k, now))
    c.commit()


def mark_enqueued(c, task_id):
    c.execute("UPDATE tasks SET enqueued=1 WHERE task_id=?", (task_id,))
    c.commit()


def mark_committed(c, batch_id, now=None):
    c.execute("UPDATE batches SET status='committed', committed_at=? WHERE batch_id=?",
              (_now(now), batch_id))
    c.commit()


def apply_verdict(c, task_id, verdict, now=None):
    cur = c.execute("UPDATE tasks SET status='verified', verdict_json=?, verified_at=? "
                    "WHERE task_id=? AND status!='verified'",
                    (json.dumps(verdict), _now(now), task_id))
    c.commit()
    return cur.rowcount


def unverified_tasks(c, batch_id):
    return [dict(r) for r in c.execute(
        "SELECT * FROM tasks WHERE batch_id=? AND status!='verified' ORDER BY task_id",
        (batch_id,))]


def mark_lost(c, task_id):
    c.execute("UPDATE tasks SET status='lost' WHERE task_id=? AND status!='verified'", (task_id,))
    c.commit()


def mark_solved(c, problem_id, speedup, kernel, now=None):
    c.execute("UPDATE problems SET status='solved', best_speedup=?, best_kernel=?, solved_at=? "
              "WHERE problem_id=?", (speedup, kernel, _now(now), problem_id))
    c.commit()
