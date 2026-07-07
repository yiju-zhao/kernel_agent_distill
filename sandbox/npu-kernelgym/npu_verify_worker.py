#!/usr/bin/env python3
"""China-side NPU verification worker.

Pull kernel tasks from the relay's code_queue, evaluate on the LOCAL NPU KernelGYM
sandbox (:10907), map the verdict into the GEAK shape, push to result_queue.

Run on the China server, after the sandbox is up on :10907:
    source cluster/queue-relay/.relay.env            # https_proxy + RELAY_URL (nip.io) + RELAY_TOKEN
    PYTHONPATH="$HOME/eason" /home/anaconda3/bin/python3 npu_verify_worker.py
"""
import json
import os
import shlex
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from npu_verify.mapper import map_evaluation_result

NUM_CORRECT = int(os.environ.get("NPU_NUM_CORRECT", "5"))
NUM_PERF = int(os.environ.get("NPU_NUM_PERF", "100"))
RELAY_DEQUEUE_WAIT = float(os.environ.get("RELAY_DEQUEUE_WAIT", "25"))
RELAY_IDLE_SLEEP = float(os.environ.get("RELAY_IDLE_SLEEP", "0"))
RELAY_ERROR_SLEEP = float(os.environ.get("RELAY_ERROR_SLEEP", "5"))
RELAY_STREAM_RETRY = float(os.environ.get("RELAY_STREAM_RETRY", "5"))
PENDING_DIR = os.environ.get(
    "NPU_WORKER_PENDING_DIR",
    os.path.join(HERE, ".npu_worker_pending_results"),
)
MAX_RELAY_TEXT = int(os.environ.get("NPU_WORKER_MAX_RELAY_TEXT", "6000"))
MAX_RELAY_LIST_ITEMS = int(os.environ.get("NPU_WORKER_MAX_RELAY_LIST_ITEMS", "64"))


def _env_int(name, default):
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name, default):
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def default_pending_dir():
    return os.environ.get("NPU_WORKER_PENDING_DIR", PENDING_DIR)


def _read_env_api_port(env_path):
    """Read API_PORT from a KernelGYM .env file; return int or None."""
    try:
        with open(env_path) as fh:
            for line in fh:
                s = line.strip()
                if s.startswith("API_PORT="):
                    return int(s.split("=", 1)[1].strip())
    except (OSError, ValueError):
        pass
    return None


def resolve_sandbox_url(env_path=None):
    """Resolve the sandbox base URL. Priority: NPU_SANDBOX_URL (explicit override) ->
    API_PORT from the sandbox .env beside this file -> http://localhost:10907. Lets a
    change to .env API_PORT flow through to the worker automatically."""
    explicit = os.environ.get("NPU_SANDBOX_URL")
    if explicit:
        return explicit
    if env_path is None:
        env_path = os.path.join(HERE, ".env")
    port = _read_env_api_port(env_path)
    return f"http://localhost:{port}" if port else "http://localhost:10907"


SANDBOX_URL = resolve_sandbox_url()


def relay_proxy_from_env():
    return os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")


def _redact_proxy(proxy):
    return "<set>" if proxy else "<none>"


def load_env_file(path):
    """Load simple KEY=VALUE or export KEY=VALUE lines into os.environ.

    This intentionally supports the small shell subset used by .relay.env so a
    long-running worker can pick up refreshed proxy values without restarting.
    """
    if not path:
        return
    try:
        with open(path) as fh:
            lines = fh.readlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        try:
            parts = shlex.split(value, comments=False, posix=True)
            value = parts[0] if parts else ""
        except ValueError:
            value = value.strip().strip("'\"")
        os.environ[key] = value


def _safe_task_id(task_id):
    raw = str(task_id or "unknown")
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in raw)


def _pending_path(pending_dir, task_id):
    return os.path.join(pending_dir, _safe_task_id(task_id) + ".json")


def _compact_value(value, text_limit=MAX_RELAY_TEXT, list_limit=MAX_RELAY_LIST_ITEMS, depth=4):
    if isinstance(value, str):
        if len(value) <= text_limit:
            return value
        return value[:text_limit] + f"...<truncated {len(value) - text_limit} chars>"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if depth <= 0:
        return _compact_value(str(value), text_limit=text_limit, list_limit=list_limit, depth=1)
    if isinstance(value, dict):
        return {
            str(k): _compact_value(v, text_limit=text_limit, list_limit=list_limit, depth=depth - 1)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        items = [
            _compact_value(v, text_limit=text_limit, list_limit=list_limit, depth=depth - 1)
            for v in value[:list_limit]
        ]
        if len(value) > list_limit:
            items.append(f"...<truncated {len(value) - list_limit} items>")
        return items
    return _compact_value(str(value), text_limit=text_limit, list_limit=list_limit, depth=1)


def compact_result_item(item):
    """Keep relay result payloads small enough for proxy/WAF paths.

    The full sandbox result can contain large profiling blocks and traceback text.
    GEAK only needs the mapped verdict fields plus a compact raw summary for
    analysis, so avoid letting one oversized pending result block all new work.
    """
    keep_top = (
        "task_id", "correct", "ast_compliant", "speedup", "compiled",
        "decoy_kernel", "error_message", "diff", "ast_violations",
        "infra_failure",
    )
    out = {k: _compact_value(item[k]) for k in keep_top if k in item}
    raw = item.get("raw")
    if isinstance(raw, dict):
        keep_raw_top = (
            "task_id", "compiled", "correctness", "decoy_kernel", "speedup",
            "reference_runtime", "kernel_runtime", "status", "error_message",
            "error_code",
        )
        raw_out = {k: _compact_value(raw[k]) for k in keep_raw_top if k in raw}
        md = raw.get("metadata")
        if isinstance(md, dict):
            keep_md = (
                "device", "hardware", "backend", "num_perf_trials",
                "correctness_trials", "num_correct_trials", "num_custom_kernels",
                "num_total_kernels", "triton_kernel_coverage",
                "custom_kernel_cuda_time_coverage", "reference_task_id",
                "kernel_task_id", "compilation_error_name", "runtime_error_name",
                "correctness_issue_name", "correctness_issue", "max_difference",
                "avg_difference", "compilation_error", "runtime_error",
                "correctness_detail", "error", "msprof_summary",
                "reference_backend",
            )
            raw_out["metadata"] = {
                k: _compact_value(md[k]) for k in keep_md if k in md
            }
        out["raw"] = raw_out
        out["raw_truncated"] = True
    elif "raw" in item:
        out["raw"] = None if raw is None else _compact_value(raw)
    return out


def save_pending_result(pending_dir, item):
    os.makedirs(pending_dir, exist_ok=True)
    task_id = item.get("task_id", "unknown")
    path = _pending_path(pending_dir, task_id)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(item, fh)
    os.replace(tmp, path)
    return path


def _iter_pending_paths(pending_dir):
    try:
        names = sorted(n for n in os.listdir(pending_dir) if n.endswith(".json"))
    except OSError:
        return []
    return [os.path.join(pending_dir, n) for n in names]


def flush_pending_results(relay, pending_dir=PENDING_DIR):
    if pending_dir is None:
        pending_dir = default_pending_dir()
    sent = 0
    for path in _iter_pending_paths(pending_dir):
        with open(path) as fh:
            item = json.load(fh)
        item = compact_result_item(item)
        relay.enqueue("result_queue", item)
        os.unlink(path)
        sent += 1
        print(f"[npu-worker] flushed pending result {item.get('task_id')}", flush=True)
    return sent


def make_relay_from_env():
    from relay_client import Relay
    load_env_file(os.environ.get("RELAY_ENV_FILE"))
    return Relay(os.environ["RELAY_URL"], os.environ["RELAY_TOKEN"],
                 proxy=relay_proxy_from_env())


def eval_on_sandbox(task, timeout=1800):
    # Per-task overrides ride the GB10 payload and win over the drainer's env defaults,
    # so a run can dial down perf trials (the dominant eval cost) and/or raise the sandbox
    # per-task wall-clock cap for the correct-but-slow conv set. Without this, a slow fp32
    # conv finishes correctness but its 100 perf trials blow past the /evaluate default
    # 300s cap, and the worker kills the whole task -> reported as a timeout failure.
    body_dict = {
        "task_id": task["task_id"],
        "reference_code": task["reference_code"],
        "kernel_code": task["kernel_code"],
        "entry_point": task.get("entry_point", "Model"),
        "backend": task.get("backend", "triton"),
        "num_correct_trials": int(task.get("num_correct_trials") or _env_int("NPU_NUM_CORRECT", NUM_CORRECT)),
        "num_perf_trials": int(task.get("num_perf_trials") or _env_int("NPU_NUM_PERF", NUM_PERF)),
    }
    # Only override the /evaluate default cap (300s) when a run asks for it (payload
    # timeout, else NPU_TASK_TIMEOUT). Clamp to the request model's [10, 3600] bound.
    task_timeout = task.get("timeout") or os.environ.get("NPU_TASK_TIMEOUT")
    if task_timeout:
        body_dict["timeout"] = max(10, min(3600, int(task_timeout)))
    body = json.dumps(body_dict).encode()
    req = urllib.request.Request(f"{SANDBOX_URL}/evaluate", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    # /evaluate returns the EvaluationResult synchronously (see README example2). If a
    # deployment returns a {task_id,status:"pending"} handle instead, poll /results here.
    return resp


def process_one(relay, task, eval_on_sandbox=eval_on_sandbox, pending_dir=PENDING_DIR):
    if pending_dir is None:
        pending_dir = default_pending_dir()
    tid = task.get("task_id", "?")
    try:
        ev = eval_on_sandbox(task)
        verdict = map_evaluation_result(ev)
    except Exception as e:
        verdict = {"correct": False, "ast_compliant": None, "speedup": None,
                   "compiled": False, "decoy_kernel": None,
                   "error_message": f"sandbox error: {e}", "diff": None,
                   "ast_violations": None, "raw": None}
    item = compact_result_item({**verdict, "task_id": tid})
    pending_path = save_pending_result(pending_dir, item)
    relay.enqueue("result_queue", item)
    try:
        os.unlink(pending_path)
    except FileNotFoundError:
        pass
    print(f"[npu-worker] {tid} compiled={verdict.get('compiled')} "
          f"correct={verdict.get('correct')} speedup={verdict.get('speedup')}", flush=True)
    return verdict


def _env_flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def handle_stream_event(relay, event, process_one_fn=process_one):
    if event.get("type") == "heartbeat":
        return False
    if event.get("type") != "item":
        raise ValueError(f"unknown stream event type: {event.get('type')!r}")
    task = event.get("item")
    if not isinstance(task, dict):
        raise ValueError("stream item event missing object item")
    process_one_fn(relay, task)
    return True


def run_stream(relay, process_one_fn=process_one):
    for event in relay.stream_dequeue("code_queue"):
        handle_stream_event(relay, event, process_one_fn=process_one_fn)


def run_poll_once(relay, pending_dir=PENDING_DIR, wait=None,
                  process_one_fn=process_one):
    flush_pending_results(relay, pending_dir)
    if wait is None:
        wait = _env_float("RELAY_DEQUEUE_WAIT", RELAY_DEQUEUE_WAIT)
    task = relay.dequeue("code_queue", wait=wait)
    if task is None:
        return False
    if process_one_fn is process_one:
        process_one_fn(relay, task, pending_dir=pending_dir)
    else:
        process_one_fn(relay, task)
    return True


def run_poll_loop(relay, relay_factory=make_relay_from_env, pending_dir=PENDING_DIR):
    while True:
        try:
            processed = run_poll_once(relay, pending_dir=pending_dir)
            if not processed:
                idle_sleep = _env_float("RELAY_IDLE_SLEEP", RELAY_IDLE_SLEEP)
                if idle_sleep > 0:
                    time.sleep(idle_sleep)
        except Exception as e:
            # relay/proxy blip (407, 504, timeout, reset) — reload env and rebuild
            # the client before retrying. Pending results are flushed before new work.
            error_sleep = _env_float("RELAY_ERROR_SLEEP", RELAY_ERROR_SLEEP)
            print(f"[npu-worker] relay error, reload env and retry in "
                  f"{error_sleep:g}s: {e}", flush=True)
            if error_sleep > 0:
                time.sleep(error_sleep)
            try:
                relay = relay_factory()
            except Exception as refresh_error:
                print(f"[npu-worker] relay rebuild failed: {refresh_error}", flush=True)
            continue


def main():
    relay = make_relay_from_env()
    proxy = relay_proxy_from_env()

    if _env_flag("RELAY_STREAM", default=False):
        print(f"[npu-worker] up; sandbox={SANDBOX_URL}; relay={os.environ['RELAY_URL']} "
              f"proxy={_redact_proxy(proxy)}; streaming code_queue "
              f"retry={_env_float('RELAY_STREAM_RETRY', RELAY_STREAM_RETRY):g}s", flush=True)
        while True:
            try:
                flush_pending_results(relay)
                run_stream(relay)
            except Exception as e:
                retry = _env_float("RELAY_STREAM_RETRY", RELAY_STREAM_RETRY)
                print(f"[npu-worker] relay stream error, retry in "
                      f"{retry:g}s: {e}", flush=True)
                time.sleep(retry)
                try:
                    relay = make_relay_from_env()
                except Exception as refresh_error:
                    print(f"[npu-worker] relay rebuild failed: {refresh_error}", flush=True)
        return

    print(f"[npu-worker] up; sandbox={SANDBOX_URL}; relay={os.environ['RELAY_URL']} "
          f"proxy={_redact_proxy(proxy)}; long-polling code_queue "
          f"wait={_env_float('RELAY_DEQUEUE_WAIT', RELAY_DEQUEUE_WAIT):g}s "
          f"idle_sleep={_env_float('RELAY_IDLE_SLEEP', RELAY_IDLE_SLEEP):g}s "
          f"error_sleep={_env_float('RELAY_ERROR_SLEEP', RELAY_ERROR_SLEEP):g}s", flush=True)
    run_poll_loop(relay)


if __name__ == "__main__":
    main()
