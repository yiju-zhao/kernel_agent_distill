#!/usr/bin/env python3
"""China-side NPU verification worker.

Pull kernel tasks from the relay's code_queue, evaluate on the LOCAL NPU KernelGYM
sandbox (:10907), map the verdict into the GEAK shape, push to result_queue.

Run on the China server, after the sandbox is up on :10907:
    source "$HOME/w84449419/npu_login_env.sh"      # https_proxy
    source "$HOME/eason/.relay_env"                 # RELAY_URL (nip.io) + RELAY_TOKEN
    PYTHONPATH="$HOME/eason" /home/anaconda3/bin/python3 npu_verify_worker.py
"""
import json
import os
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
RELAY_STREAM_RETRY = float(os.environ.get("RELAY_STREAM_RETRY", "5"))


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


def eval_on_sandbox(task, timeout=1800):
    body = json.dumps({
        "task_id": task["task_id"],
        "reference_code": task["reference_code"],
        "kernel_code": task["kernel_code"],
        "entry_point": task.get("entry_point", "Model"),
        "backend": task.get("backend", "triton"),
        "num_correct_trials": NUM_CORRECT,
        "num_perf_trials": NUM_PERF,
    }).encode()
    req = urllib.request.Request(f"{SANDBOX_URL}/evaluate", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    # /evaluate returns the EvaluationResult synchronously (see README example2). If a
    # deployment returns a {task_id,status:"pending"} handle instead, poll /results here.
    return resp


def process_one(relay, task, eval_on_sandbox=eval_on_sandbox):
    tid = task.get("task_id", "?")
    try:
        ev = eval_on_sandbox(task)
        verdict = map_evaluation_result(ev)
    except Exception as e:
        verdict = {"correct": False, "ast_compliant": None, "speedup": None,
                   "compiled": False, "decoy_kernel": None,
                   "error_message": f"sandbox error: {e}", "diff": None,
                   "ast_violations": None, "raw": None}
    relay.enqueue("result_queue", {**verdict, "task_id": tid})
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


def run_poll_loop(relay):
    while True:
        try:
            task = relay.dequeue("code_queue", wait=RELAY_DEQUEUE_WAIT)
        except Exception as e:
            # relay/proxy blip (504, timeout, reset) — don't die, just retry
            print(f"[npu-worker] relay error, retry in 5s: {e}", flush=True)
            time.sleep(5)
            continue
        if task is None:
            continue
        try:
            process_one(relay, task)
        except Exception as e:
            # result enqueue failed (relay down mid-task); GB10 will time out and move on
            print(f"[npu-worker] could not return result for {task.get('task_id')}: {e}", flush=True)
            time.sleep(5)


def main():
    from relay_client import Relay  # PYTHONPATH=$HOME/eason
    proxy = relay_proxy_from_env()
    relay = Relay(os.environ["RELAY_URL"], os.environ["RELAY_TOKEN"],
                  proxy=proxy)

    if _env_flag("RELAY_STREAM", default=False):
        print(f"[npu-worker] up; sandbox={SANDBOX_URL}; relay={os.environ['RELAY_URL']} "
              f"proxy={_redact_proxy(proxy)}; streaming code_queue "
              f"retry={RELAY_STREAM_RETRY:g}s", flush=True)
        while True:
            try:
                run_stream(relay)
            except Exception as e:
                print(f"[npu-worker] relay stream error, retry in "
                      f"{RELAY_STREAM_RETRY:g}s: {e}", flush=True)
                time.sleep(RELAY_STREAM_RETRY)
        return

    print(f"[npu-worker] up; sandbox={SANDBOX_URL}; relay={os.environ['RELAY_URL']} "
          f"proxy={_redact_proxy(proxy)}; long-polling code_queue "
          f"wait={RELAY_DEQUEUE_WAIT:g}s", flush=True)
    run_poll_loop(relay)


if __name__ == "__main__":
    main()
