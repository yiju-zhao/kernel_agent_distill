import os

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(os.path.dirname(HERE), "npu_drainer.sh")


def _t():
    with open(SCRIPT) as fh:
        return fh.read()


def test_script_exists_and_safe():
    assert os.path.exists(SCRIPT), "npu_drainer.sh must exist"
    t = _t()
    assert "set -euo pipefail" in t
    assert "flock" in t, "the `once` drain must use flock to prevent overlapping cron runs"
    assert "npu_batch_drainer.py" in t


def test_has_all_subcommands():
    t = _t()
    for cmd in ("once)", "start)", "stop)", "status)", "monitor|logs)"):
        assert cmd in t, f"missing subcommand dispatch: {cmd}"


def test_start_is_background_loop_no_crontab():
    t = _t()
    assert "crontab -" not in t, "start must NOT invoke crontab (blocked on the CN account)"
    assert "setsid" in t, "start must launch a detached, logout-proof background loop"
    assert "while true" in t and "sleep" in t, "start must poll `once` in a loop"
    assert "PIDFILE" in t, "start/stop/status track the loop via a pidfile"


def test_sources_relay_env_only():
    t = _t()
    assert ".relay.env" in t          # single source: RELAY_URL + RELAY_TOKEN + proxy
    assert "npu_login_env" not in t   # proxy now lives in .relay.env, not a separate sourced file
    assert "https_proxy" in t         # proxy is exported for the drainer's HTTPS client
