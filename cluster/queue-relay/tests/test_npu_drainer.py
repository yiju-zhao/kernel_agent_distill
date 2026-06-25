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


def test_start_is_cron_based_and_idempotent():
    t = _t()
    assert "crontab -" in t, "start must install via crontab"
    assert "*/" in t, "start must write an interval cron line (*/MIN ...)"
    # a stable marker so start/stop/status find and replace our line idempotently
    assert "CRON_TAG" in t and "npu_drainer" in t


def test_sources_both_envs():
    t = _t()
    assert "npu_login_env.sh" in t   # https_proxy
    assert ".relay.env" in t         # RELAY_URL + RELAY_TOKEN
