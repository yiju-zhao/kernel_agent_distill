import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
WRAPPER = os.path.join(os.path.dirname(HERE), "run_npu_drainer.sh")

def _text():
    with open(WRAPPER) as fh:
        return fh.read()

def test_wrapper_exists_and_is_oneshot():
    assert os.path.exists(WRAPPER), "run_npu_drainer.sh must exist"
    t = _text()
    assert "flock" in t, "must use flock to prevent overlapping cron runs"
    assert "npu_batch_drainer.py" in t
    assert "set -euo pipefail" in t

def test_wrapper_sources_both_envs():
    t = _text()
    assert "npu_login_env.sh" in t   # https_proxy
    assert ".relay" in t             # RELAY_URL + RELAY_TOKEN
