import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RELAY_DIR = ROOT / "queue-relay"


def make_relay_dir(tmp_path):
    relay_dir = tmp_path / "cluster" / "queue-relay"
    relay_dir.mkdir(parents=True)
    shutil.copy(RELAY_DIR / "run_npu_worker.sh", relay_dir / "run_npu_worker.sh")
    shutil.copy(RELAY_DIR / "relay_client.py", relay_dir / "relay_client.py")
    (relay_dir / ".relay.env").write_text(
        "export RELAY_URL='https://relay.example'\n"
        "export RELAY_TOKEN='test-token'\n"
    )
    return relay_dir


def make_sandbox_dir(tmp_path):
    sandbox_dir = tmp_path / "sandbox" / "npu-kernelgym"
    sandbox_dir.mkdir(parents=True)
    (sandbox_dir / "npu_verify_worker.py").write_text(
        "import json, os\n"
        "print(json.dumps({\n"
        "    'RELAY_STREAM': os.environ.get('RELAY_STREAM'),\n"
        "    'NPU_SANDBOX_URL': os.environ.get('NPU_SANDBOX_URL'),\n"
        "    'PYTHONPATH': os.environ.get('PYTHONPATH'),\n"
        "}, sort_keys=True))\n"
    )
    return sandbox_dir


def run_script(relay_dir, sandbox_dir, extra_env=None):
    env = {
        **os.environ,
        "PY": sys.executable,
        "SANDBOX_DIR": str(sandbox_dir),
        "NPU_SANDBOX_URL": "http://localhost:6999",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", "run_npu_worker.sh"],
        cwd=relay_dir,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )


def worker_env_from_output(stdout):
    return json.loads(stdout.strip().splitlines()[-1])


def test_run_npu_worker_defaults_to_stream_mode(tmp_path):
    relay_dir = make_relay_dir(tmp_path)
    sandbox_dir = make_sandbox_dir(tmp_path)

    result = run_script(relay_dir, sandbox_dir)

    worker_env = worker_env_from_output(result.stdout)
    assert worker_env["RELAY_STREAM"] == "1"


def test_run_npu_worker_allows_disabling_stream_mode(tmp_path):
    relay_dir = make_relay_dir(tmp_path)
    sandbox_dir = make_sandbox_dir(tmp_path)

    result = run_script(relay_dir, sandbox_dir, {"RELAY_STREAM": "0"})

    worker_env = worker_env_from_output(result.stdout)
    assert worker_env["RELAY_STREAM"] == "0"
