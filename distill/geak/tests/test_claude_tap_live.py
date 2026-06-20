import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.claude_tap_live import ClaudeTapLiveAsk, messages_to_prompt
from geak.native_skill_runner import make_claude_tap_live_ask


def _write_fake_tap(path, returncode=0):
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "db = os.environ.get('CLOUDTAP_DB')\n"
        "if db:\n"
        "    pathlib.Path(db).write_text('sqlite placeholder')\n"
        "print('teacher says')\n"
        "print('```python')\n"
        "print('class ModelNew: pass')\n"
        "print('```')\n"
        "print('args=' + repr(sys.argv[1:]))\n"
        f"raise SystemExit({returncode})\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def test_messages_to_prompt_renders_roles():
    prompt = messages_to_prompt([
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ])

    assert "SYSTEM:\nsys" in prompt
    assert "USER:\nhello" in prompt


def test_claude_tap_live_ask_runs_tap_and_records_trace_dir(tmp_path):
    fake_tap = tmp_path / "claude-tap"
    _write_fake_tap(fake_tap)
    ask = ClaudeTapLiveAsk(
        tap_bin=fake_tap,
        client="claude",
        client_args=["-p", "{prompt}"],
        trace_root=tmp_path / "tap_runs",
    )

    response, raw_events = ask([{"role": "user", "content": "write kernel"}])

    trace_path = ask.tap_trace_path()
    assert raw_events is None
    assert "class ModelNew" in response
    assert (trace_path / "traces.sqlite3").read_text() == "sqlite placeholder"
    assert "write kernel" in (trace_path / "prompt.md").read_text()
    command = json.loads((trace_path / "command.json").read_text())["command"]
    assert str(fake_tap) == command[0]
    assert "--tap-no-live" in command


def test_claude_tap_live_ask_resolves_relative_tap_path_before_chdir(tmp_path, monkeypatch):
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    fake_tap = tools_dir / "claude-tap"
    _write_fake_tap(fake_tap)
    monkeypatch.chdir(tmp_path)
    ask = ClaudeTapLiveAsk(
        tap_bin="tools/claude-tap",
        client_args=["-p", "{prompt}"],
        trace_root=tmp_path / "tap_runs",
    )

    response, _ = ask([{"role": "user", "content": "write kernel"}])

    command = json.loads((ask.tap_trace_path() / "command.json").read_text())["command"]
    assert "class ModelNew" in response
    assert str(fake_tap.resolve()) == command[0]


def test_claude_tap_live_ask_raises_on_failed_teacher(tmp_path):
    fake_tap = tmp_path / "claude-tap"
    _write_fake_tap(fake_tap, returncode=7)
    ask = make_claude_tap_live_ask(
        tap_bin=fake_tap,
        client_args=["-p", "{prompt}"],
        trace_root=tmp_path / "tap_runs",
    )

    with pytest.raises(RuntimeError, match="code 7"):
        ask([{"role": "user", "content": "write kernel"}])

    assert ask.tap_trace_path().is_dir()
