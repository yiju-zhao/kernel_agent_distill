"""Live claude-tap adapter for teacher ask functions."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path


def messages_to_prompt(messages):
    parts = []
    for message in messages or []:
        role = str((message or {}).get("role") or "user").upper()
        content = str((message or {}).get("content") or "")
        parts.append(f"{role}:\n{content}")
    return "\n\n".join(parts).strip()


def _replace_prompt_placeholders(args, prompt, prompt_file):
    replaced = []
    used_prompt = False
    for arg in args:
        value = str(arg)
        if "{prompt}" in value:
            used_prompt = True
            value = value.replace("{prompt}", prompt)
        if "{prompt_file}" in value:
            value = value.replace("{prompt_file}", str(prompt_file))
        replaced.append(value)
    return replaced, used_prompt


class ClaudeTapLiveAsk:
    """Callable ask_fn that runs Claude/Codex through claude-tap.

    The adapter deliberately stores claude-tap's raw SQLite trace plus process
    stdout/stderr in an opaque per-call directory. TraceRecorder archives that
    directory as restricted evidence.
    """

    def __init__(
        self,
        tap_bin="claude-tap",
        client="claude",
        client_args=None,
        trace_root=None,
        timeout_seconds=1800,
        extra_env=None,
        store_stream_events=False,
    ):
        tap_bin_str = str(tap_bin)
        if os.sep in tap_bin_str or (os.altsep and os.altsep in tap_bin_str):
            self.tap_bin = str(Path(tap_bin_str).expanduser().resolve())
        else:
            self.tap_bin = tap_bin_str
        self.client = str(client)
        self.client_args = list(client_args) if client_args is not None else ["-p", "{prompt}"]
        self.trace_root = Path(trace_root or ".claude_tap_runs")
        self.timeout_seconds = timeout_seconds
        self.extra_env = dict(extra_env or {})
        self.store_stream_events = store_stream_events
        self.last_tap_trace_path = None
        self.last_command = None

    def tap_trace_path(self):
        return self.last_tap_trace_path

    def build_command(self, prompt, prompt_file):
        client_args, used_prompt = _replace_prompt_placeholders(self.client_args, prompt, prompt_file)
        if "{prompt_file}" not in " ".join(str(arg) for arg in self.client_args) and not used_prompt:
            client_args.append(prompt)

        command = [
            self.tap_bin,
            "--tap-client",
            self.client,
            "--tap-no-live",
            "--tap-no-open",
            "--tap-no-update-check",
            "--tap-max-traces",
            "0",
        ]
        if self.store_stream_events:
            command.append("--tap-store-stream-events")
        command.append("--")
        command.extend(client_args)
        return command

    def __call__(self, messages):
        prompt = messages_to_prompt(messages)
        run_id = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
        run_dir = self.trace_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        prompt_file = run_dir / "prompt.md"
        prompt_file.write_text(prompt + "\n", encoding="utf-8")
        db_path = run_dir / "traces.sqlite3"
        command = self.build_command(prompt, prompt_file)
        self.last_command = command

        env = dict(os.environ)
        env.update(self.extra_env)
        env["CLOUDTAP_DB"] = str(db_path)
        env.setdefault("PYTHONUNBUFFERED", "1")

        result = subprocess.run(
            command,
            cwd=run_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=self.timeout_seconds,
        )
        (run_dir / "stdout.txt").write_text(result.stdout or "", encoding="utf-8")
        (run_dir / "stderr.txt").write_text(result.stderr or "", encoding="utf-8")
        (run_dir / "command.json").write_text(
            json.dumps(
                {
                    "command": command,
                    "returncode": result.returncode,
                    "tap_db": str(db_path),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        self.last_tap_trace_path = run_dir

        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(f"claude-tap teacher command failed with code {result.returncode}: {detail}")

        return result.stdout, None
