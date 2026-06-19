import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.claude_tap import archive_claude_tap_trace


def test_archive_claude_tap_trace_copies_raw_file_to_restricted_artifacts(tmp_path):
    tap = tmp_path / "tap.jsonl"
    tap.write_text('{"request":"full teacher trace"}\n')
    run_root = tmp_path / "trace_run"

    ref = archive_claude_tap_trace(tap, run_root, "round_0")

    assert ref["stored"] is True
    assert ref["contains_cot"] is True
    assert ref["training_export_allowed"] is False
    assert ref["file_count"] == 1
    archived = run_root / ref["path"] / "tap.jsonl"
    assert archived.read_text() == '{"request":"full teacher trace"}\n'
    assert len(ref["files"]["tap.jsonl"]["sha256"]) == 64


def test_archive_claude_tap_trace_rejects_symlinks(tmp_path):
    target = tmp_path / "target.jsonl"
    target.write_text("{}\n")
    link = tmp_path / "tap-link.jsonl"
    link.symlink_to(target)

    with pytest.raises(ValueError, match="symlink"):
        archive_claude_tap_trace(link, tmp_path / "trace_run", "round_0")
