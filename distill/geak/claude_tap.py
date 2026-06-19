"""Helpers for preserving claude-tap traces without parsing raw reasoning."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_symlinks(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"claude-tap trace symlinks are not allowed: {path}")
    if path.is_dir():
        for child in path.rglob("*"):
            if child.is_symlink():
                raise ValueError(f"claude-tap trace symlinks are not allowed: {child}")


def archive_claude_tap_trace(tap_trace_path, run_root, trace_id):
    """Copy a tap trace file or directory into restricted trace artifacts.

    The function intentionally treats claude-tap output as opaque raw evidence.
    It does not parse or transform content because the trace may include model
    reasoning or full prompts that should stay out of default training exports.
    """
    source = Path(tap_trace_path)
    if not source.exists():
        raise ValueError(f"claude-tap trace path does not exist: {source}")
    _reject_symlinks(source)

    run_root = Path(run_root)
    dest_root = run_root / "artifacts" / "raw_events_restricted" / "claude_tap" / str(trace_id)
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)

    files = {}
    if source.is_file():
        dest = dest_root / source.name
        shutil.copy2(source, dest)
        files[source.name] = {
            "bytes": dest.stat().st_size,
            "sha256": _sha256_file(dest),
        }
    elif source.is_dir():
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(source).as_posix()
            dest = dest_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            files[rel] = {
                "bytes": dest.stat().st_size,
                "sha256": _sha256_file(dest),
            }
    else:
        raise ValueError(f"claude-tap trace path must be a file or directory: {source}")

    return {
        "stored": True,
        "path": dest_root.relative_to(run_root).as_posix(),
        "source_path": str(source),
        "file_count": len(files),
        "files": files,
        "contains_cot": True,
        "training_export_allowed": False,
    }
