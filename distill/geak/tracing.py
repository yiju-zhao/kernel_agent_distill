"""Trace artifact writer for GEAK runs."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path

from geak.claude_tap import archive_claude_tap_trace


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value or "")
    cleaned = cleaned.strip("._-")
    return cleaned or "unnamed"


class TraceRecorder:
    _IMMUTABLE_MANIFEST_FIELDS = (
        "teacher_backend",
        "skill_version",
        "baseline_skill_version",
        "problem_set",
        "goal",
        "max_rounds",
        "sandbox",
    )

    def __init__(
        self,
        root,
        run_id,
        teacher_backend,
        skill_version,
        problem_set,
        goal,
        max_rounds,
        sandbox=None,
        baseline_skill_version=None,
    ):
        self.root = Path(root) / safe_component(run_id)
        self.run_id = run_id
        self.teacher_backend = teacher_backend
        self.skill_version = skill_version
        self.baseline_skill_version = baseline_skill_version
        self.problem_set = problem_set
        self.goal = goal
        self.max_rounds = max_rounds
        self.sandbox = sandbox or {}
        self.artifacts = self.root / "artifacts"
        self._artifact_subdirs = (
            "references",
            "prompts",
            "responses",
            "kernels",
            "diffs",
            "verdicts",
            "tool_logs",
            "raw_events_restricted",
        )

    def _immutable_manifest_values(self):
        return {
            "teacher_backend": self.teacher_backend,
            "skill_version": self.skill_version,
            "baseline_skill_version": self.baseline_skill_version,
            "problem_set": self.problem_set,
            "goal": self.goal,
            "max_rounds": self.max_rounds,
            "sandbox": self.sandbox,
        }

    def _validate_run_identity(self):
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            if self.root.exists() and (not self.root.is_dir() or any(self.root.iterdir())):
                raise ValueError(f"trace missing manifest: {self.root} has existing content")
            return None

        existing_manifest = json.loads(manifest_path.read_text())
        existing_run_id = existing_manifest.get("run_id")
        if existing_run_id != self.run_id:
            raise ValueError(
                f"trace run id collision: {self.run_id!r} maps to existing run "
                f"directory for {existing_run_id!r}"
            )
        current_values = self._immutable_manifest_values()
        mismatched_fields = [
            field
            for field in self._IMMUTABLE_MANIFEST_FIELDS
            if existing_manifest.get(field) != current_values[field]
        ]
        if mismatched_fields:
            raise ValueError(
                "trace manifest mismatch for immutable fields: "
                + ", ".join(mismatched_fields)
            )
        return existing_manifest

    def _ensure_artifact_dirs(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for name in self._artifact_subdirs:
            (self.artifacts / name).mkdir(parents=True, exist_ok=True)

    def write_manifest(self):
        existing_manifest = self._validate_run_identity()
        self._ensure_artifact_dirs()
        if existing_manifest is not None:
            return existing_manifest
        manifest_path = self.root / "manifest.json"
        manifest = {
            "run_id": self.run_id,
            "created_at_unix": time.time(),
            **self._immutable_manifest_values(),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return manifest

    def _write_text(self, subdir, name, text):
        path = self.artifacts / subdir / name
        path.write_text(text or "")
        return str(path.relative_to(self.root))

    def _write_json(self, subdir, name, payload):
        path = self.artifacts / subdir / name
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return str(path.relative_to(self.root))

    def record_round(
        self,
        problem,
        round_info,
        context,
        candidate,
        verdict,
        prompt_text=None,
        response_text=None,
        raw_events=None,
        decision_summary=None,
        preflight=None,
        feedback_text=None,
        tap_trace_path=None,
        tap_trace_ref=None,
    ):
        self.write_manifest()
        trace_id = safe_component(
            f"{problem.get('name', 'problem')}_{round_info.get('phase', 'round')}_"
            f"{round_info.get('idx', 0)}_{uuid.uuid4().hex[:8]}"
        )
        reference_code = problem.get("reference_code") or ""
        kernel_code = candidate.get("kernel_code") or ""
        reference_sha = sha256_text(reference_code)
        kernel_sha = sha256_text(kernel_code)

        reference_ref = self._write_text("references", f"{reference_sha}.py", reference_code)
        kernel_ref = self._write_text("kernels", f"{kernel_sha}.py", kernel_code)
        prompt_ref = self._write_text("prompts", f"{trace_id}.txt", prompt_text or "")
        response_ref = self._write_text("responses", f"{trace_id}.txt", response_text or "")
        verdict_ref = self._write_json("verdicts", f"{trace_id}.json", verdict)

        raw_event_ref = {
            "stored": False,
            "path": None,
            "contains_cot": False,
            "training_export_allowed": False,
        }
        if raw_events is not None:
            raw_path = self._write_text("raw_events_restricted", f"{trace_id}.jsonl", raw_events)
            raw_event_ref.update({"stored": True, "path": raw_path, "contains_cot": True})

        artifact_refs = {
            "prompt": prompt_ref,
            "response": response_ref,
            "verdict": verdict_ref,
        }
        if tap_trace_ref is not None:
            artifact_refs["tap_trace"] = tap_trace_ref
        if tap_trace_path is not None:
            artifact_refs["tap_trace"] = archive_claude_tap_trace(
                tap_trace_path,
                self.root,
                trace_id,
            )

        record = {
            "trace_id": trace_id,
            "problem": {
                "name": problem.get("name"),
                "op_signature": problem.get("op_signature", []),
                "reference_sha256": reference_sha,
                "reference_code_ref": reference_ref,
            },
            "round": round_info,
            "context": context or {},
            "candidate": {
                "kernel_sha256": kernel_sha,
                "kernel_ref": kernel_ref,
                "diff_from_prev_ref": None,
                "edit_summary": candidate.get("edit_summary"),
            },
            "verdict": verdict,
            "preflight": preflight,
            "feedback_text": feedback_text,
            "decision_summary": decision_summary or {},
            "artifact_refs": artifact_refs,
            "raw_event_ref": raw_event_ref,
        }
        with (self.root / "rounds.jsonl").open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        return trace_id
