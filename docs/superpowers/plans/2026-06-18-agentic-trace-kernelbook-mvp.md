# Agentic Trace KernelBook MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first working vertical slice of the agentic trace and KernelBook pipeline: trace recording, file-backed KernelBook CLI retrieval, GEAK integration, lesson extraction, and static student export.

**Architecture:** Keep the existing GEAK loop as the orchestration core and add optional instrumentation around it. Store traces as JSONL plus artifact files, expose KernelBook through a small standard-library CLI, and derive lessons/student samples from trace files without changing evaluator behavior.

**Tech Stack:** Python standard library, existing `distill/geak` modules, pytest, filesystem JSON/JSONL artifacts, `rg` for manual search.

---

## Scope Boundary

The approved design covers TraceRecorder, KernelBook, LessonMiner, SkillMutator, ExperimentGate, and StudentExporter. This MVP plan intentionally implements the first testable slice:

- Trace schema and artifact writer.
- Optional GEAK round tracing with default behavior unchanged.
- KernelBook package and CLI over file-backed metadata.
- Initial lesson miner for strict-pass examples and adjacent failed-to-fixed repairs.
- Static SFT exporter that excludes raw chain-of-thought by default.

Skill mutation and A/B promotion gates should be planned after this MVP exists, because they need real trace and KernelBook artifacts to operate on.

## File Structure

- Create: `distill/geak/tracing.py`
  - Owns trace artifact paths, SHA helpers, manifest writing, round JSONL appends, and raw-event restricted storage.
- Modify: `distill/geak/geak_loop.py`
  - Adds optional `trace_recorder` and records each generated/evaluated round without changing existing return shape.
- Modify: `distill/geak/run_set.py`
  - Adds CLI flags for trace output and initializes `TraceRecorder` when requested.
- Create: `distill/geak/kernelbook/__init__.py`
  - Exposes KernelBook search/retrieve helpers.
- Create: `distill/geak/kernelbook/index.py`
  - Loads `.json` metadata and `.md`/`.py` content from a KernelBook root.
- Create: `distill/geak/kernelbook/cli.py`
  - Implements `search`, `retrieve`, `examples`, `trace`, and `skill` subcommands.
- Create: `distill/geak/kernelbook/seed.py`
  - Copies the existing `skills/triton_ascend` files into a versioned KernelBook root.
- Create: `distill/geak/lesson_miner.py`
  - Reads trace rounds and writes scoped lesson JSON files.
- Create: `distill/geak/student_export.py`
  - Reads trace rounds and writes static SFT JSONL samples.
- Create tests:
  - `distill/geak/tests/test_tracing.py`
  - `distill/geak/tests/test_geak_loop_tracing.py`
  - `distill/geak/tests/test_run_set_tracing.py`
  - `distill/geak/tests/test_kernelbook.py`
  - `distill/geak/tests/test_lesson_miner.py`
  - `distill/geak/tests/test_student_export.py`

---

### Task 1: TraceRecorder Core

**Files:**
- Create: `distill/geak/tracing.py`
- Test: `distill/geak/tests/test_tracing.py`

- [ ] **Step 1: Write failing TraceRecorder tests**

Create `distill/geak/tests/test_tracing.py`:

```python
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.tracing import TraceRecorder, safe_component, sha256_text


def test_sha256_text_is_stable():
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_safe_component_removes_path_separators():
    assert safe_component("../1093 Conv2d!") == "1093_Conv2d"


def test_trace_recorder_writes_manifest_round_and_artifacts(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_a",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=2,
        sandbox={"backend": "mock", "verifier_version": None},
    )
    recorder.write_manifest()
    trace_id = recorder.record_round(
        problem={
            "name": "1093",
            "reference_code": "class Model: pass",
            "op_signature": ["conv2d"],
        },
        round_info={"idx": 0, "phase": "correct", "goal": "initial"},
        context={"static_snippets": ["template:conv2d"], "tool_queries": [], "files_read": []},
        candidate={"kernel_code": "class ModelNew: pass", "edit_summary": "initial candidate"},
        verdict={"correct": False, "failure_category": "output_mismatch"},
        prompt_text="prompt",
        response_text="response",
        raw_events='{"type":"reasoning"}\n',
        decision_summary={"hypothesis": "shape bug", "actual_fix": "", "outcome": "failed"},
    )

    run_root = tmp_path / "run_a"
    manifest = json.loads((run_root / "manifest.json").read_text())
    assert manifest["run_id"] == "run_a"
    rounds = [json.loads(line) for line in (run_root / "rounds.jsonl").read_text().splitlines()]
    assert len(rounds) == 1
    assert rounds[0]["trace_id"] == trace_id
    assert rounds[0]["problem"]["reference_sha256"] == sha256_text("class Model: pass")
    assert rounds[0]["candidate"]["kernel_sha256"] == sha256_text("class ModelNew: pass")
    assert rounds[0]["raw_event_ref"]["stored"] is True
    assert rounds[0]["raw_event_ref"]["training_export_allowed"] is False
    assert (run_root / "artifacts" / "prompts" / f"{trace_id}.txt").read_text() == "prompt"
    assert (run_root / "artifacts" / "responses" / f"{trace_id}.txt").read_text() == "response"
    assert (run_root / "artifacts" / "raw_events_restricted" / f"{trace_id}.jsonl").exists()
```

- [ ] **Step 2: Run TraceRecorder tests and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_tracing.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.tracing'`.

- [ ] **Step 3: Implement TraceRecorder**

Create `distill/geak/tracing.py`:

```python
"""Trace artifact writer for GEAK runs."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value or "")
    cleaned = cleaned.strip("._-")
    return cleaned or "unnamed"


class TraceRecorder:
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
        for name in ("references", "prompts", "responses", "kernels", "diffs", "verdicts", "tool_logs", "raw_events_restricted"):
            (self.artifacts / name).mkdir(parents=True, exist_ok=True)

    def write_manifest(self):
        self.root.mkdir(parents=True, exist_ok=True)
        manifest = {
            "run_id": self.run_id,
            "created_at_unix": time.time(),
            "teacher_backend": self.teacher_backend,
            "skill_version": self.skill_version,
            "baseline_skill_version": self.baseline_skill_version,
            "problem_set": self.problem_set,
            "goal": self.goal,
            "max_rounds": self.max_rounds,
            "sandbox": self.sandbox,
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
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
    ):
        trace_id = safe_component(f"{problem.get('name', 'problem')}_{round_info.get('phase', 'round')}_{round_info.get('idx', 0)}_{uuid.uuid4().hex[:8]}")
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
        if raw_events:
            raw_path = self._write_text("raw_events_restricted", f"{trace_id}.jsonl", raw_events)
            raw_event_ref.update({"stored": True, "path": raw_path, "contains_cot": True})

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
            "artifact_refs": {
                "prompt": prompt_ref,
                "response": response_ref,
                "verdict": verdict_ref,
            },
            "raw_event_ref": raw_event_ref,
        }
        with (self.root / "rounds.jsonl").open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        return trace_id
```

- [ ] **Step 4: Run TraceRecorder tests and verify pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_tracing.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit TraceRecorder**

Run:

```bash
git add distill/geak/tracing.py distill/geak/tests/test_tracing.py
git commit -m "Add GEAK trace recorder"
```

---

### Task 2: GEAK Loop Trace Hook

**Files:**
- Modify: `distill/geak/geak_loop.py`
- Test: `distill/geak/tests/test_geak_loop_tracing.py`

- [ ] **Step 1: Write failing geak_loop tracing tests**

Create `distill/geak/tests/test_geak_loop_tracing.py`:

```python
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.geak_loop import run_problem
from geak.tracing import TraceRecorder


PROB = {
    "name": "x_Conv2d",
    "reference_code": "class Model: pass",
    "prompt_text": "write kernel",
    "entry_point": "Model",
    "idx": 0,
}


def test_goal_mode_records_trace_round(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="trace_run",
        teacher_backend="mock",
        skill_version="triton_ascend@test",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.write_manifest()

    def ask(messages):
        return "```python\nclass ModelNew:\n    pass\n```", "raw-events"

    def eval_fn(ref, code, task_id, entry_point, reference_backend="pytorch"):
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0}

    res = run_problem(
        PROB,
        ask,
        eval_fn,
        retrieve_fn=lambda name, ref=None: ["template text"],
        goal="correct",
        max_rounds=1,
        trace_recorder=recorder,
        trace_context={"core_skill_version": "triton_ascend@test", "static_snippets": ["template:conv2d"]},
    )

    assert res["best"]["correct"] is True
    rounds_path = tmp_path / "trace_run" / "rounds.jsonl"
    rows = [json.loads(line) for line in rounds_path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["problem"]["name"] == "x_Conv2d"
    assert rows[0]["context"]["core_skill_version"] == "triton_ascend@test"
    assert rows[0]["verdict"]["correct"] is True
    assert rows[0]["raw_event_ref"]["stored"] is True
```

- [ ] **Step 2: Run geak_loop tracing test and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_geak_loop_tracing.py -q
```

Expected: FAIL with `TypeError: run_problem() got an unexpected keyword argument 'trace_recorder'`.

- [ ] **Step 3: Add optional trace parameters**

Modify `distill/geak/geak_loop.py`:

```python
def _trace_round(trace_recorder, prob, phase, r, code, ev, preflight, feedback_text, text, thinking, trace_context):
    if trace_recorder is None:
        return
    trace_recorder.record_round(
        problem={
            "name": prob["name"],
            "reference_code": prob["reference_code"],
            "op_signature": (trace_context or {}).get("op_signature", []),
        },
        round_info={"idx": r, "phase": phase, "goal": phase},
        context=trace_context or {},
        candidate={"kernel_code": code or "", "edit_summary": None},
        verdict=ev or {"correct": False, "failure_category": "ask_error"},
        prompt_text=None,
        response_text=text or "",
        raw_events=thinking or None,
        decision_summary={},
        preflight=preflight,
        feedback_text=feedback_text,
    )
```

Update `_run_problem_goal` signature:

```python
def _run_problem_goal(prob, ask_fn, eval_fn, retrieve_fn, goal, max_rounds,
                      system="You are an expert Triton kernel engineer.",
                      preflight_fn=check_kernel_code,
                      trace_recorder=None,
                      trace_context=None):
```

Inside the ask failure branch, after `_record(...)`, call:

```python
_trace_round(trace_recorder, prob, goal, r, None, None, None, None, None, None, trace_context)
```

Inside the normal round path, after `_record(...)`, call:

```python
_trace_round(trace_recorder, prob, goal, r, code, ev, preflight, feedback_text, text, _, trace_context)
```

Update `run_problem` signature:

```python
def run_problem(prob, ask_fn, eval_fn, retrieve_fn, n_correct=5, m_optimize=3,
                system="You are an expert Triton kernel engineer.", goal=None,
                max_rounds=None, preflight_fn=check_kernel_code,
                trace_recorder=None, trace_context=None):
```

Pass the new parameters only into `_run_problem_goal`:

```python
return _run_problem_goal(prob, ask_fn, eval_fn, retrieve_fn, goal=goal,
                         max_rounds=max_rounds, system=system,
                         preflight_fn=preflight_fn,
                         trace_recorder=trace_recorder,
                         trace_context=trace_context)
```

Keep legacy mode unchanged for this MVP.

- [ ] **Step 4: Run existing and new geak_loop tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_geak_loop.py distill/geak/tests/test_geak_loop_tracing.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit GEAK trace hook**

Run:

```bash
git add distill/geak/geak_loop.py distill/geak/tests/test_geak_loop_tracing.py
git commit -m "Trace GEAK goal-mode rounds"
```

---

### Task 3: run_set Trace CLI

**Files:**
- Modify: `distill/geak/run_set.py`
- Test: `distill/geak/tests/test_run_set_tracing.py`

- [ ] **Step 1: Write failing parser test**

Create `distill/geak/tests/test_run_set_tracing.py`:

```python
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak import run_set


def test_add_args_includes_trace_flags():
    parser = argparse.ArgumentParser()
    run_set.add_args(parser)
    args = parser.parse_args([
        "--trace-root", "/tmp/traces",
        "--run-id", "abc",
        "--skill-version", "triton_ascend@v4",
        "--teacher-backend", "codex",
    ])
    assert args.trace_root == "/tmp/traces"
    assert args.run_id == "abc"
    assert args.skill_version == "triton_ascend@v4"
    assert args.teacher_backend == "codex"
```

- [ ] **Step 2: Run parser test and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_run_set_tracing.py -q
```

Expected: FAIL with `AttributeError: module 'geak.run_set' has no attribute 'add_args'`.

- [ ] **Step 3: Extract argument registration and add trace flags**

Modify `distill/geak/run_set.py` by adding:

```python
def add_args(parser):
    parser.add_argument("--problems", default=os.path.join(EXP, "problems", "problems_L2_100.jsonl"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--out-dir", default="results/geak_20")
    parser.add_argument("--goal", choices=["correct", "fast"], default="correct",
                        help="correct = stop at first strict pass; fast = keep improving the fastest strict pass")
    parser.add_argument("--max-rounds", type=int, default=None,
                        help="total feedback-loop rounds per problem; defaults to n_correct for goal=correct, n_correct+m_optimize for goal=fast")
    parser.add_argument("--n-correct", type=int, default=5,
                        help="legacy/default round count used when --max-rounds is omitted")
    parser.add_argument("--m-optimize", type=int, default=0,
                        help="legacy extra round count used for goal=fast when --max-rounds is omitted")
    parser.add_argument("--trace-root", default=None,
                        help="optional root directory for agentic trace artifacts")
    parser.add_argument("--run-id", default=None,
                        help="trace run id; defaults to output directory name when trace-root is set")
    parser.add_argument("--skill-version", default="triton_ascend@current",
                        help="skill/codebook version label recorded in trace manifest")
    parser.add_argument("--teacher-backend", default=os.environ.get("GEN_BACKEND", "opus"),
                        help="generation backend label recorded in trace manifest")
    return parser
```

Replace the argument registration block in `main()` with:

```python
ap = add_args(argparse.ArgumentParser())
a = ap.parse_args()
```

Initialize tracing after `max_rounds` is computed:

```python
trace_recorder = None
if a.trace_root:
    from geak.tracing import TraceRecorder
    run_id = a.run_id or os.path.basename(os.path.abspath(out))
    trace_recorder = TraceRecorder(
        root=a.trace_root,
        run_id=run_id,
        teacher_backend=a.teacher_backend,
        skill_version=a.skill_version,
        problem_set=os.path.basename(a.problems),
        goal=a.goal,
        max_rounds=max_rounds,
        sandbox={"backend": os.environ.get("EVAL_BACKEND", "local_gpu")},
    )
    trace_recorder.write_manifest()
```

Pass tracing into `run_problem`:

```python
res = run_problem(p, ask_fn, eval_fn, retrieve,
                  n_correct=a.n_correct, m_optimize=a.m_optimize,
                  goal=a.goal, max_rounds=max_rounds, system=SYSTEM,
                  trace_recorder=trace_recorder,
                  trace_context={
                      "core_skill_version": a.skill_version,
                      "static_snippets": [],
                      "tool_queries": [],
                      "files_read": [],
                  })
```

- [ ] **Step 4: Run run_set tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_run_set_prompt.py distill/geak/tests/test_run_set_tracing.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit run_set trace CLI**

Run:

```bash
git add distill/geak/run_set.py distill/geak/tests/test_run_set_tracing.py
git commit -m "Add trace flags to GEAK runner"
```

---

### Task 4: KernelBook Package And CLI

**Files:**
- Create: `distill/geak/kernelbook/__init__.py`
- Create: `distill/geak/kernelbook/index.py`
- Create: `distill/geak/kernelbook/cli.py`
- Test: `distill/geak/tests/test_kernelbook.py`

- [ ] **Step 1: Write failing KernelBook tests**

Create `distill/geak/tests/test_kernelbook.py`:

```python
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.kernelbook.index import retrieve


def _write_doc(root, rel, meta, body):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    meta_path = path.with_suffix(path.suffix + ".json")
    meta_path.write_text(json.dumps(meta))


def test_retrieve_filters_by_op_failure_and_backend(tmp_path):
    _write_doc(
        tmp_path,
        "gotchas/conv2d_output.md",
        {"ops": ["conv2d"], "failures": ["output_mismatch"], "backend": ["ascend"], "status": "canonical"},
        "Check padding and masks for Conv2d.",
    )
    _write_doc(
        tmp_path,
        "gotchas/grid.md",
        {"ops": ["conv2d"], "failures": ["grid_limit"], "backend": ["ascend"], "status": "canonical"},
        "Grid dimension must stay below 65536.",
    )
    hits = retrieve(tmp_path, op="conv2d", failure="output_mismatch", backend="ascend", limit=3)
    assert len(hits) == 1
    assert hits[0]["path"].endswith("gotchas/conv2d_output.md")
    assert "padding" in hits[0]["text"]


def test_cli_search_prints_matching_document(tmp_path):
    _write_doc(
        tmp_path,
        "gotchas/ub.md",
        {"ops": ["conv3d"], "failures": ["ub_overflow"], "backend": ["ascend"], "status": "canonical"},
        "Reduce BLOCK sizes when UB overflow appears.",
    )
    cmd = [
        sys.executable,
        "-m",
        "geak.kernelbook.cli",
        "--root",
        str(tmp_path),
        "search",
        "--query",
        "UB overflow",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = subprocess.check_output(cmd, text=True, env=env)
    assert "gotchas/ub.md" in out
    assert "Reduce BLOCK sizes" in out
```

- [ ] **Step 2: Run KernelBook tests and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_kernelbook.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.kernelbook'`.

- [ ] **Step 3: Implement package exports**

Create `distill/geak/kernelbook/__init__.py`:

```python
"""File-backed KernelBook search helpers."""

from geak.kernelbook.index import iter_documents, retrieve, search

__all__ = ["iter_documents", "retrieve", "search"]
```

- [ ] **Step 4: Implement index helpers**

Create `distill/geak/kernelbook/index.py`:

```python
"""Metadata-filtered KernelBook retrieval."""

from __future__ import annotations

import json
from pathlib import Path


TEXT_SUFFIXES = {".md", ".py", ".txt"}


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _matches(meta, key, wanted):
    if wanted is None:
        return True
    return wanted in _as_list(meta.get(key))


def iter_documents(root):
    root = Path(root)
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        meta_path = path.with_suffix(path.suffix + ".json")
        meta = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
        yield {
            "path": str(path.relative_to(root)),
            "text": path.read_text(errors="replace"),
            "metadata": meta,
        }


def retrieve(root, op=None, failure=None, backend=None, status=None, limit=3):
    hits = []
    for doc in iter_documents(root):
        meta = doc["metadata"]
        if not _matches(meta, "ops", op):
            continue
        if not _matches(meta, "failures", failure):
            continue
        if not _matches(meta, "backend", backend):
            continue
        if not _matches(meta, "status", status):
            continue
        hits.append(doc)
        if len(hits) >= limit:
            break
    return hits


def search(root, query, limit=10):
    terms = [part.lower() for part in (query or "").split() if part.strip()]
    hits = []
    for doc in iter_documents(root):
        haystack = (doc["path"] + "\n" + doc["text"]).lower()
        if all(term in haystack for term in terms):
            hits.append(doc)
            if len(hits) >= limit:
                break
    return hits
```

- [ ] **Step 5: Implement CLI**

Create `distill/geak/kernelbook/cli.py`:

```python
"""Command-line interface for KernelBook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geak.kernelbook.index import retrieve, search


DEFAULT_ROOT = Path(__file__).resolve().parent


def _print_docs(docs):
    for doc in docs:
        first = doc["text"].strip().splitlines()
        summary = first[0] if first else ""
        print(f"{doc['path']}: {summary}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kernelbook")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search")
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--limit", type=int, default=10)

    p_retrieve = sub.add_parser("retrieve")
    p_retrieve.add_argument("--op", default=None)
    p_retrieve.add_argument("--failure", default=None)
    p_retrieve.add_argument("--backend", default=None)
    p_retrieve.add_argument("--status", default=None)
    p_retrieve.add_argument("--limit", type=int, default=3)

    p_examples = sub.add_parser("examples")
    p_examples.add_argument("--op", default=None)
    p_examples.add_argument("--strict-pass", action="store_true")
    p_examples.add_argument("--limit", type=int, default=3)

    p_trace = sub.add_parser("trace")
    p_trace.add_argument("--problem", required=True)
    p_trace.add_argument("--show-fixes", action="store_true")

    p_skill = sub.add_parser("skill")
    p_skill.add_argument("action", choices=["show", "diff"])
    p_skill.add_argument("versions", nargs="*")

    args = parser.parse_args(argv)
    root = Path(args.root)

    if args.cmd == "search":
        _print_docs(search(root, args.query, args.limit))
    elif args.cmd == "retrieve":
        _print_docs(retrieve(root, op=args.op, failure=args.failure, backend=args.backend, status=args.status, limit=args.limit))
    elif args.cmd == "examples":
        status = "strict_pass" if args.strict_pass else None
        _print_docs(retrieve(root / "examples", op=args.op, status=status, limit=args.limit))
    elif args.cmd == "trace":
        docs = search(root / "traces", args.problem, limit=20)
        _print_docs(docs)
    elif args.cmd == "skill":
        print(json.dumps({"action": args.action, "versions": args.versions, "root": str(root)}, sort_keys=True))


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run KernelBook tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_kernelbook.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit KernelBook package**

Run:

```bash
git add distill/geak/kernelbook distill/geak/tests/test_kernelbook.py
git commit -m "Add file-backed KernelBook CLI"
```

---

### Task 5: KernelBook Seeder

**Files:**
- Create: `distill/geak/kernelbook/seed.py`
- Test: extend `distill/geak/tests/test_kernelbook.py`

- [ ] **Step 1: Add failing seed test**

Append to `distill/geak/tests/test_kernelbook.py`:

```python
from geak.kernelbook.seed import seed_triton_ascend


def test_seed_triton_ascend_copies_skill_files(tmp_path):
    source = tmp_path / "source"
    (source / "templates").mkdir(parents=True)
    (source / "SKILL.md").write_text("# Skill\n")
    (source / "gotchas.md").write_text("# Gotchas\n")
    (source / "templates" / "conv2d.py").write_text("# conv2d\n")
    dest = tmp_path / "book"
    seed_triton_ascend(source, dest, version="v1")
    assert (dest / "skills" / "triton_ascend" / "versions" / "v1" / "SKILL.md").read_text() == "# Skill\n"
    assert (dest / "skills" / "triton_ascend" / "versions" / "v1" / "gotchas.md").read_text() == "# Gotchas\n"
    assert (dest / "templates" / "conv2d.py").read_text() == "# conv2d\n"
```

- [ ] **Step 2: Run seed test and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_kernelbook.py::test_seed_triton_ascend_copies_skill_files -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.kernelbook.seed'`.

- [ ] **Step 3: Implement seed helper**

Create `distill/geak/kernelbook/seed.py`:

```python
"""Seed KernelBook from the current Triton-Ascend skill bundle."""

from __future__ import annotations

import shutil
from pathlib import Path


def _copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def seed_triton_ascend(source, dest, version="v1"):
    source = Path(source)
    dest = Path(dest)
    version_root = dest / "skills" / "triton_ascend" / "versions" / version
    for name in ("SKILL.md", "gotchas.md"):
        src = source / name
        if src.exists():
            _copy_file(src, version_root / name)
    template_src = source / "templates"
    if template_src.exists():
        for path in sorted(template_src.glob("*.py")):
            _copy_file(path, dest / "templates" / path.name)
    current = dest / "skills" / "triton_ascend" / "current.txt"
    current.parent.mkdir(parents=True, exist_ok=True)
    current.write_text(version + "\n")
    return version_root
```

- [ ] **Step 4: Run KernelBook tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_kernelbook.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit KernelBook seeder**

Run:

```bash
git add distill/geak/kernelbook/seed.py distill/geak/tests/test_kernelbook.py
git commit -m "Seed KernelBook from Triton Ascend skill"
```

---

### Task 6: LessonMiner MVP

**Files:**
- Create: `distill/geak/lesson_miner.py`
- Test: `distill/geak/tests/test_lesson_miner.py`

- [ ] **Step 1: Write failing LessonMiner tests**

Create `distill/geak/tests/test_lesson_miner.py`:

```python
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.lesson_miner import mine_lessons


def _write_rounds(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_mine_lessons_finds_failed_to_fixed_transition(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [
        {
            "trace_id": "a",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "round": {"idx": 0},
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
            "candidate": {"kernel_sha256": "old"},
        },
        {
            "trace_id": "b",
            "problem": {"name": "p1", "op_signature": ["convtranspose2d"]},
            "round": {"idx": 1},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.2},
            "candidate": {"kernel_sha256": "new"},
            "decision_summary": {"actual_fix": "Fixed stride divisibility check."},
        },
    ])
    lessons = mine_lessons(rounds)
    assert len(lessons) == 1
    assert lessons[0]["scope"]["ops"] == ["convtranspose2d"]
    assert lessons[0]["scope"]["failures"] == ["output_mismatch"]
    assert lessons[0]["evidence"]["positive_traces"][0]["before"] == "a"
    assert lessons[0]["evidence"]["positive_traces"][0]["after"] == "b"
```

- [ ] **Step 2: Run LessonMiner test and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_lesson_miner.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.lesson_miner'`.

- [ ] **Step 3: Implement LessonMiner**

Create `distill/geak/lesson_miner.py`:

```python
"""Mine scoped lessons from GEAK trace rounds."""

from __future__ import annotations

import json
from pathlib import Path


def _load_rounds(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _strict_pass(row):
    verdict = row.get("verdict") or {}
    return bool(verdict.get("correct")) and bool(verdict.get("ast_compliant")) and verdict.get("decoy_kernel") is False


def mine_lessons(rounds_jsonl):
    rows = _load_rounds(rounds_jsonl)
    lessons = []
    for before, after in zip(rows, rows[1:]):
        if before.get("problem", {}).get("name") != after.get("problem", {}).get("name"):
            continue
        before_verdict = before.get("verdict") or {}
        failure = before_verdict.get("failure_category")
        if before_verdict.get("correct") is not False or not _strict_pass(after):
            continue
        ops = after.get("problem", {}).get("op_signature") or before.get("problem", {}).get("op_signature") or []
        fix = (after.get("decision_summary") or {}).get("actual_fix") or "The next candidate became strict-pass."
        lesson_id = "_".join([*(ops or ["generic"]), failure or "failure", "repair"])
        lessons.append({
            "id": lesson_id,
            "claim": fix,
            "scope": {
                "ops": ops,
                "backend": [],
                "failures": [failure] if failure else [],
            },
            "evidence": {
                "positive_traces": [{
                    "problem": after.get("problem", {}).get("name"),
                    "before": before.get("trace_id"),
                    "after": after.get("trace_id"),
                    "before_failure": failure,
                    "after_outcome": "strict_pass",
                    "before_kernel_sha256": (before.get("candidate") or {}).get("kernel_sha256"),
                    "after_kernel_sha256": (after.get("candidate") or {}).get("kernel_sha256"),
                }],
                "negative_traces": [],
            },
            "confidence": "candidate",
        })
    return lessons


def write_lessons(lessons, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for lesson in lessons:
        path = out_dir / (lesson["id"] + ".json")
        path.write_text(json.dumps(lesson, indent=2, sort_keys=True) + "\n")
        paths.append(path)
    return paths
```

- [ ] **Step 4: Run LessonMiner tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_lesson_miner.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit LessonMiner**

Run:

```bash
git add distill/geak/lesson_miner.py distill/geak/tests/test_lesson_miner.py
git commit -m "Mine lessons from GEAK traces"
```

---

### Task 7: Static Student Exporter

**Files:**
- Create: `distill/geak/student_export.py`
- Test: `distill/geak/tests/test_student_export.py`

- [ ] **Step 1: Write failing StudentExporter tests**

Create `distill/geak/tests/test_student_export.py`:

```python
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.student_export import export_static_sft


def _write_rounds(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_export_static_sft_excludes_raw_cot(tmp_path):
    rounds = tmp_path / "rounds.jsonl"
    _write_rounds(rounds, [{
        "trace_id": "t1",
        "problem": {"name": "p1", "reference_code_ref": "artifacts/references/ref.py"},
        "round": {"idx": 0, "phase": "correct"},
        "context": {"static_snippets": ["template:conv2d"]},
        "candidate": {"kernel_ref": "artifacts/kernels/k.py", "kernel_sha256": "abc"},
        "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.1},
        "raw_event_ref": {"stored": True, "path": "artifacts/raw_events_restricted/t1.jsonl", "contains_cot": True},
    }])
    (tmp_path / "artifacts" / "references").mkdir(parents=True)
    (tmp_path / "artifacts" / "kernels").mkdir(parents=True)
    (tmp_path / "artifacts" / "references" / "ref.py").write_text("class Model: pass")
    (tmp_path / "artifacts" / "kernels" / "k.py").write_text("class ModelNew: pass")
    out = tmp_path / "sft.jsonl"
    count = export_static_sft(rounds, out)
    assert count == 1
    sample = json.loads(out.read_text())
    assert sample["source_trace_id"] == "t1"
    assert "class Model: pass" in sample["messages"][1]["content"]
    assert sample["messages"][2]["content"] == "class ModelNew: pass"
    assert "raw_events_restricted" not in json.dumps(sample)
    assert sample["label_quality"]["raw_cot_excluded"] is True
```

- [ ] **Step 2: Run StudentExporter test and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_student_export.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.student_export'`.

- [ ] **Step 3: Implement static SFT exporter**

Create `distill/geak/student_export.py`:

```python
"""Export static SFT samples from trace rounds."""

from __future__ import annotations

import json
from pathlib import Path


def _read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_artifact(run_root, rel):
    if not rel:
        return ""
    return (Path(run_root) / rel).read_text(errors="replace")


def _strict_pass(row):
    verdict = row.get("verdict") or {}
    return bool(verdict.get("correct")) and bool(verdict.get("ast_compliant")) and verdict.get("decoy_kernel") is False


def export_static_sft(rounds_jsonl, out_jsonl, include_failed=False):
    rounds_jsonl = Path(rounds_jsonl)
    run_root = rounds_jsonl.parent
    rows = _read_jsonl(rounds_jsonl)
    count = 0
    with Path(out_jsonl).open("w") as out:
        for row in rows:
            if not include_failed and not _strict_pass(row):
                continue
            reference = _read_artifact(run_root, row.get("problem", {}).get("reference_code_ref"))
            kernel = _read_artifact(run_root, row.get("candidate", {}).get("kernel_ref"))
            verdict = row.get("verdict") or {}
            user = (
                "Write a pure-Triton ModelNew for this reference.\n\n"
                f"Reference code:\n```python\n{reference}\n```\n\n"
                f"Selected context: {json.dumps(row.get('context') or {}, sort_keys=True)}\n"
                f"Verifier feedback: {json.dumps(verdict, sort_keys=True)}"
            )
            sample = {
                "sample_id": f"{row.get('trace_id')}:static_sft",
                "source_trace_id": row.get("trace_id"),
                "skill_version": (row.get("context") or {}).get("core_skill_version"),
                "view": "repair_sft" if (row.get("round") or {}).get("idx", 0) else "initial_sft",
                "messages": [
                    {"role": "system", "content": "Generate one complete Python file containing class ModelNew."},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": kernel},
                ],
                "output_kernel_sha256": (row.get("candidate") or {}).get("kernel_sha256"),
                "label_quality": {
                    "strict_pass_after_output": _strict_pass(row),
                    "speedup": verdict.get("speedup"),
                    "raw_cot_excluded": True,
                },
            }
            out.write(json.dumps(sample, sort_keys=True) + "\n")
            count += 1
    return count
```

- [ ] **Step 4: Run StudentExporter tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_student_export.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit StudentExporter**

Run:

```bash
git add distill/geak/student_export.py distill/geak/tests/test_student_export.py
git commit -m "Export static SFT samples from traces"
```

---

### Task 8: MVP Verification

**Files:**
- Review all files created or modified in Tasks 1-7.

- [ ] **Step 1: Run focused test suite**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest \
  distill/geak/tests/test_tracing.py \
  distill/geak/tests/test_geak_loop.py \
  distill/geak/tests/test_geak_loop_tracing.py \
  distill/geak/tests/test_run_set_prompt.py \
  distill/geak/tests/test_run_set_tracing.py \
  distill/geak/tests/test_kernelbook.py \
  distill/geak/tests/test_lesson_miner.py \
  distill/geak/tests/test_student_export.py \
  -q
```

Expected: PASS.

- [ ] **Step 2: Run a no-network smoke for trace writing**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 - <<'PY'
from pathlib import Path
from geak.tracing import TraceRecorder

root = Path("/tmp/drkernel-trace-smoke")
rec = TraceRecorder(root, "smoke", "mock", "triton_ascend@test", "manual", "correct", 1, {"backend": "mock"})
rec.write_manifest()
rec.record_round(
    problem={"name": "p", "reference_code": "class Model: pass", "op_signature": ["elementwise"]},
    round_info={"idx": 0, "phase": "correct", "goal": "initial"},
    context={"core_skill_version": "triton_ascend@test"},
    candidate={"kernel_code": "class ModelNew: pass", "edit_summary": "smoke"},
    verdict={"correct": True, "ast_compliant": True, "decoy_kernel": False},
)
print((root / "smoke" / "rounds.jsonl").exists())
PY
```

Expected output:

```text
True
```

- [ ] **Step 3: Confirm git only contains intended MVP changes**

Run:

```bash
git status --short
git diff --stat
```

Expected: only files from this plan plus any pre-existing unrelated experiment-result changes. Do not stage pre-existing `distill/results/...` changes.

- [ ] **Step 4: Commit verification cleanup if any files changed**

If Step 3 shows only plan-related unstaged implementation files, run:

```bash
git add distill/geak/tracing.py distill/geak/geak_loop.py distill/geak/run_set.py distill/geak/kernelbook distill/geak/lesson_miner.py distill/geak/student_export.py distill/geak/tests
git commit -m "Verify agentic trace KernelBook MVP"
```

Expected: commit succeeds or there is nothing to commit because prior tasks already committed each slice.

## Self-Review Checklist

- Spec coverage:
  - TraceRecorder is covered by Tasks 1-3.
  - KernelBook and CLI are covered by Tasks 4-5.
  - LessonMiner is covered by Task 6.
  - Student static export is covered by Task 7.
  - SkillMutator and ExperimentGate are intentionally outside this MVP and have enough artifacts after this plan to receive their own plan.
- Raw chain-of-thought policy:
  - Raw events are stored under `raw_events_restricted`.
  - Default export excludes raw event content.
- Backward compatibility:
  - `run_problem` tracing is optional.
  - Existing GEAK tests are run in Task 8.
- Git hygiene:
  - Each task commits only its files.
  - Existing `distill/results/...` changes are not staged by this plan.

