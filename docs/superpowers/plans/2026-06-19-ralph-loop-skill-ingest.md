# Ralph Loop External Skill Ingest Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first working slice that lets teacher runs consult external Triton Ascend skills, records the consulted references in traces, and prepares those traces for evidence-backed Codebook lessons.

**Architecture:** Keep KernelBook as the source of truth for external references. Add a source importer, a deterministic context builder, a small scoreboard, and a backend-injectable Ralph-style loop that restarts teacher context using explicit static state instead of hidden memory. Existing GEAK tracing and student export stay compatible.

**Tech Stack:** Python standard library, existing `distill/geak` modules, pytest, filesystem JSON/JSONL artifacts, local KernelBook metadata.

---

## Scope Boundary

This plan implements Phase 1 and a minimal Phase 2 skeleton from the spec:

- External skill source ingest into KernelBook.
- Metadata indexing and deterministic teacher context selection.
- Trace provenance through `external_skill_refs`.
- Evidence provenance in lesson miner output.
- Scoreboard state for best/discard decisions.
- Ralph-style loop skeleton with injectable `ask_fn` and `eval_fn`.

This plan does not install runtime Claude Code skills globally, does not train a student model, and does not implement the final A/B promotion gate.

## File Structure

- Create: `distill/geak/kernelbook/external_skill_ingest.py`
  - Copies a local external skill directory into KernelBook source storage and emits searchable docs plus metadata sidecars.
- Create: `distill/geak/kernelbook/context.py`
  - Selects external reference snippets for teacher prompts and returns trace provenance records.
- Create: `distill/geak/scoreboard.py`
  - Tracks strict-pass status, best candidate, discard reasons, and anti-hack flags.
- Create: `distill/geak/ralph_loop.py`
  - Runs a clean-context iterative teacher loop with injectable model and evaluator functions.
- Modify: `distill/geak/lesson_miner.py`
  - Carries `external_skill_refs` from trace context into mined lesson evidence.
- Modify: `distill/geak/kernelbook/cli.py`
  - Adds `external ingest` and `external context` commands for local smoke tests.
- Test:
  - `distill/geak/tests/test_external_skill_ingest.py`
  - `distill/geak/tests/test_kernelbook_context.py`
  - `distill/geak/tests/test_scoreboard.py`
  - `distill/geak/tests/test_ralph_loop.py`
  - Extend `distill/geak/tests/test_lesson_miner.py`
  - Extend `distill/geak/tests/test_kernelbook.py`

---

### Task 1: External Skill Importer

**Files:**
- Create: `distill/geak/kernelbook/external_skill_ingest.py`
- Test: `distill/geak/tests/test_external_skill_ingest.py`

- [ ] **Step 1: Write failing importer tests**

Create `distill/geak/tests/test_external_skill_ingest.py`:

```python
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.kernelbook.external_skill_ingest import ingest_external_skill_source
from geak.kernelbook.index import retrieve, search


def _write_external_tree(root):
    source = root / "skills" / "triton"
    (source / "kernel-generator" / "references").mkdir(parents=True)
    (source / "latency-optimizer" / "references").mkdir(parents=True)
    (source / "kernel-verifier" / "scripts").mkdir(parents=True)
    (source / "kernel-generator" / "SKILL.md").write_text(
        "# Triton Ascend generator\n"
        "禁止 PyTorch 退化。Conv2d must preserve padding and masks.\n"
    )
    (source / "kernel-generator" / "references" / "triton-ascend-matmul.md").write_text(
        "# MatMul 算子优化\n"
        "Use fixed core count and aligned tiling for Ascend matmul.\n"
    )
    (source / "latency-optimizer" / "references" / "vector_core_partition.md").write_text(
        "# 分核优化\n"
        "Grid should match physical AI cores and avoid tiny-shape overlaunch.\n"
    )
    (source / "kernel-verifier" / "scripts" / "validate_triton_impl.py").write_text(
        "print('validate forbidden torch fallback')\n"
    )
    return source


def test_ingest_external_skill_source_preserves_raw_files_and_manifest(tmp_path):
    source = _write_external_tree(tmp_path)
    book = tmp_path / "book"

    manifest = ingest_external_skill_source(
        source,
        book,
        source_name="ascendopgenagent_triton",
        source_commit="abc123",
        source_url="https://example.invalid/repo",
        license_name="Apache-2.0",
    )

    raw_root = book / "sources" / "ascendopgenagent_triton" / "versions" / "abc123" / "raw"
    assert (raw_root / "kernel-generator" / "SKILL.md").read_text().startswith("# Triton")
    assert manifest["source_commit"] == "abc123"
    assert manifest["license"] == "Apache-2.0"
    assert manifest["file_count"] == 4
    assert "kernel-generator/SKILL.md" in manifest["files"]
    assert len(manifest["files"]["kernel-generator/SKILL.md"]["sha256"]) == 64


def test_ingest_external_skill_source_emits_searchable_metadata(tmp_path):
    source = _write_external_tree(tmp_path)
    book = tmp_path / "book"

    ingest_external_skill_source(
        source,
        book,
        source_name="ascendopgenagent_triton",
        source_commit="abc123",
    )

    hits = retrieve(
        book / "external_refs",
        op="matmul",
        failure=None,
        backend="ascend",
        status="external_reference",
        limit=10,
    )
    assert any(hit["path"].endswith("triton-ascend-matmul.md") for hit in hits)
    matmul = next(hit for hit in hits if hit["path"].endswith("triton-ascend-matmul.md"))
    assert matmul["metadata"]["role"] == "generator"
    assert matmul["metadata"]["kind"] == "reference"
    assert matmul["metadata"]["dsl"] == "triton_ascend"
    assert matmul["metadata"]["source_path"] == "kernel-generator/references/triton-ascend-matmul.md"

    verifier_hits = search(book / "external_refs", "forbidden torch fallback", limit=10)
    assert any(hit["metadata"]["role"] == "verifier" for hit in verifier_hits)
    assert any(hit["metadata"]["kind"] == "script" for hit in verifier_hits)


@pytest.mark.parametrize("bad_component", ["../bad", "/bad", "bad/name", ""])
def test_ingest_external_skill_source_rejects_unsafe_names(tmp_path, bad_component):
    source = _write_external_tree(tmp_path)

    with pytest.raises(ValueError):
        ingest_external_skill_source(
            source,
            tmp_path / "book",
            source_name=bad_component,
            source_commit="abc123",
        )

    with pytest.raises(ValueError):
        ingest_external_skill_source(
            source,
            tmp_path / "book",
            source_name="safe_source",
            source_commit=bad_component,
        )
```

- [ ] **Step 2: Run importer tests and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_external_skill_ingest.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.kernelbook.external_skill_ingest'`.

- [ ] **Step 3: Implement external skill importer**

Create `distill/geak/kernelbook/external_skill_ingest.py` with these public functions:

```python
"""Import external Triton skill bundles into KernelBook."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path


TEXT_SUFFIXES = {".md", ".py", ".txt"}
ROLE_BY_DIR = {
    "kernel-generator": "generator",
    "kernel-verifier": "verifier",
    "latency-optimizer": "optimizer",
    "kernel-splitter": "splitter",
    "kernel-designer": "designer",
    "op-task-extractor": "task_extractor",
}
OP_TAGS = {
    "attention": ("attention", "flash attention"),
    "conv": ("conv", "conv2d", "convolution"),
    "elementwise": ("elementwise", "element-wise", "relu", "gelu", "broadcast"),
    "interpolate": ("interpolate", "upsample"),
    "matmul": ("matmul", "gemm", "linear"),
    "pooling": ("pool", "maxpool", "avgpool"),
    "reduce": ("reduce", "reduction", "sum", "mean", "softmax", "layernorm"),
    "sort_select": ("sort", "select", "topk", "nms"),
}
FAILURE_TAGS = {
    "compile_error": ("compile", "compilation"),
    "grid_limit": ("grid", "65536"),
    "output_mismatch": ("output mismatch", "precision", "padding", "mask"),
    "slow_perf": ("latency", "performance", "speedup", "slow"),
    "static_decoy": ("pytorch fallback", "forbidden torch", "decoy", "退化"),
    "ub_overflow": ("ub", "overflow"),
}
OPTIMIZATION_TAGS = {
    "autotune": ("autotune",),
    "avoid_scalar_lowering": ("scalar lowering", "标量降级"),
    "constexpr": ("constexpr",),
    "dimension_merge": ("dimension merge", "维度合并"),
    "load_order": ("load order", "重排序"),
    "pass_merge": ("pass merge",),
    "scalar_to_vector": ("scalar to vector", "标量转 vector"),
    "split_case": ("split", "分裂", "multi case"),
    "tiling": ("tiling", "tile"),
    "vector_core_partition": ("vector core", "分核", "physical ai cores"),
}


def _safe_component(value, label):
    value = str(value)
    path = Path(value)
    if not value or path.is_absolute() or path.name != value or "/" in value or "\\" in value:
        raise ValueError(f"{label} must be a safe single path component")
    if value in {".", "..", "..."}:
        raise ValueError(f"{label} must be a safe single path component")
    return value


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _copy_source_tree(source_root, raw_root):
    if raw_root.exists():
        shutil.rmtree(raw_root)
    raw_root.mkdir(parents=True, exist_ok=True)
    copied = {}
    for path in sorted(Path(source_root).rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source_root)
        dest = raw_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        copied[rel.as_posix()] = {"sha256": _sha256_file(dest)}
    return copied


def _contains_any(haystack, needles):
    text = haystack.lower()
    return any(needle.lower() in text for needle in needles)


def _infer_tags(rel_path, text, tag_map):
    haystack = f"{rel_path}\n{text}"
    return sorted(tag for tag, needles in tag_map.items() if _contains_any(haystack, needles))


def infer_metadata(rel_path, text, source_name, source_commit):
    first = Path(rel_path).parts[0] if Path(rel_path).parts else ""
    role = ROLE_BY_DIR.get(first, "reference")
    name = Path(rel_path).name
    if name == "SKILL.md":
        kind = "skill"
    elif "/scripts/" in f"/{rel_path}":
        kind = "script"
    else:
        kind = "reference"
    return {
        "backend": ["ascend"],
        "dsl": "triton_ascend",
        "failures": _infer_tags(rel_path, text, FAILURE_TAGS),
        "kind": kind,
        "ops": _infer_tags(rel_path, text, OP_TAGS),
        "optimizations": _infer_tags(rel_path, text, OPTIMIZATION_TAGS),
        "role": role,
        "source_commit": source_commit,
        "source_name": source_name,
        "source_path": rel_path,
        "status": "external_reference",
    }


def _emit_searchable_docs(source_root, external_root, source_name, source_commit):
    if external_root.exists():
        shutil.rmtree(external_root)
    external_root.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(Path(source_root).rglob("*")):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        rel = path.relative_to(source_root)
        dest = external_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text()
        dest.write_text(text)
        metadata = infer_metadata(rel.as_posix(), text, source_name, source_commit)
        dest.with_suffix(dest.suffix + ".json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )
        count += 1
    return count


def ingest_external_skill_source(
    source_root,
    dest_root,
    source_name,
    source_commit,
    source_url="",
    license_name="Apache-2.0",
):
    source_root = Path(source_root)
    if not source_root.is_dir():
        raise ValueError(f"source_root must be a directory: {source_root}")
    source_name = _safe_component(source_name, "source_name")
    source_commit = _safe_component(source_commit, "source_commit")
    dest_root = Path(dest_root)

    version_root = dest_root / "sources" / source_name / "versions" / source_commit
    raw_root = version_root / "raw"
    copied = _copy_source_tree(source_root, raw_root)
    external_root = dest_root / "external_refs" / source_name / source_commit
    searchable_count = _emit_searchable_docs(source_root, external_root, source_name, source_commit)

    manifest = {
        "file_count": len(copied),
        "files": copied,
        "imported_at_unix": time.time(),
        "license": license_name,
        "root": str(raw_root.relative_to(dest_root)),
        "searchable_count": searchable_count,
        "source_commit": source_commit,
        "source_name": source_name,
        "source_url": source_url,
    }
    version_root.mkdir(parents=True, exist_ok=True)
    (version_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
```

- [ ] **Step 4: Run importer tests and verify pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_external_skill_ingest.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit importer**

Run:

```bash
git add distill/geak/kernelbook/external_skill_ingest.py distill/geak/tests/test_external_skill_ingest.py
git commit -m "Add external skill KernelBook ingest"
```

---

### Task 2: External Skill Context Builder

**Files:**
- Create: `distill/geak/kernelbook/context.py`
- Test: `distill/geak/tests/test_kernelbook_context.py`

- [ ] **Step 1: Write failing context builder tests**

Create `distill/geak/tests/test_kernelbook_context.py`:

```python
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.kernelbook.context import build_external_skill_context


def _write_doc(root, rel, metadata, text):
    path = root / "external_refs" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(metadata, sort_keys=True))


def test_context_builder_selects_repair_refs_by_failure_and_role(tmp_path):
    _write_doc(
        tmp_path,
        "ascendopgenagent_triton/abc/kernel-verifier/SKILL.md",
        {
            "backend": ["ascend"],
            "dsl": "triton_ascend",
            "failures": ["static_decoy"],
            "kind": "skill",
            "ops": ["conv"],
            "optimizations": [],
            "role": "verifier",
            "source_commit": "abc",
            "source_name": "ascendopgenagent_triton",
            "source_path": "kernel-verifier/SKILL.md",
            "status": "external_reference",
        },
        "# Verifier\nNo forbidden torch fallback in forward.\n",
    )
    _write_doc(
        tmp_path,
        "ascendopgenagent_triton/abc/latency-optimizer/references/vector_core_partition.md",
        {
            "backend": ["ascend"],
            "dsl": "triton_ascend",
            "failures": ["slow_perf"],
            "kind": "reference",
            "ops": ["reduce"],
            "optimizations": ["vector_core_partition"],
            "role": "optimizer",
            "source_commit": "abc",
            "source_name": "ascendopgenagent_triton",
            "source_path": "latency-optimizer/references/vector_core_partition.md",
            "status": "external_reference",
        },
        "# Optimizer\nGrid should match physical cores.\n",
    )

    context = build_external_skill_context(
        tmp_path,
        op_signature=["conv2d"],
        failure="static_decoy",
        phase="repair",
        limit=2,
        char_budget=500,
    )

    assert len(context["snippets"]) == 1
    assert "No forbidden torch fallback" in context["snippets"][0]["text"]
    assert context["external_skill_refs"][0]["source_path"] == "kernel-verifier/SKILL.md"
    assert context["external_skill_refs"][0]["reason"] == "phase=repair failure=static_decoy"
    assert context["tool_queries"] == ["external_refs phase=repair ops=conv2d failure=static_decoy"]


def test_context_builder_respects_limits_and_budget(tmp_path):
    for idx in range(3):
        _write_doc(
            tmp_path,
            f"ascendopgenagent_triton/abc/kernel-generator/ref{idx}.md",
            {
                "backend": ["ascend"],
                "dsl": "triton_ascend",
                "failures": [],
                "kind": "reference",
                "ops": ["matmul"],
                "optimizations": [],
                "role": "generator",
                "source_commit": "abc",
                "source_name": "ascendopgenagent_triton",
                "source_path": f"kernel-generator/ref{idx}.md",
                "status": "external_reference",
            },
            "# MatMul\n" + ("x" * 200),
        )

    context = build_external_skill_context(
        tmp_path,
        op_signature=["matmul"],
        failure=None,
        phase="generate",
        limit=2,
        char_budget=80,
    )

    assert len(context["snippets"]) == 2
    assert all(len(snippet["text"]) <= 80 for snippet in context["snippets"])
```

- [ ] **Step 2: Run context builder tests and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_kernelbook_context.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.kernelbook.context'`.

- [ ] **Step 3: Implement context builder**

Create `distill/geak/kernelbook/context.py`:

```python
"""Build static teacher context from external KernelBook references."""

from __future__ import annotations

from geak.kernelbook.index import iter_documents


ROLE_BY_PHASE = {
    "generate": {"designer", "generator"},
    "repair": {"generator", "verifier"},
    "optimize": {"optimizer", "splitter"},
    "split": {"splitter", "optimizer"},
}
OP_ALIASES = {
    "conv1d": "conv",
    "conv2d": "conv",
    "conv3d": "conv",
    "convtranspose1d": "conv",
    "convtranspose2d": "conv",
    "convtranspose3d": "conv",
    "linear": "matmul",
    "gemm": "matmul",
    "softmax": "reduce",
    "sum": "reduce",
    "mean": "reduce",
    "amax": "reduce",
    "amin": "reduce",
}


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def _normalized_ops(op_signature):
    out = set()
    for op in _as_list(op_signature):
        lowered = op.lower()
        out.add(lowered)
        out.add(OP_ALIASES.get(lowered, lowered))
    return out


def _metadata_values(metadata, key):
    value = metadata.get(key)
    if isinstance(value, list):
        return {str(item) for item in value}
    if value is None:
        return set()
    return {str(value)}


def _score_doc(doc, phase, ops, failure):
    metadata = doc.get("metadata") or {}
    if "ascend" not in _metadata_values(metadata, "backend"):
        return -1
    if metadata.get("dsl") != "triton_ascend":
        return -1
    score = 0
    if metadata.get("role") in ROLE_BY_PHASE.get(phase, set()):
        score += 5
    doc_ops = _metadata_values(metadata, "ops")
    if ops and doc_ops.intersection(ops):
        score += 3
    doc_failures = _metadata_values(metadata, "failures")
    if failure and failure in doc_failures:
        score += 4
    if metadata.get("kind") == "skill":
        score += 1
    if metadata.get("status") == "external_reference":
        score += 1
    return score


def _clip_text(text, char_budget):
    if char_budget is None or len(text) <= char_budget:
        return text
    return text[:char_budget].rstrip()


def build_external_skill_context(
    kernelbook_root,
    op_signature=None,
    failure=None,
    phase="generate",
    arch=None,
    limit=3,
    char_budget=4000,
):
    if limit <= 0 or char_budget <= 0:
        return {"snippets": [], "external_skill_refs": [], "tool_queries": []}
    ops = _normalized_ops(op_signature)
    scored = []
    for doc in iter_documents(kernelbook_root / "external_refs"):
        score = _score_doc(doc, phase, ops, failure)
        if score > 0:
            scored.append((score, doc["path"], doc))
    scored.sort(key=lambda item: (-item[0], item[1]))

    snippets = []
    refs = []
    for score, path, doc in scored[:limit]:
        metadata = doc.get("metadata") or {}
        snippets.append({
            "path": path,
            "score": score,
            "text": _clip_text(doc["text"], char_budget),
        })
        refs.append({
            "kernelbook_path": path,
            "query": f"external_refs phase={phase} ops={','.join(sorted(ops))} failure={failure or ''}",
            "reason": f"phase={phase} failure={failure or 'none'}",
            "source_commit": metadata.get("source_commit"),
            "source_name": metadata.get("source_name"),
            "source_path": metadata.get("source_path"),
        })
    query_ops = ",".join(_as_list(op_signature))
    return {
        "snippets": snippets,
        "external_skill_refs": refs,
        "tool_queries": [f"external_refs phase={phase} ops={query_ops} failure={failure or ''}"],
    }
```

- [ ] **Step 4: Run context builder tests and verify pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_kernelbook_context.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit context builder**

Run:

```bash
git add distill/geak/kernelbook/context.py distill/geak/tests/test_kernelbook_context.py
git commit -m "Build teacher context from external skills"
```

---

### Task 3: Trace And Lesson Provenance

**Files:**
- Modify: `distill/geak/lesson_miner.py`
- Test: extend `distill/geak/tests/test_tracing.py`
- Test: extend `distill/geak/tests/test_lesson_miner.py`

- [ ] **Step 1: Add trace provenance regression test**

Append to `distill/geak/tests/test_tracing.py`:

```python
def test_trace_recorder_preserves_external_skill_refs_in_context(tmp_path):
    recorder = TraceRecorder(
        root=tmp_path,
        run_id="run_external_refs",
        teacher_backend="codex",
        skill_version="triton_ascend@v4",
        problem_set="mini",
        goal="correct",
        max_rounds=1,
        sandbox={"backend": "mock"},
    )
    recorder.record_round(
        problem={"name": "p1", "reference_code": "class Model: pass"},
        round_info={"idx": 0, "phase": "repair"},
        context={
            "external_skill_refs": [
                {
                    "source_name": "ascendopgenagent_triton",
                    "source_commit": "abc",
                    "source_path": "kernel-verifier/SKILL.md",
                    "kernelbook_path": "external_refs/ascendopgenagent_triton/abc/kernel-verifier/SKILL.md",
                    "query": "role=verifier failure=static_decoy",
                    "reason": "phase=repair failure=static_decoy",
                }
            ]
        },
        candidate={"kernel_code": "class ModelNew: pass"},
        verdict={"correct": False, "failure_category": "static_decoy"},
    )

    rows = [json.loads(line) for line in (tmp_path / "run_external_refs" / "rounds.jsonl").read_text().splitlines()]
    assert rows[0]["context"]["external_skill_refs"][0]["source_path"] == "kernel-verifier/SKILL.md"
```

This test should already pass because `TraceRecorder` stores `context` as an object. Keep it as a contract test.

- [ ] **Step 2: Add lesson miner external provenance test**

Append to `distill/geak/tests/test_lesson_miner.py`:

```python
def test_mine_lessons_carries_external_refs_from_successful_repair(tmp_path):
    rounds = [
        {
            "trace_id": "before",
            "problem": {"name": "p1", "op_signature": ["conv2d"]},
            "candidate": {"kernel_sha256": "bad"},
            "context": {
                "external_skill_refs": [
                    {
                        "source_name": "ascendopgenagent_triton",
                        "source_commit": "abc",
                        "source_path": "kernel-verifier/SKILL.md",
                    }
                ]
            },
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
        },
        {
            "trace_id": "after",
            "problem": {"name": "p1", "op_signature": ["conv2d"]},
            "candidate": {"kernel_sha256": "good"},
            "context": {
                "external_skill_refs": [
                    {
                        "source_name": "ascendopgenagent_triton",
                        "source_commit": "abc",
                        "source_path": "kernel-generator/SKILL.md",
                    }
                ]
            },
            "decision_summary": {"actual_fix": "fixed padding mask"},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False},
        },
    ]
    path = tmp_path / "rounds.jsonl"
    with path.open("w") as f:
        for row in rounds:
            f.write(json.dumps(row) + "\n")

    lessons = mine_lessons(path)

    external_refs = lessons[0]["evidence"]["external_refs"]
    assert external_refs == [
        "ascendopgenagent_triton@abc/kernel-generator/SKILL.md",
        "ascendopgenagent_triton@abc/kernel-verifier/SKILL.md",
    ]
    assert lessons[0]["status"] == "pending_ablation"
```

- [ ] **Step 3: Run provenance tests and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_tracing.py::test_trace_recorder_preserves_external_skill_refs_in_context distill/geak/tests/test_lesson_miner.py::test_mine_lessons_carries_external_refs_from_successful_repair -q
```

Expected: first test PASS, second test FAIL with `KeyError: 'external_refs'` or assertion failure.

- [ ] **Step 4: Implement lesson provenance**

Modify `distill/geak/lesson_miner.py`:

```python
def _external_ref_id(ref):
    source_name = _non_empty_text(ref.get("source_name"))
    source_commit = _non_empty_text(ref.get("source_commit"))
    source_path = _non_empty_text(ref.get("source_path"))
    if source_name is None or source_commit is None or source_path is None:
        return None
    return f"{source_name}@{source_commit}/{source_path}"


def _external_refs(*rows):
    refs = []
    seen = set()
    for row in rows:
        context = row.get("context") or {}
        for ref in context.get("external_skill_refs") or []:
            ref_id = _external_ref_id(ref)
            if ref_id is not None and ref_id not in seen:
                seen.add(ref_id)
                refs.append(ref_id)
    return sorted(refs)
```

Then update the lesson object in `mine_lessons` so `evidence` contains both `positive_traces` and `external_refs`, and add `status`:

```python
"evidence": {
    "external_refs": _external_refs(before, after),
    "positive_traces": [
        {
            "before": before.get("trace_id"),
            "after": after.get("trace_id"),
            "failure_category": failure,
            "before_kernel_sha256": before_candidate.get("kernel_sha256"),
            "after_kernel_sha256": after_candidate.get("kernel_sha256"),
        }
    ],
},
"status": "pending_ablation",
```

- [ ] **Step 5: Run lesson and trace tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_tracing.py distill/geak/tests/test_lesson_miner.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit provenance**

Run:

```bash
git add distill/geak/lesson_miner.py distill/geak/tests/test_tracing.py distill/geak/tests/test_lesson_miner.py
git commit -m "Track external skill provenance in lessons"
```

---

### Task 4: Scoreboard

**Files:**
- Create: `distill/geak/scoreboard.py`
- Test: `distill/geak/tests/test_scoreboard.py`

- [ ] **Step 1: Write failing scoreboard tests**

Create `distill/geak/tests/test_scoreboard.py`:

```python
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.scoreboard import Scoreboard, classify_candidate


def test_scoreboard_keeps_fastest_strict_pass_and_discards_wrong_fast_candidate():
    board = Scoreboard()

    first = board.add_candidate(
        trace_id="r0",
        kernel_code="class ModelNew: pass\n# slow",
        verdict={"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.2},
    )
    wrong = board.add_candidate(
        trace_id="r1",
        kernel_code="class ModelNew: pass\n# wrong but fast",
        verdict={"correct": False, "ast_compliant": True, "decoy_kernel": False, "speedup": 9.9},
    )
    faster = board.add_candidate(
        trace_id="r2",
        kernel_code="class ModelNew: pass\n# fast",
        verdict={"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 2.0},
    )

    assert first["became_best"] is True
    assert wrong["became_best"] is False
    assert wrong["discard_reason"] == "not_strict_pass"
    assert faster["became_best"] is True
    assert board.best["trace_id"] == "r2"
    assert board.summary()["best_speedup"] == 2.0


def test_scoreboard_flags_decoy_and_infra_failures():
    decoy = classify_candidate({"correct": True, "ast_compliant": False, "decoy_kernel": True})
    infra = classify_candidate({"correct": False, "failure_category": "remote_timeout_or_disconnect"})

    assert "static_decoy" in decoy["anti_hack_flags"]
    assert "infra_failure" in infra["anti_hack_flags"]
```

- [ ] **Step 2: Run scoreboard tests and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_scoreboard.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.scoreboard'`.

- [ ] **Step 3: Implement scoreboard**

Create `distill/geak/scoreboard.py`:

```python
"""Score ledger for iterative kernel search."""

from __future__ import annotations

from geak.verdicts import is_infra_failure


def is_strict_pass(verdict):
    return (
        verdict.get("correct") is True
        and verdict.get("ast_compliant") is True
        and verdict.get("decoy_kernel") is False
    )


def _speed(verdict):
    value = verdict.get("speedup")
    return value if isinstance(value, (int, float)) else None


def classify_candidate(verdict):
    flags = []
    if verdict.get("decoy_kernel") is True or verdict.get("ast_compliant") is False:
        flags.append("static_decoy")
    if is_infra_failure(verdict):
        flags.append("infra_failure")
    if verdict.get("failure_category") == "ask_error":
        flags.append("ask_error")
    strict = is_strict_pass(verdict)
    return {
        "anti_hack_flags": flags,
        "speedup": _speed(verdict),
        "strict_pass": strict,
    }


class Scoreboard:
    def __init__(self):
        self.rows = []
        self.best = None

    def add_candidate(self, trace_id, kernel_code, verdict, metadata=None):
        classification = classify_candidate(verdict)
        row = {
            "anti_hack_flags": classification["anti_hack_flags"],
            "became_best": False,
            "discard_reason": None,
            "kernel_code": kernel_code,
            "metadata": metadata or {},
            "speedup": classification["speedup"],
            "strict_pass": classification["strict_pass"],
            "trace_id": trace_id,
            "verdict": verdict,
        }
        if not row["strict_pass"]:
            row["discard_reason"] = "not_strict_pass"
        elif self.best is None or (row["speedup"] or 0) > (self.best["speedup"] or 0):
            row["became_best"] = True
            self.best = row
        else:
            row["discard_reason"] = "slower_than_best"
        self.rows.append(row)
        return row

    def summary(self):
        return {
            "best_speedup": None if self.best is None else self.best["speedup"],
            "best_trace_id": None if self.best is None else self.best["trace_id"],
            "num_candidates": len(self.rows),
            "num_strict_pass": sum(1 for row in self.rows if row["strict_pass"]),
        }
```

- [ ] **Step 4: Run scoreboard tests and verify pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_scoreboard.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit scoreboard**

Run:

```bash
git add distill/geak/scoreboard.py distill/geak/tests/test_scoreboard.py
git commit -m "Add kernel search scoreboard"
```

---

### Task 5: Ralph-Style Loop Skeleton

**Files:**
- Create: `distill/geak/ralph_loop.py`
- Test: `distill/geak/tests/test_ralph_loop.py`

- [ ] **Step 1: Write failing Ralph loop tests**

Create `distill/geak/tests/test_ralph_loop.py`:

```python
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.ralph_loop import run_ralph_search
from geak.tracing import TraceRecorder


def test_ralph_search_carries_best_kernel_through_static_context(tmp_path):
    problem = {
        "name": "p1",
        "reference_code": "class Model: pass",
        "prompt_text": "write kernel",
        "entry_point": "Model",
        "op_signature": ["matmul"],
    }
    prompts = []
    responses = [
        ("analysis\n```python\nclass ModelNew:\n    pass\n# slow\n```", ""),
        ("analysis\n```python\nclass ModelNew:\n    pass\n# fast\n```", ""),
    ]

    def ask_fn(messages):
        prompts.append(json.dumps(messages))
        return responses.pop(0)

    def eval_fn(ref, code, task_id, entry_point):
        if "# slow" in code:
            return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 1.0}
        return {"correct": True, "ast_compliant": True, "decoy_kernel": False, "speedup": 2.0}

    trace = TraceRecorder(
        root=tmp_path / "traces",
        run_id="ralph",
        teacher_backend="mock",
        skill_version="test",
        problem_set="mini",
        goal="fast",
        max_rounds=2,
    )

    result = run_ralph_search(
        problem,
        ask_fn,
        eval_fn,
        kernelbook_context_fn=lambda **kwargs: {
            "snippets": [{"path": "external_refs/ref.md", "text": "Use aligned tiling."}],
            "external_skill_refs": [{"source_name": "s", "source_commit": "c", "source_path": "ref.md"}],
            "tool_queries": ["external_refs phase=optimize ops=matmul failure="],
        },
        trace_recorder=trace,
        max_iters=2,
        system_prompt="system",
    )

    assert result["best"]["speedup"] == 2.0
    assert "Current best kernel" in prompts[1]
    rounds = [json.loads(line) for line in (tmp_path / "traces" / "ralph" / "rounds.jsonl").read_text().splitlines()]
    assert len(rounds) == 2
    assert rounds[0]["context"]["external_skill_refs"][0]["source_path"] == "ref.md"


def test_ralph_search_records_ask_error_without_eval(tmp_path):
    problem = {"name": "p1", "reference_code": "class Model: pass", "prompt_text": "write kernel"}
    eval_calls = []

    def ask_fn(messages):
        raise RuntimeError("model unavailable")

    def eval_fn(ref, code, task_id, entry_point):
        eval_calls.append(task_id)
        return {"correct": True}

    result = run_ralph_search(
        problem,
        ask_fn,
        eval_fn,
        kernelbook_context_fn=lambda **kwargs: {"snippets": [], "external_skill_refs": [], "tool_queries": []},
        max_iters=1,
        system_prompt="system",
    )

    assert result["rounds"][0]["verdict"]["failure_category"] == "ask_error"
    assert eval_calls == []
```

- [ ] **Step 2: Run Ralph loop tests and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_ralph_loop.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'geak.ralph_loop'`.

- [ ] **Step 3: Implement Ralph loop skeleton**

Create `distill/geak/ralph_loop.py`:

```python
"""Clean-context Ralph-style search loop for kernel generation."""

from __future__ import annotations

import json
import uuid

from opus_client import extract_last_code_block

from geak.scoreboard import Scoreboard


def _best_block(board):
    if board.best is None:
        return "Current best kernel: none"
    return "\n".join([
        f"Current best trace: {board.best['trace_id']}",
        f"Current best speedup: {board.best['speedup']}",
        "Current best kernel:",
        board.best["kernel_code"] or "",
    ])


def _snippet_block(context):
    lines = []
    for snippet in context.get("snippets") or []:
        lines.append(f"### {snippet['path']}")
        lines.append(snippet["text"])
    return "\n".join(lines)


def _build_messages(problem, system_prompt, board, context, last_feedback):
    user_parts = [
        problem.get("prompt_text") or "Write an optimized Triton Ascend kernel.",
        "Reference code:",
        problem.get("reference_code") or "",
        _best_block(board),
        "Selected external references:",
        _snippet_block(context),
        "Scoreboard summary:",
        json.dumps(board.summary(), sort_keys=True),
    ]
    if last_feedback:
        user_parts.extend(["Last feedback:", last_feedback])
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def _record_trace(trace_recorder, problem, idx, context, code, verdict, prompt_text, response_text, raw_events, feedback_text):
    if trace_recorder is None:
        return None
    return trace_recorder.record_round(
        problem=problem,
        round_info={"phase": "ralph", "idx": idx},
        context=context,
        candidate={"kernel_code": code},
        verdict=verdict,
        prompt_text=prompt_text,
        response_text=response_text,
        raw_events=raw_events or None,
        feedback_text=feedback_text,
    )


def run_ralph_search(
    problem,
    ask_fn,
    eval_fn,
    kernelbook_context_fn,
    trace_recorder=None,
    max_iters=3,
    system_prompt="You are an expert Triton Ascend kernel engineer.",
):
    board = Scoreboard()
    rounds = []
    last_feedback = None
    for idx in range(max_iters):
        phase = "generate" if board.best is None else "optimize"
        context = kernelbook_context_fn(
            op_signature=problem.get("op_signature", []),
            failure=None if last_feedback is None else "output_mismatch",
            phase=phase,
        )
        trace_context = {
            "external_skill_refs": context.get("external_skill_refs", []),
            "static_snippets": [snippet.get("path") for snippet in context.get("snippets", [])],
            "tool_queries": context.get("tool_queries", []),
        }
        messages = _build_messages(problem, system_prompt, board, context, last_feedback)
        prompt_text = json.dumps(messages, ensure_ascii=False, indent=2)
        try:
            response_text, raw_events = ask_fn(messages)
        except Exception as exc:
            verdict = {"correct": False, "failure_category": "ask_error", "error_message": str(exc)}
            _record_trace(trace_recorder, problem, idx, trace_context, None, verdict, prompt_text, None, None, None)
            rounds.append({"idx": idx, "verdict": verdict, "kernel_code": None})
            break

        code = extract_last_code_block(response_text)
        verdict = eval_fn(
            problem.get("reference_code", ""),
            code,
            f"{problem.get('name', 'problem')}_ralph_{idx}_{uuid.uuid4().hex[:8]}",
            problem.get("entry_point", "Model"),
        )
        trace_id = _record_trace(
            trace_recorder,
            problem,
            idx,
            trace_context,
            code,
            verdict,
            prompt_text,
            response_text,
            raw_events,
            last_feedback,
        )
        row = board.add_candidate(trace_id or f"round_{idx}", code, verdict)
        rounds.append({"idx": idx, "kernel_code": code, "scoreboard": row, "verdict": verdict})
        last_feedback = verdict.get("error_message") or json.dumps(verdict, sort_keys=True)
    return {"best": board.best or {}, "rounds": rounds, "scoreboard": board.summary()}
```

- [ ] **Step 4: Run Ralph loop tests and verify pass**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_ralph_loop.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit Ralph loop skeleton**

Run:

```bash
git add distill/geak/ralph_loop.py distill/geak/tests/test_ralph_loop.py
git commit -m "Add Ralph-style kernel search loop"
```

---

### Task 6: KernelBook CLI For External References

**Files:**
- Modify: `distill/geak/kernelbook/cli.py`
- Test: extend `distill/geak/tests/test_kernelbook.py`

- [ ] **Step 1: Add failing CLI tests**

Append to `distill/geak/tests/test_kernelbook.py`:

```python
def test_cli_external_context_prints_selected_reference(tmp_path):
    doc = tmp_path / "external_refs" / "ascendopgenagent_triton" / "abc" / "kernel-verifier" / "SKILL.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("# Verifier\nNo forbidden torch fallback.\n")
    doc.with_suffix(doc.suffix + ".json").write_text(json.dumps({
        "backend": ["ascend"],
        "dsl": "triton_ascend",
        "failures": ["static_decoy"],
        "kind": "skill",
        "ops": ["conv"],
        "optimizations": [],
        "role": "verifier",
        "source_commit": "abc",
        "source_name": "ascendopgenagent_triton",
        "source_path": "kernel-verifier/SKILL.md",
        "status": "external_reference",
    }))

    out = _run_kernelbook_cli(
        tmp_path,
        "external",
        "context",
        "--op",
        "conv2d",
        "--failure",
        "static_decoy",
        "--phase",
        "repair",
    )

    assert "kernel-verifier/SKILL.md" in out
    assert "No forbidden torch fallback" in out


def test_cli_external_ingest_imports_mini_tree(tmp_path):
    source = tmp_path / "source"
    (source / "kernel-generator").mkdir(parents=True)
    (source / "kernel-generator" / "SKILL.md").write_text("# Generator\nMatMul tiling.\n")
    book = tmp_path / "book"
    cmd = [
        sys.executable,
        "-m",
        "geak.kernelbook.cli",
        "--root",
        str(book),
        "external",
        "ingest",
        "--source-root",
        str(source),
        "--source-name",
        "ascendopgenagent_triton",
        "--source-commit",
        "abc",
    ]
    out = subprocess.check_output(cmd, text=True, env=_cli_env())

    assert "file_count=1" in out
    assert (book / "external_refs" / "ascendopgenagent_triton" / "abc" / "kernel-generator" / "SKILL.md").exists()
```

- [ ] **Step 2: Run CLI tests and verify failure**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_kernelbook.py::test_cli_external_context_prints_selected_reference distill/geak/tests/test_kernelbook.py::test_cli_external_ingest_imports_mini_tree -q
```

Expected: FAIL because `external` subcommand is not defined.

- [ ] **Step 3: Implement CLI subcommands**

Modify `distill/geak/kernelbook/cli.py`:

```python
from geak.kernelbook.context import build_external_skill_context
from geak.kernelbook.external_skill_ingest import ingest_external_skill_source
```

Add parser setup inside `main` after the `skill` parser:

```python
external_parser = subparsers.add_parser("external")
external_subparsers = external_parser.add_subparsers(dest="external_command", required=True)
external_ingest = external_subparsers.add_parser("ingest")
external_ingest.add_argument("--source-root", required=True, type=Path)
external_ingest.add_argument("--source-name", required=True)
external_ingest.add_argument("--source-commit", required=True)
external_ingest.add_argument("--source-url", default="")
external_ingest.add_argument("--license", default="Apache-2.0")
external_context = external_subparsers.add_parser("context")
external_context.add_argument("--op", action="append", default=[])
external_context.add_argument("--failure")
external_context.add_argument("--phase", default="generate")
external_context.add_argument("--limit", type=int, default=3)
external_context.add_argument("--char-budget", type=int, default=1200)
```

Add command handling before the final `elif args.command == "skill"` block or after it:

```python
elif args.command == "external":
    if args.external_command == "ingest":
        manifest = ingest_external_skill_source(
            args.source_root,
            args.root,
            source_name=args.source_name,
            source_commit=args.source_commit,
            source_url=args.source_url,
            license_name=args.license,
        )
        print(f"source={manifest['source_name']} commit={manifest['source_commit']} file_count={manifest['file_count']} searchable_count={manifest['searchable_count']}")
    elif args.external_command == "context":
        context = build_external_skill_context(
            args.root,
            op_signature=args.op,
            failure=args.failure,
            phase=args.phase,
            limit=args.limit,
            char_budget=args.char_budget,
        )
        for snippet in context["snippets"]:
            print(f"### {snippet['path']}")
            print(snippet["text"])
```

- [ ] **Step 4: Run CLI tests and full KernelBook tests**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_kernelbook.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit CLI integration**

Run:

```bash
git add distill/geak/kernelbook/cli.py distill/geak/tests/test_kernelbook.py
git commit -m "Expose external skills through KernelBook CLI"
```

---

### Task 7: Full Verification

**Files:**
- No new files.

- [ ] **Step 1: Run focused test suite**

Run:

```bash
/home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m pytest distill/geak/tests/test_tracing.py distill/geak/tests/test_geak_loop.py distill/geak/tests/test_geak_loop_tracing.py distill/geak/tests/test_run_set_prompt.py distill/geak/tests/test_run_set_tracing.py distill/geak/tests/test_kernelbook.py distill/geak/tests/test_external_skill_ingest.py distill/geak/tests/test_kernelbook_context.py distill/geak/tests/test_lesson_miner.py distill/geak/tests/test_student_export.py distill/geak/tests/test_scoreboard.py distill/geak/tests/test_ralph_loop.py distill/geak/tests/test_rag.py -q
```

Expected: all selected tests pass.

- [ ] **Step 2: Run diff check**

Run:

```bash
git diff --check main..HEAD
```

Expected: no output.

- [ ] **Step 3: Run CLI smoke with a temporary external skill tree**

Run:

```bash
tmp_root="$(mktemp -d)"
mkdir -p "$tmp_root/source/kernel-generator"
printf '# Generator\nMatMul tiling.\n' > "$tmp_root/source/kernel-generator/SKILL.md"
PYTHONPATH=distill /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m geak.kernelbook.cli --root "$tmp_root/book" external ingest --source-root "$tmp_root/source" --source-name ascendopgenagent_triton --source-commit smoke
PYTHONPATH=distill /home/yubaifeng/e84381970/envs/drkernel310/bin/python3.10 -m geak.kernelbook.cli --root "$tmp_root/book" external context --op matmul --phase generate
```

Expected: first command prints `file_count=1`; second command prints `kernel-generator/SKILL.md`.

- [ ] **Step 4: Commit verification-only updates if any**

If verification required no code changes, do not create an empty commit. If a fix was needed, commit it with:

```bash
git add <changed-files>
git commit -m "Verify external skill ingest pipeline"
```
