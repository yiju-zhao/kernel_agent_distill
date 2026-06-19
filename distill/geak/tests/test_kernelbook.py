import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.kernelbook.index import iter_documents, retrieve, search
from geak.kernelbook.seed import seed_triton_ascend


def _cli_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return env


def _run_kernelbook_cli(tmp_path, *args):
    cmd = [
        sys.executable,
        "-m",
        "geak.kernelbook.cli",
        "--root",
        str(tmp_path),
        *args,
    ]
    return subprocess.check_output(cmd, text=True, env=_cli_env())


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
    out = _run_kernelbook_cli(tmp_path, "search", "--query", "UB overflow")
    assert "gotchas/ub.md" in out
    assert "Reduce BLOCK sizes" in out


def test_cli_trace_show_fixes_reads_trace_recorder_rounds(tmp_path):
    run_root = tmp_path / "traces" / "run_a"
    run_root.mkdir(parents=True)
    rows = [
        {
            "trace_id": "failed_round",
            "problem": {"name": "problem_1093_Conv2d"},
            "candidate": {"kernel_ref": "artifacts/kernels/bad.py"},
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
            "feedback_text": "padding mismatch at right edge",
        },
        {
            "trace_id": "fixed_round",
            "problem": {"name": "problem_1093_Conv2d"},
            "candidate": {"kernel_ref": "artifacts/kernels/good.py"},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False},
            "decision_summary": {"actual_fix": "guarded the output mask"},
        },
    ]
    with (run_root / "rounds.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    out = _run_kernelbook_cli(tmp_path, "trace", "--problem", "1093", "--show-fixes")

    assert "run_a" in out
    assert "failed_round -> fixed_round" in out
    assert "output_mismatch" in out
    assert "padding mismatch" in out
    assert "guarded the output mask" in out
    assert "artifacts/kernels/good.py" in out


def test_cli_trace_show_fixes_respects_zero_limit(tmp_path):
    run_root = tmp_path / "traces" / "run_a"
    run_root.mkdir(parents=True)
    rows = [
        {
            "trace_id": "failed_round",
            "problem": {"name": "problem_1093_Conv2d"},
            "candidate": {"kernel_ref": "artifacts/kernels/bad.py"},
            "verdict": {"correct": False, "failure_category": "output_mismatch"},
        },
        {
            "trace_id": "fixed_round",
            "problem": {"name": "problem_1093_Conv2d"},
            "candidate": {"kernel_ref": "artifacts/kernels/good.py"},
            "verdict": {"correct": True, "ast_compliant": True, "decoy_kernel": False},
        },
    ]
    with (run_root / "rounds.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    out = _run_kernelbook_cli(tmp_path, "trace", "--problem", "1093", "--show-fixes", "--limit", "0")

    assert out == ""


def test_cli_skill_show_reads_current_version(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "SKILL.md").write_text("# Skill v1\nUse block masks.\n")
    (source / "gotchas.md").write_text("# Gotchas v1\nAvoid UB overflow.\n")
    seed_triton_ascend(source, tmp_path, version="v1")

    out = _run_kernelbook_cli(tmp_path, "skill", "show", "--version", "current")

    assert "triton_ascend@v1/SKILL.md" in out
    assert "# Skill v1" in out
    assert "Use block masks." in out
    assert "triton_ascend@v1/gotchas.md" in out
    assert "Avoid UB overflow." in out


def test_cli_skill_diff_outputs_version_file_diff(tmp_path):
    v3 = tmp_path / "skills" / "triton_ascend" / "versions" / "v3"
    v4 = tmp_path / "skills" / "triton_ascend" / "versions" / "v4"
    v3.mkdir(parents=True)
    v4.mkdir(parents=True)
    (v3 / "SKILL.md").write_text("# Skill\nold mask rule\n")
    (v4 / "SKILL.md").write_text("# Skill\nnew mask rule\n")

    out = _run_kernelbook_cli(tmp_path, "skill", "diff", "v3", "v4")

    assert "--- v3/SKILL.md" in out
    assert "+++ v4/SKILL.md" in out
    assert "-old mask rule" in out
    assert "+new mask rule" in out


def test_cli_external_context_prints_selected_reference(tmp_path):
    path = tmp_path / "external_refs" / "ascendopgenagent_triton" / "abc" / "kernel-verifier" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text("# Verifier\nNo forbidden torch fallback.\n")
    path.with_suffix(path.suffix + ".json").write_text(json.dumps({
        "backend": ["ascend"],
        "dsl": "triton_ascend",
        "failures": ["static_decoy"],
        "kind": "skill",
        "ops": ["conv"],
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


def test_cli_external_ingest_reports_validation_errors_without_traceback(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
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
        "../bad",
        "--source-commit",
        "abc",
    ]

    result = subprocess.run(cmd, text=True, capture_output=True, env=_cli_env())

    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "source_name" in result.stderr


def test_retrieve_and_search_return_empty_when_limit_is_zero(tmp_path):
    _write_doc(
        tmp_path,
        "gotchas/anything.md",
        {"ops": ["conv2d"], "failures": ["output_mismatch"], "backend": ["ascend"], "status": "canonical"},
        "anything worth finding",
    )

    assert retrieve(tmp_path, op="conv2d", failure="output_mismatch", backend="ascend", limit=0) == []
    assert search(tmp_path, "anything", limit=0) == []


@pytest.mark.parametrize("metadata_text", ["[]", "{"])
def test_iter_documents_rejects_invalid_metadata_with_path_context(tmp_path, metadata_text):
    path = tmp_path / "bad.md"
    path.write_text("bad metadata")
    (tmp_path / "bad.md.json").write_text(metadata_text)

    with pytest.raises(ValueError, match="bad.md.json"):
        list(iter_documents(tmp_path))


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
    assert (dest / "skills" / "triton_ascend" / "current.txt").read_text() == "v1\n"
    assert (dest / "templates" / "conv2d.py").read_text() == "# conv2d\n"


@pytest.mark.parametrize("version", ["../bad", "/bad"])
def test_seed_triton_ascend_rejects_unsafe_versions(tmp_path, version):
    source = tmp_path / "source"
    source.mkdir()
    dest = tmp_path / "book"

    with pytest.raises(ValueError):
        seed_triton_ascend(source, dest, version=version)


def test_seed_triton_ascend_cleans_previous_seeded_files(tmp_path):
    source = tmp_path / "source"
    (source / "templates").mkdir(parents=True)
    (source / "SKILL.md").write_text("# Skill v1\n")
    (source / "gotchas.md").write_text("# Gotchas\n")
    (source / "templates" / "old.py").write_text("# old\n")
    dest = tmp_path / "book"
    (dest / "templates").mkdir(parents=True)
    (dest / "templates" / "manual.py").write_text("# manual\n")

    version_root = seed_triton_ascend(source, dest, version="v1")
    assert (version_root / "gotchas.md").exists()
    assert (dest / "templates" / "old.py").exists()

    next_source = tmp_path / "next_source"
    (next_source / "templates").mkdir(parents=True)
    (next_source / "SKILL.md").write_text("# Skill v2\n")
    (next_source / "templates" / "new.py").write_text("# new\n")

    version_root = seed_triton_ascend(next_source, dest, version="v1")

    assert not (version_root / "gotchas.md").exists()
    assert (dest / "templates" / "manual.py").read_text() == "# manual\n"
    assert not (dest / "templates" / "old.py").exists()
    assert (dest / "templates" / "new.py").read_text() == "# new\n"
