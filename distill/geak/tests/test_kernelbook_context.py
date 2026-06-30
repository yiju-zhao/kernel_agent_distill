import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.kernelbook.context import build_external_skill_context
from geak.kernelbook.online_lessons import write_online_lesson


def _write_doc(root, rel, metadata, text):
    path = root / "external_refs" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")


def _write_online_doc(root, rel, metadata, text):
    path = root / "online_lessons" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")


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
    assert context["tool_queries"] == ["kernelbook phase=repair ops=conv2d failure=static_decoy hardware="]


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


def test_context_builder_prioritizes_op_specific_conv_skill(tmp_path):
    _write_doc(
        tmp_path,
        "ascendopgenagent_triton/abc/kernel-generator/SKILL.md",
        {
            "backend": ["ascend"],
            "dsl": "triton_ascend",
            "failures": ["static_decoy"],
            "kind": "skill",
            "ops": ["conv"],
            "optimizations": [],
            "role": "generator",
            "source_commit": "abc",
            "source_name": "ascendopgenagent_triton",
            "source_path": "kernel-generator/SKILL.md",
            "status": "external_reference",
        },
        "# Generic generator\nNever fall back to torch for conv.\n",
    )
    _write_doc(
        tmp_path,
        "ascendopgenagent_triton/abc/triton-ascend-conv/SKILL.md",
        {
            "backend": ["ascend"],
            "dsl": "triton_ascend",
            "failures": ["static_decoy", "output_mismatch"],
            "kind": "skill",
            "ops": ["conv"],
            "optimizations": ["tiling"],
            "role": "generator",
            "source_commit": "abc",
            "source_name": "ascendopgenagent_triton",
            "source_path": "triton-ascend-conv/SKILL.md",
            "status": "external_reference",
        },
        "# Conv generator\nUse implicit GEMM for Conv2d and Conv3d.\n",
    )
    _write_doc(
        tmp_path,
        "ascendopgenagent_triton/abc/triton-ascend-conv/references/conv2d_triton_ascend.py",
        {
            "backend": ["ascend"],
            "dsl": "triton_ascend",
            "failures": ["output_mismatch"],
            "kind": "reference",
            "ops": ["conv"],
            "optimizations": ["tiling"],
            "role": "generator",
            "source_commit": "abc",
            "source_name": "ascendopgenagent_triton",
            "source_path": "triton-ascend-conv/references/conv2d_triton_ascend.py",
            "status": "external_reference",
        },
        "# conv2d implicit GEMM reference\n",
    )

    context = build_external_skill_context(
        tmp_path,
        op_signature=["conv2d"],
        failure=None,
        phase="generate",
        limit=2,
        char_budget=500,
    )

    assert context["snippets"][0]["path"] == "external_refs/ascendopgenagent_triton/abc/triton-ascend-conv/SKILL.md"
    assert "implicit GEMM" in context["snippets"][0]["text"]
    assert context["external_skill_refs"][0]["source_path"] == "triton-ascend-conv/SKILL.md"
    assert context["snippets"][1]["path"].endswith("triton-ascend-conv/references/conv2d_triton_ascend.py")


def test_context_builder_returns_empty_contract_for_zero_limits(tmp_path):
    expected = {"snippets": [], "external_skill_refs": [], "lesson_refs": [], "tool_queries": []}

    assert build_external_skill_context(
        tmp_path,
        op_signature=["matmul"],
        phase="generate",
        limit=0,
        char_budget=80,
    ) == expected
    assert build_external_skill_context(
        tmp_path,
        op_signature=["matmul"],
        phase="generate",
        limit=2,
        char_budget=0,
    ) == expected


def test_context_builder_prioritizes_hardware_online_lessons(tmp_path):
    _write_doc(
        tmp_path,
        "ascendopgenagent_triton/abc/kernel-generator/conv.md",
        {
            "backend": ["ascend"],
            "dsl": "triton_ascend",
            "failures": ["runtime_error"],
            "kind": "reference",
            "ops": ["conv"],
            "optimizations": [],
            "role": "generator",
            "source_commit": "abc",
            "source_name": "ascendopgenagent_triton",
            "source_path": "kernel-generator/conv.md",
            "status": "external_reference",
        },
        "# Conv reference\nGeneral conv advice.\n",
    )
    _write_online_doc(
        tmp_path,
        "runs/r1/conv/runtime_error.md",
        {
            "backend": ["ascend"],
            "dsl": "triton_ascend",
            "failures": ["runtime_error"],
            "hardware": ["Ascend910_9362"],
            "kind": "lesson",
            "ops": ["conv"],
            "phase": "repair",
            "role": "verifier",
            "source_name": "online",
            "source_commit": "r1",
            "source_path": "runs/r1/conv/runtime_error.md",
            "status": "online_lesson",
        },
        "# Runtime lesson\nOn Ascend910_9362, avoid the bad launch pattern.\n",
    )

    context = build_external_skill_context(
        tmp_path,
        op_signature=["conv2d"],
        failure="runtime_error",
        phase="repair",
        arch="Ascend910_9362",
        limit=2,
        char_budget=500,
    )

    assert context["snippets"][0]["path"] == "online_lessons/runs/r1/conv/runtime_error.md"
    assert "Ascend910_9362" in context["snippets"][0]["text"]
    assert context["lesson_refs"][0]["status"] == "online_lesson"
    assert context["tool_queries"] == [
        "kernelbook phase=repair ops=conv2d failure=runtime_error hardware=Ascend910_9362"
    ]


def test_context_builder_ignores_infra_online_lessons(tmp_path):
    _write_online_doc(
        tmp_path,
        "runs/r1/conv/remote.md",
        {
            "backend": ["ascend"],
            "dsl": "triton_ascend",
            "failures": ["remote_timeout_or_disconnect"],
            "hardware": ["Ascend910_9362"],
            "kind": "lesson",
            "ops": ["conv"],
            "phase": "repair",
            "role": "verifier",
            "source_name": "online",
            "source_commit": "r1",
            "source_path": "runs/r1/conv/remote.md",
            "status": "online_lesson",
        },
        "# Remote timeout\nRelay disconnected; this is not a kernel lesson.\n",
    )

    context = build_external_skill_context(
        tmp_path,
        op_signature=["conv2d"],
        failure="remote_timeout_or_disconnect",
        phase="repair",
        arch="Ascend910_9362",
        limit=2,
        char_budget=500,
    )

    assert context["snippets"] == []
    assert context["lesson_refs"] == []


def test_write_online_lesson_creates_searchable_hardware_doc(tmp_path):
    lesson = write_online_lesson(
        tmp_path,
        run_id="run1",
        problem={"name": "p1", "op_signature": ["conv2d"]},
        round_idx=0,
        phase="generate",
        verdict={
            "correct": False,
            "failure_category": "grid_limit",
            "speedup": 0.0,
            "error_message": "grid dimension exceeds 65535",
        },
        candidate={"kernel_code": "class ModelNew: pass"},
        hardware_profile={"name": "Ascend910_9362", "backend": "ascend", "dsl": "triton_ascend"},
        source_trace_id="trace1",
    )

    assert lesson["metadata"]["hardware"] == ["Ascend910_9362"]
    assert lesson["metadata"]["failures"] == ["grid_limit"]
    assert lesson["path"].startswith("online_lessons/run1/p1/")

    context = build_external_skill_context(
        tmp_path,
        op_signature=["conv2d"],
        failure="grid_limit",
        phase="repair",
        arch="Ascend910_9362",
        limit=1,
        char_budget=500,
    )
    assert context["snippets"][0]["path"] == lesson["path"]
    assert "grid dimension exceeds 65535" in context["snippets"][0]["text"]


def test_write_online_lesson_skips_infra_failures(tmp_path):
    lesson = write_online_lesson(
        tmp_path,
        run_id="run1",
        problem={"name": "p1", "op_signature": ["conv2d"]},
        round_idx=0,
        phase="generate",
        verdict={
            "correct": False,
            "failure_category": "remote_timeout_or_disconnect",
            "error_message": "remote relay timed out",
        },
        candidate={"kernel_code": "class ModelNew: pass"},
        hardware_profile={"name": "Ascend910_9362", "backend": "ascend", "dsl": "triton_ascend"},
        source_trace_id="trace1",
    )

    assert lesson is None
    assert not (tmp_path / "online_lessons").exists()
