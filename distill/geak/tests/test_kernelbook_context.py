import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.kernelbook.context import build_external_skill_context


def _write_doc(root, rel, metadata, text):
    path = root / "external_refs" / rel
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


def test_context_builder_returns_empty_contract_for_zero_limits(tmp_path):
    expected = {"snippets": [], "external_skill_refs": [], "tool_queries": []}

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
