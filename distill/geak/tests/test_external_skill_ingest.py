import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from geak.kernelbook.external_skill_ingest import infer_metadata, ingest_external_skill_source
from geak.kernelbook.index import iter_documents, retrieve, search


def _write_external_tree(root):
    source = root / "skills" / "triton"
    (source / "kernel-generator" / "references").mkdir(parents=True)
    (source / "latency-optimizer" / "references").mkdir(parents=True)
    (source / "kernel-verifier" / "scripts").mkdir(parents=True)
    (source / "kernel-generator" / "SKILL.md").write_text(
        "# Triton Ascend generator\n"
        "禁止 PyTorch 退化。Conv2d must preserve padding and masks.\n",
        encoding="utf-8",
    )
    (source / "kernel-generator" / "references" / "triton-ascend-matmul.md").write_text(
        "# MatMul 算子优化\n"
        "Use fixed core count and aligned tiling for Ascend matmul.\n",
        encoding="utf-8",
    )
    (source / "latency-optimizer" / "references" / "vector_core_partition.md").write_text(
        "# 分核优化\n"
        "Grid should match physical AI cores and avoid tiny-shape overlaunch.\n",
        encoding="utf-8",
    )
    (source / "kernel-verifier" / "scripts" / "validate_triton_impl.py").write_text(
        "print('validate forbidden torch fallback')\n",
        encoding="utf-8",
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
    assert (raw_root / "kernel-generator" / "SKILL.md").read_text(encoding="utf-8").startswith("# Triton")
    assert manifest["source_commit"] == "abc123"
    assert manifest["license"] == "Apache-2.0"
    assert manifest["root"] == "sources/ascendopgenagent_triton/versions/abc123/raw"
    assert manifest["file_count"] == 4
    assert manifest["searchable_count"] == 4
    assert "kernel-generator/SKILL.md" in manifest["files"]
    assert len(manifest["files"]["kernel-generator/SKILL.md"]["sha256"]) == 64

    written_manifest = json.loads((raw_root.parent / "manifest.json").read_text(encoding="utf-8"))
    assert written_manifest["root"] == "sources/ascendopgenagent_triton/versions/abc123/raw"
    assert written_manifest["searchable_count"] == 4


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

    skill = next(hit for hit in iter_documents(book / "external_refs") if hit["path"].endswith("kernel-generator/SKILL.md"))
    assert "static_decoy" in skill["metadata"]["failures"]

    verifier_hits = search(book / "external_refs", "forbidden torch fallback", limit=10)
    assert any(hit["metadata"]["role"] == "verifier" for hit in verifier_hits)
    assert any(hit["metadata"]["kind"] == "script" for hit in verifier_hits)


@pytest.mark.parametrize(
    "text",
    [
        "禁止 PyTorch 退化。",
        "Never use forbidden torch compute.",
    ],
)
def test_infer_metadata_tags_static_decoy_wording(text):
    metadata = infer_metadata("kernel-generator/SKILL.md", text, "ascendopgenagent_triton", "abc123")

    assert "static_decoy" in metadata["failures"]


def test_infer_metadata_treats_triton_ascend_conv_skill_as_generator():
    metadata = infer_metadata(
        "triton-ascend-conv/SKILL.md",
        "# Triton Ascend conv\nUse implicit GEMM for Conv2d and Conv3d.",
        "ascendopgenagent_triton",
        "abc123",
    )

    assert metadata["kind"] == "skill"
    assert metadata["role"] == "generator"
    assert "conv" in metadata["ops"]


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


def test_ingest_external_skill_source_rejects_outside_file_symlink(tmp_path):
    source = _write_external_tree(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text("print('outside')\n", encoding="utf-8")
    (source / "kernel-generator" / "references" / "outside.py").symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        ingest_external_skill_source(
            source,
            tmp_path / "book",
            source_name="ascendopgenagent_triton",
            source_commit="abc123",
        )


def test_ingest_external_skill_source_rejects_outside_dir_symlink(tmp_path):
    source = _write_external_tree(tmp_path)
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "outside.md").write_text("# outside\n", encoding="utf-8")
    (source / "latency-optimizer" / "references" / "outside_dir").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        ingest_external_skill_source(
            source,
            tmp_path / "book",
            source_name="ascendopgenagent_triton",
            source_commit="abc123",
        )
