"""Import external Triton skill bundles into KernelBook."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path, PurePosixPath


TEXT_SUFFIXES = {".md", ".py", ".txt"}
ROLE_BY_DIR = {
    "kernel-generator": "generator",
    "kernel-verifier": "verifier",
    "latency-optimizer": "optimizer",
    "kernel-splitter": "splitter",
    "kernel-designer": "designer",
    "op-task-extractor": "task_extractor",
    "triton-ascend-conv": "generator",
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
    "static_decoy": ("forbidden", "forbidden torch", "torch fallback", "pytorch fallback", "decoy", "禁止", "退化"),
    "ub_overflow": ("ub overflow", "unified buffer"),
}
OPTIMIZATION_TAGS = {
    "autotune": ("autotune", "auto tune"),
    "avoid_scalar_lowering": ("avoid scalar", "scalar lowering"),
    "constexpr": ("constexpr",),
    "dimension_merge": ("dimension merge", "merge dimensions"),
    "load_order": ("load order",),
    "pass_merge": ("pass merge", "fuse pass"),
    "scalar_to_vector": ("scalar to vector",),
    "split_case": ("split case",),
    "tiling": ("tiling", "tile"),
    "vector_core_partition": ("vector core", "physical ai cores", "core count"),
}


def _validate_component(value, label):
    if not value:
        raise ValueError(f"{label} must be a non-empty single path component")
    if "\\" in value:
        raise ValueError(f"{label} must be a single path component")

    path = PurePosixPath(value)
    if value in {".", ".."} or path.name != value:
        raise ValueError(f"{label} must be a single path component")
    return value


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contains_any(haystack, needles):
    return any(needle in haystack for needle in needles)


def _infer_tags(haystack, tags):
    return sorted(tag for tag, needles in tags.items() if _contains_any(haystack, needles))


def infer_metadata(rel_path, text, source_name, source_commit):
    rel_path = PurePosixPath(str(rel_path))
    parts = rel_path.parts
    first_dir = parts[0] if parts else ""
    path_text = rel_path.as_posix().lower()
    haystack = f"{path_text}\n{text}".lower()

    if rel_path.name == "SKILL.md":
        kind = "skill"
    elif "scripts" in parts:
        kind = "script"
    else:
        kind = "reference"

    return {
        "backend": ["ascend"],
        "dsl": "triton_ascend",
        "failures": _infer_tags(haystack, FAILURE_TAGS),
        "kind": kind,
        "ops": _infer_tags(haystack, OP_TAGS),
        "optimizations": _infer_tags(haystack, OPTIMIZATION_TAGS),
        "role": ROLE_BY_DIR.get(first_dir, "reference"),
        "source_commit": source_commit,
        "source_name": source_name,
        "source_path": rel_path.as_posix(),
        "status": "external_reference",
    }


def _copy_raw_tree(source_root, raw_root):
    if raw_root.exists():
        shutil.rmtree(raw_root)
    raw_root.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_root, raw_root)


def _reject_symlinks(source_root):
    if source_root.is_symlink():
        raise ValueError(f"symlinks are not allowed in external skill source: {source_root}")

    for path in sorted(source_root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlinks are not allowed in external skill source: {path}")


def _write_search_docs(source_root, docs_root, source_name, source_commit):
    if docs_root.exists():
        shutil.rmtree(docs_root)
    docs_root.mkdir(parents=True, exist_ok=True)

    searchable_count = 0
    for path in sorted(source_root.rglob("*")):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue

        rel_path = path.relative_to(source_root)
        text = path.read_text(encoding="utf-8")
        dest = docs_root / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        metadata = infer_metadata(rel_path.as_posix(), text, source_name, source_commit)
        dest.with_suffix(dest.suffix + ".json").write_text(
            json.dumps(metadata, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        searchable_count += 1

    return searchable_count


def _build_manifest(source_root, source_name, source_commit, source_url, license_name, dest_root, raw_root, searchable_count):
    files = {}
    for path in sorted(source_root.rglob("*")):
        if not path.is_file():
            continue
        rel_path = path.relative_to(source_root).as_posix()
        files[rel_path] = {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }

    return {
        "source_name": source_name,
        "source_url": source_url,
        "source_commit": source_commit,
        "imported_at_unix": int(time.time()),
        "license": license_name,
        "root": raw_root.relative_to(dest_root).as_posix(),
        "file_count": len(files),
        "searchable_count": searchable_count,
        "files": files,
    }


def ingest_external_skill_source(
    source_root,
    dest_root,
    source_name,
    source_commit,
    source_url="",
    license_name="Apache-2.0",
):
    source_name = _validate_component(source_name, "source_name")
    source_commit = _validate_component(source_commit, "source_commit")
    source_root = Path(source_root)
    dest_root = Path(dest_root)
    if not source_root.is_dir():
        raise ValueError(f"source_root must be a directory: {source_root}")
    _reject_symlinks(source_root)

    version_root = dest_root / "sources" / source_name / "versions" / source_commit
    raw_root = version_root / "raw"
    _copy_raw_tree(source_root, raw_root)

    docs_root = dest_root / "external_refs" / source_name / source_commit
    searchable_count = _write_search_docs(source_root, docs_root, source_name, source_commit)

    manifest = _build_manifest(
        source_root,
        source_name,
        source_commit,
        source_url,
        license_name,
        dest_root,
        raw_root,
        searchable_count,
    )
    version_root.mkdir(parents=True, exist_ok=True)
    (version_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
