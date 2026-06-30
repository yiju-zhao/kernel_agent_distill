"""Build static teacher context from external KernelBook references."""

from __future__ import annotations

from pathlib import Path

from geak.kernelbook.index import iter_documents


ROLE_BY_PHASE = {
    "generate": {"designer", "generator"},
    "repair": {"generator", "verifier"},
    "optimize": {"optimizer", "splitter"},
    "split": {"splitter", "optimizer"},
}

INFRA_FAILURES = {"remote_timeout_or_disconnect", "cann_env_runtime"}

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
    if isinstance(value, set):
        return [str(item) for item in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _metadata_values(metadata, key):
    value = metadata.get(key)
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {str(item).lower() for item in value}
    return {str(value).lower()}


def _normalized_ops(op_signature):
    ops = set()
    for op in _as_list(op_signature):
        lowered = op.lower()
        ops.add(lowered)
        if lowered.startswith("convtranspose"):
            ops.add("conv")
        else:
            ops.add(OP_ALIASES.get(lowered, lowered))
    return ops


def _specific_matches(metadata, ops, failure, hardware):
    doc_ops = _metadata_values(metadata, "ops")
    doc_failures = _metadata_values(metadata, "failures")
    doc_hardware = _metadata_values(metadata, "hardware")
    op_match = bool(ops and doc_ops.intersection(ops))
    failure_match = bool(failure and failure.lower() in doc_failures)
    hardware_match = bool(hardware and hardware.lower() in doc_hardware)
    return op_match, failure_match, hardware_match


def _path_matches_ops(doc, ops):
    metadata = doc.get("metadata") or {}
    path_text = f"{doc.get('path', '')}\n{metadata.get('source_path', '')}".lower()
    return any(op and op in path_text for op in ops)


def _score_doc(doc, phase, ops, failure, hardware):
    metadata = doc.get("metadata") or {}
    if "ascend" not in _metadata_values(metadata, "backend"):
        return None
    if metadata.get("dsl") != "triton_ascend":
        return None

    phase_roles = ROLE_BY_PHASE.get(phase, set())
    role_match = str(metadata.get("role", "")).lower() in phase_roles
    op_match, failure_match, hardware_match = _specific_matches(metadata, ops, failure, hardware)
    is_online_lesson = metadata.get("status") == "online_lesson"
    if is_online_lesson and _metadata_values(metadata, "failures").intersection(INFRA_FAILURES):
        return None
    if (ops or failure) and (not role_match or not (op_match or failure_match or hardware_match)):
        return None
    if not (ops or failure) and not role_match:
        return None

    score = 0
    if is_online_lesson:
        score += 60
    if role_match:
        score += 100
    if failure_match:
        score += 40
    if op_match:
        score += 30
    if op_match and _path_matches_ops(doc, ops):
        score += 20
    if hardware_match:
        score += 50
    if metadata.get("kind") == "skill":
        score += 10
    if metadata.get("status") == "external_reference":
        score += 5
    return score


def _clip_text(text, char_budget):
    if len(text) <= char_budget:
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
    """Select external skill snippets for static teacher context."""
    hardware = str(arch or "").strip()
    query_ops = ",".join(_as_list(op_signature))
    query = f"kernelbook phase={phase} ops={query_ops} failure={failure or ''} hardware={hardware}"
    if limit <= 0 or char_budget <= 0:
        return {"snippets": [], "external_skill_refs": [], "lesson_refs": [], "tool_queries": []}

    roots = [
        (Path(kernelbook_root) / "online_lessons", "online_lessons"),
        (Path(kernelbook_root) / "external_refs", "external_refs"),
    ]
    ops = _normalized_ops(op_signature)
    scored = []
    for root, prefix in roots:
        for doc in iter_documents(root):
            score = _score_doc(doc, phase, ops, failure, hardware)
            if score is not None:
                doc = dict(doc)
                doc["path"] = f"{prefix}/{doc['path']}"
                scored.append((score, doc["path"], doc))
    scored.sort(key=lambda item: (-item[0], item[1]))

    snippets = []
    refs = []
    lesson_refs = []
    reason = f"phase={phase} failure={failure or 'none'}"
    for score, path, doc in scored[:limit]:
        metadata = doc.get("metadata") or {}
        snippets.append(
            {
                "path": path,
                "kernelbook_path": path,
                "score": score,
                "text": _clip_text(doc["text"], char_budget),
            }
        )
        refs.append(
            {
                "source_name": metadata.get("source_name"),
                "source_commit": metadata.get("source_commit"),
                "source_path": metadata.get("source_path"),
                "kernelbook_path": path,
                "query": query,
                "reason": reason,
                "status": metadata.get("status"),
            }
        )
        if metadata.get("status") == "online_lesson":
            lesson_refs.append(refs[-1])

    return {
        "snippets": snippets,
        "external_skill_refs": refs,
        "lesson_refs": lesson_refs,
        "tool_queries": [query],
    }
