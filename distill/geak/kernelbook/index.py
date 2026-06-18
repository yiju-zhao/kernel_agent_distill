import json
from pathlib import Path


TEXT_SUFFIXES = {".md", ".py", ".txt"}


def iter_documents(root):
    root = Path(root)
    if not root.exists():
        return

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue

        metadata = {}
        metadata_path = path.with_suffix(path.suffix + ".json")
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())

        yield {
            "path": path.relative_to(root).as_posix(),
            "text": path.read_text(),
            "metadata": metadata,
        }


def _metadata_matches(metadata, key, expected):
    if expected is None:
        return True

    value = metadata.get(key)
    if isinstance(value, list):
        return expected in value
    return value == expected


def retrieve(root, op=None, failure=None, backend=None, status=None, limit=3):
    hits = []
    filters = (
        ("ops", op),
        ("failures", failure),
        ("backend", backend),
        ("status", status),
    )
    for doc in iter_documents(root):
        metadata = doc["metadata"]
        if all(_metadata_matches(metadata, key, expected) for key, expected in filters):
            hits.append(doc)
            if len(hits) >= limit:
                break
    return hits


def search(root, query, limit=10):
    terms = query.lower().split()
    hits = []
    for doc in iter_documents(root):
        haystack = f"{doc['path']}\n{doc['text']}".lower()
        if all(term in haystack for term in terms):
            hits.append(doc)
            if len(hits) >= limit:
                break
    return hits
