import argparse
import difflib
import json
from pathlib import Path

from geak.kernelbook.context import build_external_skill_context
from geak.kernelbook.external_skill_ingest import ingest_external_skill_source
from geak.kernelbook.index import retrieve as retrieve_docs
from geak.kernelbook.index import search as search_docs


SKILL_NAME = "triton_ascend"


def _first_line(text):
    return text.splitlines()[0] if text.splitlines() else ""


def _print_hits(hits):
    for hit in hits:
        print(f"{hit['path']}: {_first_line(hit['text'])}")


def _is_strict_pass(row):
    verdict = row.get("verdict") or {}
    return (
        verdict.get("correct") is True
        and verdict.get("ast_compliant") is True
        and verdict.get("decoy_kernel") is False
    )


def _safe_version(version):
    version = str(version)
    path = Path(version)
    if (
        not version
        or path.is_absolute()
        or path.name != version
        or "/" in version
        or "\\" in version
        or version in {".", "..", "..."}
    ):
        raise SystemExit(f"invalid skill version: {version}")
    return version


def _skill_root(root):
    return root / "skills" / SKILL_NAME


def _resolve_skill_version(root, version):
    root = Path(root)
    skill_root = _skill_root(root)
    version = str(version)
    if version == "current":
        current_txt = skill_root / "current.txt"
        current_dir = skill_root / "current"
        if current_txt.exists():
            version = _safe_version(current_txt.read_text().strip())
        elif current_dir.exists():
            if current_dir.is_symlink():
                resolved = current_dir.resolve()
                versions_root = (skill_root / "versions").resolve()
                try:
                    version = resolved.relative_to(versions_root).parts[0]
                except (IndexError, ValueError):
                    version = "current"
                return version, current_dir
            if current_dir.is_dir():
                return "current", current_dir
        else:
            raise SystemExit(f"missing current skill version under {skill_root}")
    version = _safe_version(version)
    version_root = skill_root / "versions" / version
    if not version_root.is_dir():
        raise SystemExit(f"missing skill version: {version_root}")
    return version, version_root


def _iter_version_files(version_root):
    for path in sorted(Path(version_root).rglob("*")):
        if path.is_file():
            yield path.relative_to(version_root).as_posix(), path


def _show_skill(root, version):
    resolved_version, version_root = _resolve_skill_version(root, version)
    printed = False
    for rel, path in _iter_version_files(version_root):
        printed = True
        print(f"### {SKILL_NAME}@{resolved_version}/{rel}")
        text = path.read_text()
        print(text, end="")
        if not text.endswith("\n"):
            print()
    if not printed:
        raise SystemExit(f"skill version has no files: {version_root}")


def _version_file_map(version_root):
    return {
        rel: path.read_text().splitlines(keepends=True)
        for rel, path in _iter_version_files(version_root)
    }


def _diff_skill(root, from_version, to_version):
    from_label, from_root = _resolve_skill_version(root, from_version)
    to_label, to_root = _resolve_skill_version(root, to_version)
    from_files = _version_file_map(from_root)
    to_files = _version_file_map(to_root)
    for rel in sorted(set(from_files) | set(to_files)):
        diff = difflib.unified_diff(
            from_files.get(rel, []),
            to_files.get(rel, []),
            fromfile=f"{from_label}/{rel}",
            tofile=f"{to_label}/{rel}",
        )
        for line in diff:
            print(line, end="")


def _iter_trace_round_files(root):
    seen = set()
    for base in (Path(root), Path(root) / "traces"):
        if not base.exists():
            continue
        direct = base / "rounds.jsonl"
        if direct.is_file() and direct not in seen:
            seen.add(direct)
            yield base.name, direct
        for path in sorted(base.glob("*/rounds.jsonl")):
            if path not in seen:
                seen.add(path)
                yield path.parent.name, path


def _load_rounds(path):
    rows = []
    with Path(path).open() as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid trace JSON in {path}:{line_no}: {exc}") from exc
    return rows


def _problem_name(row):
    return str((row.get("problem") or {}).get("name") or "")


def _matches_problem(row, problem):
    name = _problem_name(row)
    return name == problem or problem in name


def _same_problem(left, right):
    left_name = _problem_name(left)
    return bool(left_name) and left_name == _problem_name(right)


def _line_summary(value):
    if isinstance(value, str):
        return _first_line(value.strip())
    if value:
        return json.dumps(value, sort_keys=True)
    return ""


def _print_trace_fixes(root, problem, limit):
    if limit <= 0:
        return
    printed = 0
    for run_id, rounds_path in _iter_trace_round_files(root):
        rows = _load_rounds(rounds_path)
        for before, after in zip(rows, rows[1:]):
            before_verdict = before.get("verdict") or {}
            if not (_matches_problem(before, problem) or _matches_problem(after, problem)):
                continue
            if not _same_problem(before, after):
                continue
            if before_verdict.get("correct") is not False or not _is_strict_pass(after):
                continue

            after_candidate = after.get("candidate") or {}
            after_summary = after.get("decision_summary") or {}
            failure = before_verdict.get("failure_category") or "unknown_failure"
            print(f"{run_id}: {before.get('trace_id')} -> {after.get('trace_id')} [{failure}]")
            feedback = _line_summary(before.get("feedback_text"))
            if feedback:
                print(f"  feedback: {feedback}")
            fix = _line_summary(after_summary.get("actual_fix") or after_summary)
            if fix:
                print(f"  fix: {fix}")
            kernel_ref = after_candidate.get("kernel_ref")
            if kernel_ref:
                print(f"  fixed_kernel: {kernel_ref}")
            printed += 1
            if printed >= limit:
                return


def main(argv=None):
    parser = argparse.ArgumentParser(description="Search file-backed KernelBook notes.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--limit", type=int, default=10)

    retrieve_parser = subparsers.add_parser("retrieve")
    retrieve_parser.add_argument("--op")
    retrieve_parser.add_argument("--failure")
    retrieve_parser.add_argument("--backend")
    retrieve_parser.add_argument("--status")
    retrieve_parser.add_argument("--limit", type=int, default=3)

    examples_parser = subparsers.add_parser("examples")
    examples_parser.add_argument("--op")
    examples_parser.add_argument("--strict-pass", action="store_true")
    examples_parser.add_argument("--limit", type=int, default=10)

    trace_parser = subparsers.add_parser("trace")
    trace_parser.add_argument("--problem", required=True)
    trace_parser.add_argument("--show-fixes", action="store_true")
    trace_parser.add_argument("--limit", type=int, default=10)

    skill_parser = subparsers.add_parser("skill")
    skill_parser.add_argument("--action")
    skill_subparsers = skill_parser.add_subparsers(dest="skill_command")
    skill_show_parser = skill_subparsers.add_parser("show")
    skill_show_parser.add_argument("--version", default="current")
    skill_diff_parser = skill_subparsers.add_parser("diff")
    skill_diff_parser.add_argument("from_version")
    skill_diff_parser.add_argument("to_version")

    external_parser = subparsers.add_parser("external")
    external_subparsers = external_parser.add_subparsers(dest="external_command", required=True)
    external_ingest_parser = external_subparsers.add_parser("ingest")
    external_ingest_parser.add_argument("--source-root", required=True, type=Path)
    external_ingest_parser.add_argument("--source-name", required=True)
    external_ingest_parser.add_argument("--source-commit", required=True)
    external_ingest_parser.add_argument("--source-url", default="")
    external_ingest_parser.add_argument("--license", default="Apache-2.0")
    external_context_parser = external_subparsers.add_parser("context")
    external_context_parser.add_argument("--op", action="append", default=[])
    external_context_parser.add_argument("--failure")
    external_context_parser.add_argument("--phase", default="generate")
    external_context_parser.add_argument("--limit", type=int, default=3)
    external_context_parser.add_argument("--char-budget", type=int, default=1200)

    args = parser.parse_args(argv)

    if args.command == "search":
        _print_hits(search_docs(args.root, args.query, limit=args.limit))
    elif args.command == "retrieve":
        _print_hits(
            retrieve_docs(
                args.root,
                op=args.op,
                failure=args.failure,
                backend=args.backend,
                status=args.status,
                limit=args.limit,
            )
        )
    elif args.command == "examples":
        status = "strict_pass" if args.strict_pass else None
        _print_hits(retrieve_docs(args.root / "examples", op=args.op, status=status, limit=args.limit))
    elif args.command == "trace":
        if args.show_fixes:
            _print_trace_fixes(args.root, args.problem, args.limit)
        else:
            _print_hits(search_docs(args.root / "traces", args.problem, limit=args.limit))
    elif args.command == "skill":
        if args.skill_command == "show":
            _show_skill(args.root, args.version)
        elif args.skill_command == "diff":
            _diff_skill(args.root, args.from_version, args.to_version)
        else:
            payload = {"action": args.action or "describe", "versions": ["kernelbook-mvp"], "root": str(args.root)}
            print(json.dumps(payload))
    elif args.command == "external":
        if args.external_command == "ingest":
            try:
                manifest = ingest_external_skill_source(
                    args.source_root,
                    args.root,
                    source_name=args.source_name,
                    source_commit=args.source_commit,
                    source_url=args.source_url,
                    license_name=args.license,
                )
            except ValueError as exc:
                raise SystemExit(str(exc))
            print(
                f"source={manifest['source_name']} "
                f"commit={manifest['source_commit']} "
                f"file_count={manifest['file_count']} "
                f"searchable_count={manifest['searchable_count']}"
            )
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


if __name__ == "__main__":
    main()
