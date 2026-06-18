import argparse
import json
from pathlib import Path

from geak.kernelbook.index import retrieve as retrieve_docs
from geak.kernelbook.index import search as search_docs


def _first_line(text):
    return text.splitlines()[0] if text.splitlines() else ""


def _print_hits(hits):
    for hit in hits:
        print(f"{hit['path']}: {_first_line(hit['text'])}")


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
        _print_hits(search_docs(args.root / "traces", args.problem, limit=args.limit))
    elif args.command == "skill":
        if args.skill_command == "show":
            payload = {
                "action": "show",
                "version": args.version,
                "versions": ["kernelbook-mvp"],
                "root": str(args.root),
            }
        elif args.skill_command == "diff":
            payload = {
                "action": "diff",
                "versions": [args.from_version, args.to_version],
                "root": str(args.root),
            }
        else:
            payload = {"action": args.action or "describe", "versions": ["kernelbook-mvp"], "root": str(args.root)}
        print(json.dumps(payload))


if __name__ == "__main__":
    main()
