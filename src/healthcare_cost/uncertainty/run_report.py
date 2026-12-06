"""Command line of the Phase 5D report: ``compute`` (reads artifacts) and ``render``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from healthcare_cost.analysis import disclosure
from healthcare_cost.uncertainty import render, report, spec


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-id", default=spec.DEFAULT_RUN_ID)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("compute", help="evaluate the stored units and write the JSON")
    sub.add_parser(
        "render", help="regenerate markdown, figures and notebook from the JSON"
    )
    args = parser.parse_args(argv)
    root: Path = args.root
    if args.command == "compute":
        doc = report.compute(root, args.run_id)
        problems = disclosure.audit_report(json.loads(json.dumps(doc, default=float)))
        if problems:
            print("disclosure audit failed:", *problems[:10], sep="\n  ")
            return 2
        print(report.write_json(root, doc))
        return 0
    print(json.dumps(render.render(root), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
