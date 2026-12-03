"""Deterministic report-generation entry point (development panels only).

::

    python -m healthcare_cost.analysis.run \\
        --authorize HC-244 --authorize HC-252

reads the two development panels (default-deny; HC-257 is refused), verifies the
locked protocol, builds the aggregate-only report, renders the figures and the
Markdown, and writes ``reports/exploratory_analysis.{json,md}`` and
``reports/figures/*.png``.  With ``--check`` it regenerates the report in memory and
compares it with the committed JSON within a relative tolerance (default ``1e-9``).
Thread counts are bounded at two by default.  No random numbers are used.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import healthcare_cost  # noqa: F401  (applies the two-thread default before NumPy work)
from healthcare_cost.analysis import disclosure, markdown, protocol, report
from healthcare_cost.data import dev_frame
from healthcare_cost.governance import spec_integrity as si

DEFAULT_RTOL: Final = 1e-9
DEFAULT_ATOL: Final = 1e-12
REPORT_JSON: Final = "reports/exploratory_analysis.json"
REPORT_MD: Final = "reports/exploratory_analysis.md"
FIGURES_DIR: Final = "reports/figures"
INTERPRETATION: Final = "reports/exploratory_interpretation.md"
IGNORED_FOR_COMPARISON: Final = ("environment",)


def environment() -> dict[str, str]:
    import matplotlib
    import numpy
    import pandas
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
    }


def provenance(root: Path, authorized: Sequence[str]) -> dict[str, Any]:
    doc = protocol.load_protocol(root)
    code_digest, _ = protocol.analysis_code_digest(root)
    lock = protocol.code_lock_status(root, doc=doc)
    approved = json.loads(
        (root / "configs/amendments/research_spec_v1_amendment_001.json").read_text()
    )
    return {
        "authorized_sources": sorted(authorized),
        "sealed_holdout_opened": False,
        "protocol_digest_sha256": doc["integrity"]["protocol_digest_sha256"],
        "protocol_code_commit": doc["code_reference"]["code_commit"],
        "analysis_code_digest_sha256": code_digest,
        "analysis_code_matches_protocol": lock["matches"],
        "analysis_code_locked_by": lock["locked_by"],
        "protocol_addendum_digest_sha256": (
            (protocol.load_addendum(root) or {})
            .get("integrity", {})
            .get("addendum_digest_sha256")
        ),
        "specification_digest_sha256": si.FROZEN_V1_DIGEST,
        "amendment_digest_sha256": approved["integrity"]["amendment_digest_sha256"],
        "registry_file_sha256": si.file_sha256(root / "configs/variable_registry.json"),
        "price_index_file_sha256": si.file_sha256(root / "configs/price_index.json"),
        "data_manifest_file_sha256": si.file_sha256(
            root / "configs/data_manifest.json"
        ),
        "dependency_lock_file_sha256": si.file_sha256(
            root / "requirements-phase3.lock"
        ),
        "environment": environment(),
    }


def compare_reports(
    a: Any,
    b: Any,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    path: str = "",
) -> list[str]:
    """Differences between two JSON-like reports (numbers within tolerance)."""
    out: list[str] = []
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        for key in sorted(set(a) | set(b)):
            if not path and key in IGNORED_FOR_COMPARISON:
                continue
            sub = f"{path}/{key}"
            if key not in a or key not in b:
                out.append(f"{sub}: present in only one report")
            else:
                out += compare_reports(a[key], b[key], rtol=rtol, atol=atol, path=sub)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                out += compare_reports(x, y, rtol=rtol, atol=atol, path=f"{path}[{i}]")
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        if a != b:
            out.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, int | float) and isinstance(b, int | float):
        if abs(a - b) > atol + rtol * max(abs(a), abs(b)):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def generate(
    root: Path, authorized: Sequence[str]
) -> tuple[dict[str, Any], dict[str, dev_frame.PanelFrame]]:
    problems = protocol.verify_protocol(root, check_code=False)
    if problems:
        raise SystemExit("protocol does not verify: " + "; ".join(problems))
    panels = dev_frame.load_development_panels(
        config_path=root / "configs/data_sources.json",
        registry_path=root / "configs/variable_registry.json",
        price_index_path=root / "configs/price_index.json",
        raw_root=root / "data/raw/meps",
        processed_root=root / "data/processed/meps_dev",
        authorize=authorized,
    )
    registry = json.loads((root / "configs/variable_registry.json").read_text())
    built = report.build_report(panels, registry, provenance(root, authorized))
    return built, panels


def write_outputs(root: Path, built: Mapping[str, Any]) -> list[Path]:
    from healthcare_cost.analysis import figures

    disclosure.require_clean(built)
    json_path = root / REPORT_JSON
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(built, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    paths = figures.render_all(built, root / FIGURES_DIR)
    interp_file = root / INTERPRETATION
    interp = interp_file.read_text(encoding="utf-8") if interp_file.is_file() else None
    (root / REPORT_MD).write_text(
        markdown.render_markdown(built, interp), encoding="utf-8"
    )
    return [json_path, root / REPORT_MD, *paths]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--authorize", action="append", default=[])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate and compare with the committed JSON",
    )
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    args = parser.parse_args(argv)
    authorized = args.authorize or list(dev_frame.DEV_SOURCES)
    started = time.perf_counter()
    try:
        built, _panels = generate(args.root, authorized)
    except dev_frame.DevPipelineError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - started
    if args.check:
        committed = json.loads((args.root / REPORT_JSON).read_text(encoding="utf-8"))
        regenerated = json.loads(json.dumps(built, sort_keys=True, allow_nan=False))
        diffs = compare_reports(committed, regenerated, rtol=args.rtol)
        for d in diffs[:20]:
            print(f"[DIFF] {d}")
        print(
            f"regenerated in {elapsed:.1f}s; {len(diffs)} difference(s) at rtol={args.rtol}"
        )
        return 1 if diffs else 0
    paths = write_outputs(args.root, built)
    print(f"built in {elapsed:.1f}s; wrote {len(paths)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
