"""Command line of the Phase 7 final-holdout layer.

``python -m healthcare_cost.final_holdout.run <command>``.

``execute`` is the Phase 7B command.  It refuses unless the final protocol is FROZEN, the
whole guard chain verifies, and a separate human-completed, active, single-use
authorization naming the exact protocol digest, archive digest and executor identity
exists (:mod:`guard`).  Phase 7A never runs it: no authorization file exists.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from healthcare_cost.final_holdout import spec


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_real_context(root: Path, auth: Any, *, run_name: str = "final_run") -> Any:
    """Executor context for the real run (only reachable with a verified authorization)."""
    from healthcare_cost.data import price_index
    from healthcare_cost.data.ingest import Schema
    from healthcare_cost.data.layout import parse_reserved_codes, parse_sas_layout
    from healthcare_cost.final_holdout import executor, protocol
    from healthcare_cost.modeling import loader, runner

    proto = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    manifest = json.loads((root / spec.MANIFEST_PATH).read_text("utf-8"))
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    prices = price_index.load_index(
        json.loads((root / "configs/price_index.json").read_text("utf-8"))
    )
    meta = registry["panels"][spec.HOLDOUT_SOURCE]
    layout_path = root / spec.HOLDOUT_ARCHIVE["layout_file"]
    layout_text = layout_path.read_text(encoding="latin-1")
    import hashlib

    if (
        hashlib.sha256(layout_path.read_bytes()).hexdigest()
        != spec.HOLDOUT_ARCHIVE["layout_file_sha256"]
    ):
        raise executor.ExecutionError(
            "documented layout differs from its pinned digest"
        )
    schema = Schema.from_layout(
        parse_sas_layout(layout_text),
        documented_record_length=meta["documented_record_length"],
        documented_variable_count=meta["documented_variable_count"],
    )
    data, _ver = loader.load_verified(root)
    cols = {
        p: tuple(runner.policy_columns(registry, p)) for p in spec.FEATURE_POLICY_COUNTS
    }
    expect = auth.document.get("structural_expectations", {})
    structural = {
        k: v
        for k, v in expect.items()
        if k.startswith("documented_") and v != "REQUIRED_FROM_HUMAN_REVIEWER"
    }
    return executor.ExecutionContext(
        root=root,
        run_dir=root / spec.RUNS_DIR / run_name,
        auth=auth,
        protocol_digest=proto["integrity"]["protocol_digest_sha256"],
        executor_digest=protocol.executor_modules_digest(root)[0],
        manifest_digest=manifest["integrity"]["manifest_digest_sha256"],
        archive_path=root / spec.HOLDOUT_ARCHIVE["path"],
        extract=executor.standard_extract(
            root / spec.HOLDOUT_ARCHIVE["extract_destination"]
        ),
        open_records=executor.standard_open(schema),
        dev=data,
        dev_digest=manifest["development_dataset"]["digest_sha256"],
        registry=registry,
        prices=prices,
        schema=schema,
        reserved=parse_reserved_codes(layout_text),
        columns_by_policy=cols,
        manifest=manifest,
        structural=structural,
    )


def cmd_execute(root: Path, kind: str) -> int:
    from healthcare_cost.final_holdout import executor, guard, protocol

    auth = guard.require_final_authorization(
        root, executor_digest=protocol.executor_modules_digest(root)[0]
    )
    ctx = build_real_context(root, auth)
    out = executor.execute(ctx, kind=kind)
    print(json.dumps(out, sort_keys=True))
    return 0


def cmd_template(root: Path, write: bool) -> int:
    from healthcare_cost.final_holdout import guard, protocol

    doc = protocol.build_authorization_template(root)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    if write:
        path = root / spec.AUTH_TEMPLATE_PATH
        _write(path, text)
    print(doc["integrity"]["authorization_digest_sha256"])
    assert doc["active"] is False and guard.PLACEHOLDER in text
    return 0


def cmd_preflight(root: Path, write: bool, pytest_summary: str | None) -> int:
    from healthcare_cost.final_holdout import preflight

    rec = preflight.run_preflight(root, pytest_summary=pytest_summary)
    text = preflight.dumps(rec)
    if write:
        _write(root / spec.PREFLIGHT_PATH, text)
    print(text)
    return 0 if rec["ok"] else 1


def cmd_manifest(root: Path, write: bool) -> int:
    """Reconstruct the final procedures on development data and write the manifest."""
    import numpy as np
    import pandas as pd

    from healthcare_cost.final_holdout import artifacts, fit
    from healthcare_cost.modeling import loader, runner

    data, _ = loader.load_verified(root)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    cols = {
        p: tuple(runner.policy_columns(registry, p)) for p in spec.FEATURE_POLICY_COUNTS
    }
    empty = pd.DataFrame({c: np.zeros(0) for c in data.features.columns})
    emptyc = pd.DataFrame(
        {c: np.zeros(0, dtype=np.int64) for c in data.features.columns}
    )
    comb, n_dev = fit.build_combined(
        data,
        empty,
        emptyc,
        household=[],
        psu_cell=[],
        weight=np.zeros(0),
        y_prev=np.zeros(0),
        label=spec.HOLDOUT_SOURCE,
    )
    preds = fit.fit_and_predict(comb, n_dev, cols)
    ver = fit.verify_against_accepted(preds, root)
    doc = artifacts.build_manifest(root, data, cols, preds, ver)
    if write:
        _write(
            root / spec.MANIFEST_PATH,
            json.dumps(doc, indent=2, sort_keys=True, default=float) + "\n",
        )
    print(
        doc["integrity"]["manifest_digest_sha256"], ver["all_match"], ver["n_compared"]
    )
    return 0 if ver["all_match"] else 1


def cmd_synthetic(root: Path, write: bool) -> int:
    from healthcare_cost.final_holdout import synthetic_validation

    rep = synthetic_validation.run(root)
    text = json.dumps(rep, indent=1, sort_keys=True, default=float) + "\n"
    if write:
        _write(root / spec.SYNTHETIC_REPORT_PATH, text)
    print(json.dumps({"passed": rep["passed"], "n_checks": len(rep["checks"])}))
    return 0 if rep["passed"] else 1


def cmd_status(root: Path) -> int:
    """Lifecycle state from the receipts only (reads no record)."""
    from healthcare_cost.final_holdout import receipts

    led = receipts.Ledger(root / spec.RUNS_DIR / "final_run")
    print(
        json.dumps(
            {
                "state": led.state(),
                "n_receipts": len(led.receipts()),
                "problems": led.verify(),
                "first_access_recorded": led.first_access_recorded(),
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_deny_check(root: Path) -> int:
    from healthcare_cost.final_holdout import guard

    print(guard.deny_without_authorization(root))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("execute")
    e.add_argument(
        "--kind",
        default="start",
        choices=(
            "start",
            "resume",
            "deterministic_verification_rerun",
            "report_regeneration",
        ),
    )
    t = sub.add_parser("template")
    t.add_argument("--write", action="store_true")
    sub.add_parser("status")
    sub.add_parser("deny-check")
    pf = sub.add_parser("preflight")
    pf.add_argument("--write", action="store_true")
    pf.add_argument("--pytest-summary", default=None)
    sub.add_parser("manifest").add_argument("--write", action="store_true")
    sub.add_parser("synthetic").add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "execute":
        return cmd_execute(args.root, args.kind)
    if args.command == "template":
        return cmd_template(args.root, args.write)
    if args.command == "status":
        return cmd_status(args.root)
    if args.command == "preflight":
        return cmd_preflight(args.root, args.write, args.pytest_summary)
    if args.command == "manifest":
        return cmd_manifest(args.root, args.write)
    if args.command == "synthetic":
        return cmd_synthetic(args.root, args.write)
    return cmd_deny_check(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
