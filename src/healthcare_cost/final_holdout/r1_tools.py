"""Phase 7B-R1 preparation tools (synthetic and development data only).

``python -m healthcare_cost.final_holdout.r1_tools <command> [--write]``

Commands: ``evidence``, ``supplement``, ``reproduction``, ``invariance``.  None of them
opens, parses, inspects or summarizes HC-257.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from healthcare_cost.final_holdout import (
    fit,
    r1_evidence,
    r1_executor,
    r1_fingerprint,
    r1_manifest,
    r1_protocol,
    r1_study,
    r1_validation,
    spec,
)


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n"


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _dev(root: Path) -> tuple[Any, dict[str, tuple[str, ...]]]:
    from healthcare_cost.modeling import loader, runner

    data, _ = loader.load_verified(root)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    cols = {
        p: tuple(runner.policy_columns(registry, p)) for p in spec.FEATURE_POLICY_COUNTS
    }
    return data, cols


def cmd_evidence(root: Path, write: bool, error_log: Path) -> int:
    commits = {
        "phase7a_checkpoint": subprocess.run(
            ["git", "rev-parse", "fb2882f"], cwd=root, capture_output=True, text=True
        ).stdout.strip(),
        "phase7b_authorization_checkpoint": subprocess.run(
            ["git", "rev-parse", "59698f9"], cwd=root, capture_output=True, text=True
        ).stdout.strip(),
    }
    doc = r1_evidence.build_evidence(
        root,
        error_log_text=error_log.read_text("utf-8"),
        checkpoint_commits=commits,
    )
    text = _dump(doc)
    if write:
        _write(root, r1_evidence.EVIDENCE_PATH, text)
    print(json.dumps({k: doc[k] for k in ("checkpoints",)}, sort_keys=True))
    return 0


def cmd_supplement(root: Path, write: bool) -> int:
    data, cols = _dev(root)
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
    doc = r1_manifest.build_supplement(root, comb, n_dev, cols, preds)
    if write:
        _write(root, r1_manifest.SUPPLEMENT_PATH, _dump(doc))
    print(doc["integrity"]["supplement_digest_sha256"])
    return 0


def cmd_reproduction(root: Path, write: bool) -> int:
    data, cols = _dev(root)
    doc = {
        "document": "phase7b_r1_reproduction",
        "schema_version": 1,
        "field_classification": dict(r1_fingerprint.FIELD_CLASSES),
        "synthetic": r1_study.synthetic_reproduction(root),
        "development": r1_study.development_reproduction(data, cols),
        "data_scope": "synthetic records and development panels HC-244 and HC-252 only",
    }
    if write:
        _write(root, r1_study.REPRODUCTION_PATH, _dump(doc))
    print(json.dumps({"synthetic": doc["synthetic"]["conclusion"]}, sort_keys=True))
    print(json.dumps({"development": doc["development"]["conclusion"]}, sort_keys=True))
    return 0


def cmd_invariance(root: Path, write: bool) -> int:
    data, cols = _dev(root)
    doc = {
        "document": "phase7b_r1_invariance",
        "schema_version": 1,
        "development": r1_study.development_invariance(data, cols),
        "data_scope": "development panels HC-244 and HC-252 only",
    }
    if write:
        _write(root, r1_study.INVARIANCE_PATH, _dump(doc))
    for k, d in doc["development"]["directions"].items():
        for v, r in d["variants"].items():
            print(
                k,
                v,
                r["development_part_arrays_bitwise_equal"],
                r[
                    "evaluation_rows_arrays_bitwise_equal_to_all_rows_variant_after_reorder"
                ],
            )
    return 0


def cmd_synthetic(root: Path, write: bool) -> int:
    rep = r1_validation.run(root)
    if write:
        _write(root, r1_validation.REPORT_PATH, _dump(rep))
    print(json.dumps({"passed": rep["passed"], "n_checks": len(rep["checks"])}))
    for c in rep["checks"]:
        if not c["passed"]:
            print("FAILED", c["name"], c["detail"])
    return 0 if rep["passed"] else 1


def cmd_protocol(root: Path, write: bool) -> int:
    doc = r1_protocol.build_recovery_protocol(root)
    if write:
        _write(root, r1_executor.RECOVERY_PROTOCOL_PATH, _dump(doc))
        _write(root, r1_protocol.RECOVERY_DOC_PATH, r1_protocol.render_doc(doc))
    print(doc["integrity"]["protocol_digest_sha256"])
    return 0


def cmd_template(root: Path, write: bool) -> int:
    doc = r1_protocol.build_recovery_template(root)
    text = _dump(doc)
    assert doc["active"] is False and r1_protocol.PLACEHOLDER in text
    if write:
        _write(root, r1_executor.RECOVERY_TEMPLATE_PATH, text)
    print(doc["integrity"]["authorization_digest_sha256"])
    return 0


def cmd_freeze(
    root: Path, digest: str, approved_by: str, approved_on: str, statement: str
) -> int:
    """Record a human reviewer's approval of the exact recovery protocol digest."""
    doc = r1_protocol.freeze_recovery_protocol(
        root,
        approved_digest=digest,
        approved_by=approved_by,
        approved_on=approved_on,
        statement=statement,
    )
    _write(root, r1_executor.RECOVERY_PROTOCOL_PATH, _dump(doc))
    _write(root, r1_protocol.RECOVERY_DOC_PATH, r1_protocol.render_doc(doc))
    print(doc["integrity"]["protocol_digest_sha256"], doc["status"])
    return 0


def cmd_authorize(
    root: Path, approved_by: str, approved_on: str, statement: str, operator: str
) -> int:
    """Complete the replacement authorization from the frozen protocol's template."""
    from healthcare_cost.final_holdout import receipts

    ledger = receipts.Ledger(root / spec.RUNS_DIR / "final_run")
    doc = r1_protocol.complete_recovery_authorization(
        root,
        ledger,
        approved_by=approved_by,
        approved_on=approved_on,
        statement=statement,
        operator_identity=operator,
    )
    _write(root, r1_executor.RECOVERY_AUTH_PATH, _dump(doc))
    print(doc["integrity"]["authorization_digest_sha256"])
    return 0


def cmd_verify(root: Path) -> int:
    from healthcare_cost.final_holdout import receipts

    problems = r1_protocol.verify_recovery_protocol(
        root
    ) + r1_manifest.verify_supplement(root)
    problems += r1_protocol.authorization_problems(
        root, receipts.Ledger(root / spec.RUNS_DIR / "final_run")
    )
    print(json.dumps({"problems": problems}, sort_keys=True))
    return 0 if not problems else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("evidence")
    e.add_argument("--write", action="store_true")
    e.add_argument("--error-log", type=Path, required=True)
    sub.add_parser("verify")
    au = sub.add_parser("authorize")
    for flag in ("approved-by", "approved-on", "statement", "operator"):
        au.add_argument(f"--{flag}", required=True)
    fz = sub.add_parser("freeze")
    for flag in ("digest", "approved-by", "approved-on", "statement"):
        fz.add_argument(f"--{flag}", required=True)
    for name in (
        "supplement",
        "reproduction",
        "invariance",
        "synthetic",
        "protocol",
        "template",
    ):
        sub.add_parser(name).add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "evidence":
        return cmd_evidence(args.root, args.write, args.error_log)
    if args.command == "supplement":
        return cmd_supplement(args.root, args.write)
    if args.command == "reproduction":
        return cmd_reproduction(args.root, args.write)
    if args.command == "synthetic":
        return cmd_synthetic(args.root, args.write)
    if args.command == "protocol":
        return cmd_protocol(args.root, args.write)
    if args.command == "template":
        return cmd_template(args.root, args.write)
    if args.command == "authorize":
        return cmd_authorize(
            args.root,
            args.approved_by,
            args.approved_on,
            args.statement,
            args.operator,
        )
    if args.command == "freeze":
        return cmd_freeze(
            args.root,
            args.digest,
            args.approved_by,
            args.approved_on,
            args.statement,
        )
    if args.command == "verify":
        return cmd_verify(args.root)
    return cmd_invariance(args.root, args.write)


if __name__ == "__main__":
    raise SystemExit(main())
