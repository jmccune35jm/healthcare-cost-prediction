"""Phase 5D computation of the aggregate result document (executor layer).

``compute`` reads the verified Phase 5 unit artifacts (git-ignored), evaluates every
scenario with :mod:`healthcare_cost.uncertainty.evaluate` and returns a JSON-safe
aggregate tree.  It fits nothing, reads only the development table through the verified
loader and writes nothing but the returned document (the caller writes it).  Markdown,
figures and the notebook are rendered from the saved JSON by
:mod:`healthcare_cost.uncertainty.render`.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from typing import Any, Final

from healthcare_cost.modeling import develop, loader
from healthcare_cost.modeling import execute as exec4
from healthcare_cost.modeling import protocol as protocol4
from healthcare_cost.uncertainty import evaluate, executor, guard, manifest, spec

REPORT_JSON: Final = "reports/predictive_uncertainty.json"
SCHEMA: Final = 1


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=root, capture_output=True, check=True)
    return out.stdout.decode().strip()


def _versions() -> dict[str, str]:
    return {lib: metadata.version(lib) for lib in protocol4.LIBRARIES}


def _read(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text("utf-8"))


def provenance(root: Path, run_id: str, data: Any, verification: Any) -> dict[str, Any]:
    proto = _read(root, spec.PROTOCOL_PATH)
    auth = _read(root, spec.AUTHORIZATION_PATH)
    base = executor.run_directory(root, run_id)
    chain = manifest.verify_chain(base)
    chain["chain_length"] = chain.pop("n_records")
    return {
        "protocol_id": proto["protocol_id"],
        "protocol_digest_sha256": proto["integrity"]["protocol_digest_sha256"],
        "protocol_tag": spec.TAG,
        "protocol_tag_commit": _git(root, "rev-list", "-n", "1", spec.TAG),
        "authorization_digest_sha256": auth["integrity"]["authorization_digest_sha256"],
        "procedure_code_digest_sha256": proto["code_reference"][
            "procedure_code_digest_sha256"
        ],
        "dataset_digest_sha256": data.digest(),
        "run_id": run_id,
        "manifest_chain": chain,
        "data_verification": verification,
        "software_versions": _versions(),
        "workers": spec.MAX_WORKERS,
        "threads": spec.MAX_THREADS,
        "seeds": {"model": spec.MODEL_SEED5, "bootstrap": spec.BOOTSTRAP_SEED},
    }


def _execution_accounting(root: Path, run_id: str) -> dict[str, Any]:
    base = executor.run_directory(root, run_id)
    log = []
    for p in sorted((base / manifest.MANIFEST_DIR).glob("record_*.json")):
        body = json.loads(p.read_bytes())
        payload = dict(body["payload"])
        if "n_jobs" in payload:
            payload["workers"] = payload.pop("n_jobs")
        log.append(
            {
                "sequence": body["sequence"],
                "kind": body["kind"],
                "invocation": body["invocation_id"][:8],
                "payload": payload,
            }
        )
    return {"invocation_log": log}


def phase5a_summary(root: Path) -> dict[str, Any]:
    """Aggregate pieces of the committed Phase 5A records that the report restates."""
    pre = _read(root, "reports/phase5_preflight.json")
    rec = _read(root, "reports/phase4b_engineering_reconciliation.json")
    ols = _read(root, "reports/ols_stability_diagnostics.json")
    cls = ols["classification"]
    vr = ols["ols_versus_ridge"]
    return {
        "preflight": {
            "full_suite_before_phase5": pre["pytest_full_suite"],
            "phase4_units_verified": pre["phase4_artifacts"]["units_verified"],
            "phase4_unit_count_note": pre["phase4_artifacts"]["count_note"],
            "all_verifiers_ok": all(pre["verifiers"].values()),
            "holdout_probes": pre["data_preflight"]["holdout"]["access_probes"],
        },
        "reconciliation": {
            "total_estimator_fits_reconstructed": rec[
                "total_estimator_fits_from_unit_records"
            ],
            "total_compute_seconds_reconstructed": rec[
                "total_compute_seconds_from_unit_records"
            ],
            "unavailable": [u["item"] for u in rec["unavailable"]],
            "panel26_to_panel27_denominator": {
                k: rec["panel26_to_panel27_denominator"][k]
                for k in (
                    "numerator_rmse_temporal",
                    "denominator_rmse_primary_cv_restricted_to_later_panel",
                    "relative_degradation",
                    "reported_degradation_confirmed",
                )
            },
        },
        "ols_stability": {
            "verdict": cls["verdict"],
            "ill_conditioned": cls["ill_conditioned"],
            "substantive_defect_established": cls["substantive_defect_established"],
            "reproduces_stored_phase4_predictions_every_fold": cls[
                "reproduces_stored_phase4_predictions_every_fold"
            ],
            "max_solver_discrepancy_over_frozen_rmse": cls[
                "max_solver_discrepancy_over_frozen_rmse"
            ],
            "smallest_column_tolerance_1_over_vif_over_folds": cls[
                "smallest_column_tolerance_1_over_vif_over_folds"
            ],
            "equivalent_representation_rms_difference_over_sd_y": {
                k: v["rms_difference_over_sd_y"]
                for k, v in ols["equivalent_representations"].items()
            },
            "design_variant_relative_rmse_difference": {
                k: v["relative_rmse_difference_vs_frozen_ols"]
                for k, v in ols["design_variants"].items()
            },
            "coefficient_stability": {
                f: {
                    k: ols["coefficient_stability"][f][k]
                    for k in (
                        "median_coefficient_of_variation_across_folds",
                        "share_of_columns_with_constant_sign",
                        "mean_pairwise_fold_correlation",
                    )
                }
                for f in ("ols", "ridge")
            },
            "fold_model_prediction_sd_dollars": {
                f: {
                    k: ols["prediction_stability_across_fold_models"][f][k]
                    for k in ("mean_abs", "p50_abs", "p90_abs", "p99_abs")
                }
                for f in ("ols", "ridge")
            },
            "ols_oof": vr["ols_oof"],
            "ridge_oof": vr["ridge_oof"],
            "spearman_ols_ridge": vr["spearman_ols_ridge"],
            "top_5pct_set_overlap_share": vr["top_5pct_set_overlap_share"],
            "perturbation_rms_change_over_sd_y": {
                pert: {m: v["rms_change_over_sd_y"] for m, v in models.items()}
                for pert, models in ols["input_perturbations"]["results"].items()
            },
        },
    }


def compute(root: Path, run_id: str = spec.DEFAULT_RUN_ID) -> dict[str, Any]:
    guard.require_authorization(root)
    registry = _read(root, "configs/variable_registry.json")
    data, verification = loader.load_verified(root)
    base = executor.run_directory(root, run_id)
    inputs = executor.frozen_inputs(root)
    plan4 = {s["name"]: s for s in exec4.scenario_plan(None)}
    doc: dict[str, Any] = {
        "document": "predictive_uncertainty",
        "schema_version": SCHEMA,
        "status": "development-only aggregate results; HC-257 sealed; no holdout evaluation",
        "provenance": provenance(root, run_id, data, verification),
        "phase5a": phase5a_summary(root),
        "execution": _execution_accounting(root, run_id),
        "scenarios": {},
        "weighted_descriptive": None,
        "full_development": None,
    }
    for name in spec.SCENARIO_ORDER:
        store, view, _columns, _units4 = executor.open_scenario(
            root, data, registry, name, base, inputs, plan4
        )
        units = evaluate.load_units(store, view, name)
        if name == "full_development":
            doc["full_development"] = evaluate.full_development_summary(view, units)
            doc["scenarios"][name] = {
                "units": {
                    "units_total": sum(len(v) for v in units.values()),
                    "units_failed": sum(
                        u.failed for v in units.values() for u in v.values()
                    ),
                    "model_fits": sum(
                        u.n_model_fits for v in units.values() for u in v.values()
                    ),
                    "compute_seconds": round(
                        sum(u.seconds for v in units.values() for u in v.values()), 1
                    ),
                }
            }
            continue
        col = evaluate.collect(view, name, units)
        audit = view.audit
        names = tuple(audit.columns) if audit is not None else ()

        def audit_groups(var: str, view: Any = view, col: Any = col) -> dict[str, Any]:
            return {g: m[col.rows] for g, m in develop._audit_groups(view, var).items()}

        res = evaluate.evaluate_scenario(
            col, view, audit_groups=audit_groups, audit_variables=names
        )
        doc["scenarios"][name] = res
        if name == "primary":
            doc["weighted_descriptive"] = evaluate.weighted_descriptive(col)
    rerun = root / "reports" / "phase5_independent_rerun.json"
    if rerun.exists():
        rr = json.loads(rerun.read_text(encoding="ascii"))
        doc["reproducibility"] = {
            "independent_rerun_units_refit": len(rr["units"]),
            "independent_rerun_all_within_tolerance": rr["all_within_tolerance"],
            "independent_rerun_max_relative_difference": max(
                u["max_relative_difference"] for u in rr["units"]
            ),
            "tolerance_same_machine_relative": rr["tolerance_relative_same_machine"],
            "tolerance_cross_platform_relative": 1e-6,
            "note": (
                "independent from-scratch refit of a predeclared subset; "
                "distinct from regeneration of reports from stored artifacts"
            ),
        }
    return doc


def write_json(root: Path, doc: Mapping[str, Any]) -> Path:
    path = root / REPORT_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(doc, indent=1, sort_keys=True, default=float) + "\n",
        encoding="ascii",
    )
    return path
