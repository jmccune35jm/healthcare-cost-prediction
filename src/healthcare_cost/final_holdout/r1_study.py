"""Phase 7B-R1: reproduction and invariance studies (synthetic and development data only).

* synthetic: development and evaluation sets with different category support;
* development: HC-244 and HC-252 as *separate* train and evaluation populations (the
  development panels are authorized development data; HC-257 is never touched here).

Every population is a development or synthetic table already in memory; the extracted
holdout file is not read.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from healthcare_cost.final_holdout import (
    fit,
    pipeline_fixtures,
    r1_fingerprint,
    r1_synthetic,
    spec,
    synthetic,
)
from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.data import ModelData

REPRODUCTION_PATH: Final = "reports/phase7b_r1_reproduction.json"
INVARIANCE_PATH: Final = "reports/phase7b_r1_invariance.json"
SEED: Final = 20261206


def subset(data: ModelData, mask: np.ndarray) -> ModelData:
    """Row subset of a development table (same columns and kinds)."""
    idx = np.flatnonzero(mask)
    kw: dict[str, Any] = {}
    for f in fields(data):
        v = getattr(data, f.name)
        if isinstance(v, pd.DataFrame):
            kw[f.name] = v.iloc[idx].reset_index(drop=True)
        elif isinstance(v, np.ndarray):
            kw[f.name] = v[idx]
        else:
            kw[f.name] = v
    return replace(data, **kw)


def _role_kind(role: str) -> str:
    return m4.PREPROCESSING_KIND[spec.PROCEDURES[role]["family"]]


def _fp_set(
    data: ModelData,
    cols: Mapping[str, Sequence[str]],
    train: np.ndarray,
    evaluation: np.ndarray,
) -> dict[str, dict[str, Any]]:
    return {
        role: r1_fingerprint.role_fingerprint(
            data, cols[p["policy"]], _role_kind(role), train, evaluation
        )
        for role, p in sorted(spec.PROCEDURES.items())
    }


def _summ(base: Mapping[str, Any], other: Mapping[str, Any]) -> dict[str, Any]:
    cmp = r1_synthetic.comparison(base, other)
    return {
        "per_role": cmp,
        "original_fingerprint_changed_roles": sorted(
            r for r, c in cmp.items() if c["original_fingerprint_changed"]
        ),
        "fitted_state_fingerprint_changed_roles": sorted(
            r for r, c in cmp.items() if c["fitted_state_fingerprint_changed"]
        ),
        "training_metadata_changed_roles": sorted(
            r for r, c in cmp.items() if c["training_metadata_changed"]
        ),
        "diagnostics": {r: other[r]["evaluation_diagnostics"] for r in sorted(other)},
    }


# --------------------------------------------------------------------- synthetic
def synthetic_reproduction(root: Path) -> dict[str, Any]:
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    prices = json.loads((root / "configs/price_index.json").read_text("utf-8"))
    world = synthetic.make_world(registry, prices)
    cols = pipeline_fixtures.policy_columns(registry)
    recs = world.hold_records
    fields_ = r1_synthetic.nominal_source_fields(world, cols["primary"])
    populations: dict[str, list[Any]] = {"clean_holdout_like": list(recs)}
    mod = list(recs)
    for i, (_c, src) in enumerate(fields_[:3]):
        rows = list(range(i, len(recs), 97))
        mod = r1_synthetic.with_nominal_level(mod, world.schema, src, rows, 9)
    populations["unseen_nominal_levels"] = mod
    populations["unseen_levels_reversed_order"] = list(reversed(mod))
    populations["unseen_levels_first_half"] = mod[: len(mod) // 2]
    rng = np.random.default_rng(SEED)
    populations["unseen_levels_shuffled"] = [mod[i] for i in rng.permutation(len(mod))]
    studies = {
        k: r1_synthetic.role_study(*r1_synthetic.combined_for(world, v), cols)
        for k, v in populations.items()
    }
    base = studies["clean_holdout_like"]
    out: dict[str, Any] = {
        "n_development_persons": world.dev.n,
        "n_holdout_like_records": {k: len(v) for k, v in populations.items()},
        "nominal_fields_modified": [c for c, _ in fields_[:3]],
        "unseen_level_value": 9,
        "comparisons_against_clean_population": {
            k: _summ(base, v) for k, v in studies.items() if k != "clean_holdout_like"
        },
    }
    shuffled = studies["unseen_levels_shuffled"]
    out["row_ordering"] = {
        "reversed_equals_original_order": studies["unseen_levels_reversed_order"]
        == studies["unseen_nominal_levels"],
        "shuffled_equals_original_order": shuffled == studies["unseen_nominal_levels"],
    }
    out["conclusion"] = {
        "original_fingerprint_depends_on_evaluation_rows": bool(
            out["comparisons_against_clean_population"]["unseen_nominal_levels"][
                "original_fingerprint_changed_roles"
            ]
        ),
        "fitted_state_fingerprint_independent_of_evaluation_rows": all(
            not c["fitted_state_fingerprint_changed_roles"]
            for c in out["comparisons_against_clean_population"].values()
        ),
        "training_metadata_independent_of_evaluation_rows": all(
            not c["training_metadata_changed_roles"]
            for c in out["comparisons_against_clean_population"].values()
        ),
    }
    return out


# ------------------------------------------------------------------ development
def _panel_masks(data: ModelData) -> dict[str, np.ndarray]:
    return {p: data.panel == p for p in ("HC-244", "HC-252")}


def development_reproduction(
    data: ModelData, cols: Mapping[str, Sequence[str]]
) -> dict[str, Any]:
    masks = _panel_masks(data)
    rng = np.random.default_rng(SEED)
    out: dict[str, Any] = {"directions": {}}
    for train_p, other_p in (("HC-244", "HC-252"), ("HC-252", "HC-244")):
        train = np.flatnonzero(masks[train_p])
        other = np.flatnonzero(masks[other_p])
        evals = {
            "train_only": train,
            "train_plus_other": np.concatenate([train, other]),
            "train_plus_other_reversed": np.concatenate([train, other[::-1]]),
            "train_plus_other_shuffled": np.concatenate(
                [train, rng.permutation(other)]
            ),
            "train_plus_half_other": np.concatenate([train, other[: other.size // 2]]),
        }
        studies = {k: _fp_set(data, cols, train, e) for k, e in evals.items()}
        base = studies["train_only"]
        rebuilt = {
            r: r1_fingerprint.reconstruct_legacy_digest(
                v["training_metadata"], v["evaluation_diagnostics"]
            )
            == v["legacy_preprocessing_digest_sha256"]
            for r, v in base.items()
        }
        out["directions"][f"train_{train_p}_evaluate_{other_p}"] = {
            "n_train": int(train.size),
            "n_other": int(other.size),
            "original_digest_reconstructed_from_training_metadata_and_diagnostics": rebuilt,
            "comparisons_against_train_only": {
                k: _summ(base, v) for k, v in studies.items() if k != "train_only"
            },
        }
    comps = [
        c
        for d in out["directions"].values()
        for c in d["comparisons_against_train_only"].values()
    ]
    out["conclusion"] = {
        "original_fingerprint_changed_in_some_population": any(
            c["original_fingerprint_changed_roles"] for c in comps
        ),
        "fitted_state_fingerprint_independent_of_evaluation_rows": all(
            not c["fitted_state_fingerprint_changed_roles"] for c in comps
        ),
        "training_metadata_independent_of_evaluation_rows": all(
            not c["training_metadata_changed_roles"] for c in comps
        ),
    }
    return out


def _sealed_like(preds: fit.FinalPredictions) -> dict[str, np.ndarray]:
    """Full-row arrays (development part first), same keys as the sealed arrays."""
    out: dict[str, np.ndarray] = {}
    for role in sorted(preds.mean):
        out[f"mean/{role}"] = preds.mean[role].pred
    for k in sorted(preds.calibrated.get("arrays", {})):
        out[f"calibrated_ols/{k}"] = preds.calibrated["arrays"][k]
    for cand in sorted(preds.dist_arrays):
        for k in sorted(preds.dist_arrays[cand]):
            if k != "evaluation_rows":
                out[f"{cand}/{k}"] = preds.dist_arrays[cand][k]
    return out


def _combine(
    train_data: ModelData, other: ModelData, order: np.ndarray | None
) -> tuple[ModelData, int]:
    o = np.arange(other.n) if order is None else order
    return fit.build_combined(
        train_data,
        other.features.iloc[o].reset_index(drop=True),
        other.codes.iloc[o].reset_index(drop=True),
        household=other.household[o],
        psu_cell=other.psu_cell[o],
        weight=other.weight[o],
        y_prev=other.y_prev[o],
        label="HC-252" if other.panel[0] == "HC-252" else "HC-244",
    )


def _dev_invariance(
    train_data: ModelData,
    other: ModelData,
    cols: Mapping[str, tuple[str, ...]],
    variants: Mapping[str, np.ndarray | None],
) -> dict[str, Any]:
    results: dict[str, tuple[fit.FinalPredictions, np.ndarray]] = {}
    empty = other.features.iloc[:0]
    for name, order in variants.items():
        if name == "no_evaluation_rows":
            comb, n = fit.build_combined(
                train_data,
                empty,
                other.codes.iloc[:0],
                household=[],
                psu_cell=[],
                weight=np.zeros(0),
                y_prev=np.zeros(0),
                label="HC-252",
            )
            order_used = np.zeros(0, dtype=np.int64)
        else:
            comb, n = _combine(train_data, other, order)
            order_used = np.arange(other.n) if order is None else order
        results[name] = (fit.fit_and_predict(comb, n, cols), order_used)
    base_preds = results["no_evaluation_rows"][0]
    base_rec = fit.fit_records(base_preds)
    base_arr = _sealed_like(base_preds)
    n_dev = base_preds.n_dev
    out: dict[str, Any] = {"n_train": int(n_dev), "variants": {}}
    full_preds, full_order = results["all_evaluation_rows"]
    full_arr = _sealed_like(full_preds)
    for name, (p, order_used) in results.items():
        rec = fit.fit_records(p)
        arr = _sealed_like(p)
        per_role = {}
        for role, r in rec["mean"].items():
            b = base_rec["mean"][role]
            per_role[role] = {
                k: r[k] == b[k]
                for k in (
                    "configuration",
                    "parameter_digest_sha256",
                    "development_prediction_digest_sha256",
                )
            }
            per_role[role]["original_preprocessing_digest_equal"] = (
                r["preprocessing_digest_sha256"] == b["preprocessing_digest_sha256"]
            )
        dev_equal = {k: bool(np.array_equal(arr[k][:n_dev], base_arr[k])) for k in arr}
        # holdout-like rows: compare with the all-rows variant after mapping row order
        hold_equal: dict[str, bool] | None = None
        if name != "no_evaluation_rows" and name != "all_evaluation_rows":
            pos = {int(r): i for i, r in enumerate(full_order)}
            idx = np.asarray([pos[int(r)] for r in order_used])
            hold_equal = {
                k: bool(np.array_equal(arr[k][n_dev:], full_arr[k][n_dev:][idx]))
                for k in arr
            }
        out["variants"][name] = {
            "n_evaluation_rows": int(order_used.size),
            "mean_roles": per_role,
            "calibrated_digest_equal": rec["calibrated_ols"][
                "development_prediction_digest_sha256"
            ]
            == base_rec["calibrated_ols"]["development_prediction_digest_sha256"],
            "distribution_dev_digests_equal": {
                c: rec["distributions"][c]["development_parameter_digests_sha256"]
                == base_rec["distributions"][c]["development_parameter_digests_sha256"]
                for c in rec["distributions"]
            },
            "development_part_arrays_bitwise_equal": all(dev_equal.values()),
            "n_arrays_compared": len(dev_equal),
            "evaluation_rows_arrays_bitwise_equal_to_all_rows_variant_after_reorder": None
            if hold_equal is None
            else all(hold_equal.values()),
        }
    return out


def development_invariance(
    data: ModelData, cols: Mapping[str, tuple[str, ...]]
) -> dict[str, Any]:
    masks = _panel_masks(data)
    rng = np.random.default_rng(SEED)
    out: dict[str, Any] = {"directions": {}}
    for train_p, other_p in (("HC-244", "HC-252"), ("HC-252", "HC-244")):
        tr = subset(data, masks[train_p])
        ot = subset(data, masks[other_p])
        variants: dict[str, np.ndarray | None] = {
            "no_evaluation_rows": None,
            "all_evaluation_rows": None,
        }
        if train_p == "HC-244":
            variants["all_evaluation_rows_reversed"] = np.arange(ot.n)[::-1]
            variants["half_of_the_evaluation_rows"] = np.arange(ot.n // 2)
            variants["all_evaluation_rows_shuffled"] = rng.permutation(ot.n)
        out["directions"][f"train_{train_p}_evaluate_{other_p}"] = _dev_invariance(
            tr, ot, cols, variants
        )
    return out
