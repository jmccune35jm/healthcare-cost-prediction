"""Out-of-fold evaluation of mean-anchored distributions and of household dependence.

Everything here is pure computation on stored out-of-fold quantities (no fitting).

*Anchoring.* For each family (D1, D2) and each anchor (original OLS, original ridge) the
native and the anchored predictive distribution of every out-of-fold person are
compared on the criteria frozen in ``spec.ANCHOR_CRITERIA``.  Passing all criteria
makes a construction *eligible for human promotion review*; nothing is promoted.

*Dependence.* The randomized probability integral transform of the out-of-fold D2 (and
D1) distributions feeds the household-cluster ICC estimator of ``dependence``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from healthcare_cost.financial_risk import anchoring, dependence, spec
from healthcare_cost.financial_risk.inputs import OutOfFold

INTERVAL_BOUNDS = {
    level: ((1.0 - level) / 2.0, (1.0 + level) / 2.0)
    for level in spec.ANCHOR_INTERVAL_LEVELS
}


def person_metrics(marg: Any, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-person scores/quantities of one predictive distribution."""
    dist = marg.dist
    out: dict[str, np.ndarray] = {
        "crps": np.asarray(dist.crps(y), dtype=np.float64),
        "mean": np.asarray(dist.mean(), dtype=np.float64),
        "p_pos": 1.0 - np.asarray(dist.p0, dtype=np.float64),
    }
    for level, (lo, hi) in INTERVAL_BOUNDS.items():
        out[f"cov_{level:.2f}"] = (
            (y >= dist.quantile(lo)) & (y <= dist.quantile(hi))
        ).astype(np.float64)
    for t in spec.ANCHOR_THRESHOLDS:
        out[f"ee_{int(t)}"] = np.asarray(dist.expected_excess(t), dtype=np.float64)
        out[f"exceed_{int(t)}"] = np.asarray(dist.exceed_prob(t), dtype=np.float64)
    return out


def pooled(
    parts: list[dict[str, np.ndarray]], y: np.ndarray, household: np.ndarray
) -> dict[str, Any]:
    m = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out: dict[str, Any] = {
        "n_persons": int(y.size),
        "mean_crps": float(m["crps"].mean()),
        "rmse_mean": float(math.sqrt(np.mean((y - m["mean"]) ** 2))),
        "mean_predicted_total": float(m["mean"].sum()),
        "observed_total": float(y.sum()),
        "mean_p_positive": float(m["p_pos"].mean()),
        "observed_share_positive": float(np.mean(y > 0)),
        "coverage": {
            f"{lv:.2f}": float(m[f"cov_{lv:.2f}"].mean())
            for lv in spec.ANCHOR_INTERVAL_LEVELS
        },
        "high_cost": {},
        "excess": {},
    }
    for t in spec.ANCHOR_THRESHOLDS:
        key = f"{int(t)}"
        events = float(np.sum(y > t))
        pred = float(m[f"exceed_{key}"].sum())
        obs_ex = float(np.maximum(y - t, 0.0).sum())
        exp_ex = float(m[f"ee_{key}"].sum())
        out["high_cost"][key] = {
            "observed_events": int(events),
            "sum_predicted_probability": pred,
            "observed_over_expected": events / pred if pred > 0 else None,
        }
        out["excess"][key] = {
            "observed_total_excess": obs_ex,
            "expected_total_excess": exp_ex,
            "observed_over_expected": obs_ex / exp_ex if exp_ex > 0 else None,
        }
    return out


def _household_bootstrap_relative_crps(
    native: np.ndarray,
    anchored: np.ndarray,
    household: np.ndarray,
    seed: int,
    draws: int,
) -> dict[str, Any]:
    _, inv = np.unique(household, return_inverse=True)
    k = int(inv.max()) + 1
    sn = np.bincount(inv, weights=native, minlength=k)
    sa = np.bincount(inv, weights=anchored, minlength=k)
    cnt = np.bincount(inv, minlength=k).astype(np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([seed, k]))
    rel = np.empty(draws)
    for d in range(draws):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        rel[d] = float((w * sa).sum() / (w * sn).sum() - 1.0)
    return {
        "relative_crps_change_point": float(sa.sum() / sn.sum() - 1.0),
        "relative_crps_change_interval_95": [
            float(np.percentile(rel, 2.5)),
            float(np.percentile(rel, 97.5)),
        ],
        "bootstrap": f"{draws} household-cluster bootstrap draws",
        "total_persons": float(cnt.sum()),
    }


def assess(native: dict[str, Any], anchored: dict[str, Any]) -> dict[str, Any]:
    c = spec.ANCHOR_CRITERIA
    rel_crps = anchored["mean_crps"] / native["mean_crps"] - 1.0
    cov_n = abs(native["coverage"]["0.90"] - 0.90)
    cov_a = abs(anchored["coverage"]["0.90"] - 0.90)
    zero_gap = abs(anchored["mean_p_positive"] - anchored["observed_share_positive"])
    log_excess: dict[str, dict[str, float | None]] = {}
    ac5 = True
    for t in ("50000", "100000"):
        rn = native["excess"][t]["observed_over_expected"]
        ra = anchored["excess"][t]["observed_over_expected"]
        if rn and ra:
            ln, la = abs(math.log(rn)), abs(math.log(ra))
            log_excess[t] = {"native": ln, "anchored": la}
            ac5 = ac5 and (la - ln <= c["AC5_max_log_increase"])
        else:
            log_excess[t] = {"native": None, "anchored": None}
            ac5 = False
    results = {
        "AC1_crps": {
            "relative_change": rel_crps,
            "passed": rel_crps <= c["AC1_max_relative_increase"],
        },
        "AC2_coverage": {
            "native_abs_error": cov_n,
            "anchored_abs_error": cov_a,
            "passed": cov_a - cov_n <= c["AC2_max_absolute_increase"],
        },
        "AC3_mean_accuracy": {
            "native_rmse": native["rmse_mean"],
            "anchored_rmse": anchored["rmse_mean"],
            "passed": anchored["rmse_mean"] <= native["rmse_mean"],
        },
        "AC4_zero_mass": {
            "absolute_gap": zero_gap,
            "passed": zero_gap <= c["AC4_max_absolute_difference"],
        },
        "AC5_excess": {"abs_log_ratio": log_excess, "passed": ac5},
    }
    passed = all(v["passed"] for v in results.values())
    return {
        "criteria": results,
        "all_passed": passed,
        "outcome": (
            "eligible for human promotion review (not promoted)"
            if passed
            else "retained as a model-risk sensitivity only"
        ),
        "primary_distribution_unchanged": "D2 native remains the primary distribution",
    }


def evaluate_anchoring(oof: OutOfFold, *, bootstrap_draws: int = 200) -> dict[str, Any]:
    """Native versus anchored, every family and anchor, pooled over all outer folds."""
    y = oof.outcomes()
    hh = oof.households()
    result: dict[str, Any] = {
        "evaluation": spec.ANCHOR_CRITERIA["evaluation"],
        "n_persons": oof.n,
        "families": {},
    }
    for fam in ("D1", "D2"):
        key = {"D1": "D1_two_part_gamma", "D2": "D2_two_part_lognormal"}[fam]
        native_parts = [person_metrics(f[key], f["y"]) for f in oof.folds]
        native = pooled(native_parts, y, hh)
        entry: dict[str, Any] = {"native": native, "anchored": {}}
        for anchor_name in ("ols", "ridge"):
            parts, reports = [], []
            for f in oof.folds:
                am, rep = anchoring.anchor(f[key], f[f"target_{anchor_name}"])
                parts.append(person_metrics(am, f["y"]))
                reports.append(rep)
            pooled_a = pooled(parts, y, hh)
            share_zero = float(
                np.average(
                    [
                        r["share_zero_effective_target_point_mass_at_zero"]
                        for r in reports
                    ],
                    weights=[r["n_persons"] for r in reports],
                )
            )
            share_fb = float(
                np.average(
                    [r["share_native_fallback"] for r in reports],
                    weights=[r["n_persons"] for r in reports],
                )
            )
            ass = assess(native, pooled_a)
            crps_n = np.concatenate([p["crps"] for p in native_parts])
            crps_a = np.concatenate([p["crps"] for p in parts])
            entry["anchored"][anchor_name] = {
                "metrics": pooled_a,
                "assessment": ass,
                "relative_crps_uncertainty": _household_bootstrap_relative_crps(
                    crps_n, crps_a, hh, spec.ANCHOR_BOOTSTRAP_SEED, bootstrap_draws
                ),
                "anchoring_report": {
                    "share_zero_effective_target_point_mass_at_zero": share_zero,
                    "share_native_fallback": share_fb,
                    "anchoring_reliable": all(r["anchoring_reliable"] for r in reports),
                    "max_relative_mean_error": max(
                        r["max_relative_mean_error"] for r in reports
                    ),
                    "scale_factor_quantiles_by_fold": [
                        r["scale_factor_quantiles"] for r in reports
                    ],
                    "max_share_scale_factor_above_10": max(
                        r["share_scale_factor_above_10"] for r in reports
                    ),
                    "max_share_scale_factor_below_0.1": max(
                        r["share_scale_factor_below_0.1"] for r in reports
                    ),
                },
            }
        result["families"][fam] = entry
    return result


def estimate_household_dependence(oof: OutOfFold) -> dict[str, Any]:
    """Latent household correlation of the out-of-fold D2 (primary) and D1 distributions."""
    est = spec.DEPENDENCE_ESTIMATION
    hh = oof.households()
    out: dict[str, Any] = {"estimates": {}}
    for fam, key in (("D2", "D2_two_part_lognormal"), ("D1", "D1_two_part_gamma")):
        at, below = [], []
        for f in oof.folds:
            a, b = dependence.mixed_cdf_pair(f[key].dist, f["y"])
            at.append(a)
            below.append(b)
        e = dependence.estimate_latent_correlation(
            np.concatenate(at),
            np.concatenate(below),
            hh,
            seed_words=(spec.DEPENDENCE_SEED, 1 if fam == "D2" else 2),
            replicates=est["randomization_replicates"],
            bootstrap_draws=est["bootstrap_draws"],
        )
        e["supported"] = dependence.supported(
            e, est["min_multi_member_households"], est["max_interval_width"]
        )
        out["estimates"][fam] = e
    primary = out["estimates"]["D2"]
    if primary["supported"]:
        rho = max(float(primary["estimate"]), 0.0)
        out["source"] = "estimated from development out-of-fold D2 (supported)"
    else:
        rho = spec.UNSUPPORTED_FALLBACK_RHO
        out["source"] = (
            "labelled fallback: the out-of-fold estimate is not supported "
            f"(latent correlation {rho}); household-dependent results are hypothetical"
        )
    rho = min(rho, 0.99)
    out["latent_correlation_used"] = rho
    out["hypothetical_latent_correlation"] = spec.HYPOTHETICAL_RHO
    out["positive_definite_for_all_household_sizes"] = dependence.is_positive_definite(
        np.array([20]), rho
    )
    out["note"] = est["zero_atoms"]
    return out
