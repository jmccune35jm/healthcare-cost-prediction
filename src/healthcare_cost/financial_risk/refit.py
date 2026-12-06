"""Parameter-refit and composition-resampling sensitivities (Phase 6).

*Parameter uncertainty.* A bounded household-cluster bootstrap: households of the
full-development table are resampled with replacement, the D2 two-part model (logistic
part and ridge on log severity, hyperparameters held at their Phase 5 full-development
selections) is refitted on the resample, and the aggregate analytic functionals of the
fixed common populations are recomputed.  The spread describes sensitivity of the model
parameters to the development sample; it is not a design-based variance and does not
include hyperparameter selection.

*Composition uncertainty.* Household-preserving random compositions of each population
size, evaluated on the fixed native distributions.  Composition spread is a different
object from within-population predictive uncertainty and is never added to it.

Both functions are pure computation on supplied inputs; person-level arrays are not
returned.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from healthcare_cost.financial_risk import population, spec
from healthcare_cost.financial_risk.marginals import TwoPartMarginals
from healthcare_cost.financial_risk.population import HouseholdPool
from healthcare_cost.modeling import cv
from healthcare_cost.modeling.data import ModelData
from healthcare_cost.uncertainty import dists, fitters

EXCESS_ATTACHMENTS = (50_000.0, 100_000.0)
PARAMETER_SIZES = (1000, 5000)


def functionals(marg: Any, rows: np.ndarray) -> dict[str, float]:
    """Analytic independence functionals of the persons ``rows`` of ``marg``."""
    sub = marg.subset(rows)
    n = float(rows.size)
    out = {
        "mean_total": float(sub.mean().sum()),
        "mean_per_person": float(sub.mean().sum() / n),
        "sd_total_independent": float(math.sqrt(max(sub.variance().sum(), 0.0))),
        "sd_per_person_of_average": float(
            math.sqrt(max(sub.variance().sum(), 0.0)) / n
        ),
    }
    for a in EXCESS_ATTACHMENTS:
        e = float(sub.expected_excess(a).sum())
        out[f"expected_excess_{int(a)}"] = e
        out[f"expected_excess_per_person_{int(a)}"] = e / n
    return out


def resample_households(pool: HouseholdPool, refit: int) -> np.ndarray:
    """Training rows of one household bootstrap resample (rows of a household stay together)."""
    rng = np.random.default_rng(np.random.SeedSequence([spec.PARAMETER_SEED, refit]))
    picks = rng.integers(0, pool.n_households, pool.n_households)
    return np.concatenate([pool.rows_of(int(h)) for h in picks]).astype(np.int64)


def refit_d2(
    data: ModelData,
    columns: tuple[str, ...],
    pool: HouseholdPool,
    c_value: float,
    alpha: float,
    refit: int,
) -> TwoPartMarginals:
    """D2 refitted on a household bootstrap resample, predicted for every development row."""
    train = resample_households(pool, refit)
    everyone = np.arange(data.n, dtype=np.int64)
    xtr, xall, _ = cv._prep(data, columns, "glm", train, everyone)
    y = data.y
    p = fitters.logistic_probability(xtr, y[train], xall, c_value)
    sev = fitters.lognormal_severity(xtr, y[train], xall, alpha)
    dist = dists.two_part_lognormal(
        p, sev.params["m"], float(np.sqrt(sev.scalars["sigma2"]))
    )
    return TwoPartMarginals(dist, "lognormal")


def parameter_refit_record(
    data: ModelData,
    columns: tuple[str, ...],
    pool: HouseholdPool,
    c_value: float,
    alpha: float,
    refit: int,
) -> dict[str, Any]:
    """One refit's functionals on the fixed core populations (or a recorded failure)."""
    from healthcare_cost.uncertainty.fitters import FitFailureError

    try:
        marg = refit_d2(data, columns, pool, c_value, alpha, refit)
    except (FitFailureError, dists.DistributionError) as e:
        return {
            "refit": refit,
            "failed": True,
            "reason": str(getattr(e, "reason", e))[:80],
        }
    rec: dict[str, Any] = {"refit": refit, "failed": False, "populations": {}}
    for n in PARAMETER_SIZES:
        pop = population.core_population(pool, n)
        rec["populations"][str(n)] = functionals(marg, pop.rows)
        rec["populations"][str(n)]["realized_size"] = pop.realized_size
    rec["sigma"] = float(np.mean(marg.dist.positive.sigma))  # type: ignore[attr-defined]
    rec["mean_p_positive"] = float(1.0 - marg.dist.p0.mean())
    return rec


def summarize_parameter_refits(
    records: list[dict[str, Any]], reference: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """Aggregate spread of the refit functionals against the full-development reference."""
    ok = [r for r in records if not r["failed"]]
    out: dict[str, Any] = {
        "refits_requested": spec.PARAMETER_UNCERTAINTY["refits"],
        "refits_completed": len(ok),
        "refits_failed": len(records) - len(ok),
        "failure_reasons": sorted({r["reason"] for r in records if r["failed"]}),
        "status": "conditional on the bootstrap refit; not a design-based variance, hyperparameters held fixed",
        "populations": {},
    }
    if len(ok) < 5:
        out["note"] = "fewer than 5 refits completed: spread not reported"
        return out
    for n in map(str, PARAMETER_SIZES):
        per: dict[str, Any] = {}
        for key in reference[n]:
            if key == "realized_size":
                continue
            v = np.array([r["populations"][n][key] for r in ok])
            per[key] = {
                "reference_full_development": reference[n][key],
                "refit_mean": float(v.mean()),
                "refit_sd": float(v.std(ddof=1)),
                "refit_coefficient_of_variation": float(v.std(ddof=1) / abs(v.mean()))
                if v.mean() != 0
                else None,
                "refit_percentile_2.5": float(np.percentile(v, 2.5)),
                "refit_percentile_97.5": float(np.percentile(v, 97.5)),
            }
        out["populations"][n] = per
    sig = np.array([r["sigma"] for r in ok])
    out["log_scale_sigma"] = {
        "refit_mean": float(sig.mean()),
        "refit_sd": float(sig.std(ddof=1)),
    }
    return out


def composition_record(
    marg_by_model: dict[str, Any], pool: HouseholdPool, n: int, replicate: int
) -> dict[str, Any]:
    pop = population.composition_population(pool, n, replicate)
    return {
        "replicate": replicate,
        "size": n,
        "realized_size": pop.realized_size,
        "models": {m: functionals(mg, pop.rows) for m, mg in marg_by_model.items()},
    }


def summarize_composition(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "compositions_per_size": spec.COMPOSITION_UNCERTAINTY["compositions"],
        "status": "spread of the analytic functionals over household-preserving random compositions; separate from within-population predictive uncertainty and not combined with it",
        "sizes": {},
    }
    for n in sorted({r["size"] for r in records}):
        recs = [r for r in records if r["size"] == n]
        per_model: dict[str, Any] = {}
        for m in recs[0]["models"]:
            keys = [
                k
                for k in recs[0]["models"][m]
                if k.endswith("per_person") or "per_person" in k
            ]
            per: dict[str, Any] = {}
            for k in keys:
                v = np.array([r["models"][m][k] for r in recs])
                per[k] = {
                    "mean": float(v.mean()),
                    "sd": float(v.std(ddof=1)),
                    "coefficient_of_variation": float(v.std(ddof=1) / abs(v.mean()))
                    if v.mean() != 0
                    else None,
                    "percentile_2.5": float(np.percentile(v, 2.5)),
                    "percentile_97.5": float(np.percentile(v, 97.5)),
                }
            per_model[m] = per
        out["sizes"][str(n)] = {
            "n_compositions": len(recs),
            "realized_size_range": [
                int(min(r["realized_size"] for r in recs)),
                int(max(r["realized_size"] for r in recs)),
            ],
            "models": per_model,
        }
    return out
