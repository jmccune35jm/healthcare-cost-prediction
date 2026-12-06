"""Aggregate expenditure simulation of one hypothetical population (Phase 6).

``S = sum_i Y_i`` for a fixed population of persons with individual marginal
distributions, with three dependence structures and several derived scenarios that
reuse the same simulated draws (mathematically identical inputs are never regenerated):

* ``indep``          independent expenditures (a reference assumption);
* household factor   latent Gaussian copula ``z_i = sqrt(rho) f_h(i) + sqrt(1-rho) e_i``,
                     ``u_i = Phi(z_i)``, ``Y_i = Q_i(u_i)`` -- every marginal is preserved
                     exactly (``u_i`` is uniform) and ``rho`` is a *latent* correlation, not
                     the Pearson correlation of expenditures;
* derived scenarios  deterministic common level shocks ``Y -> (1 + s) Y``, a stochastic
                     mean-preserving common factor ``Y -> M Y`` with ``M = exp(tau G -
                     tau^2/2)``, and a hypothetical upper-tail severity transformation
                     ``Y -> min(Y, t0) + kappa (Y - t0)+`` (which changes the mean; the
                     change is reported).

Randomness is organized in *blocks* of ``BLOCK_REPS`` replications: block ``b`` uses
the stream ``SeedSequence([unit_seed, b])`` (three child streams: marginal, household
factor, common factor), so results are identical however blocks are grouped or
chunked.  Individual-by-replication arrays live for one block only.

Risk measures: VaR is the lower quantile ``inf{x : F(x) >= a}``; expected shortfall is
the integrated-quantile ES ``(1/(1-a)) int_a^1 Q(u) du`` (exact with ties and point
masses).  Aggregate quantiles are computed from the simulated aggregate -- never by
summing individual quantiles.  Monte Carlo standard errors of VaR and ES come from a
bootstrap over the (independent) replications; they are Monte Carlo error, not
predictive uncertainty.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import numpy as np
from scipy import special

from healthcare_cost.financial_risk import spec

TOP_FRACTION: Final = 0.01


class Marginals(Protocol):
    n: int

    def mean(self) -> np.ndarray: ...
    def variance(self) -> np.ndarray: ...
    def expected_excess(self, t: float) -> np.ndarray: ...
    def sample_direct(self, rng: np.random.Generator, reps: int) -> np.ndarray: ...
    def ppf_matrix(self, u: np.ndarray) -> np.ndarray: ...


# ------------------------------------------------------------------ risk measures
def lower_quantile(sorted_x: np.ndarray, a: float) -> float:
    """``inf{x : F(x) >= a}`` of the empirical distribution of an ascending sample."""
    n = sorted_x.size
    k = math.ceil(a * n - 1e-12) - 1
    return float(sorted_x[min(max(k, 0), n - 1)])


def expected_shortfall(sorted_x: np.ndarray, a: float) -> float:
    """Integrated-quantile ES ``(1/(1-a)) int_a^1 Q(u) du`` of an ascending sample."""
    n = sorted_x.size
    t = (1.0 - a) * n
    if t <= 0:
        raise ValueError("a must be below 1")
    full = math.floor(t + 1e-12)
    frac = t - full
    top = sorted_x[n - full :].sum() if full > 0 else 0.0
    if frac > 1e-12 and n - full - 1 >= 0:
        top += frac * sorted_x[n - full - 1]
    return float(top / t)


def _weighted_var_es(
    sorted_x: np.ndarray, counts: np.ndarray, a: float
) -> tuple[float, float]:
    """VaR and ES of the multiset ``sorted_x`` with integer multiplicities ``counts``."""
    n = int(counts.sum())
    cum = np.cumsum(counts)
    k = math.ceil(a * n - 1e-12)
    var = float(sorted_x[min(int(np.searchsorted(cum, max(k, 1))), sorted_x.size - 1)])
    t = (1.0 - a) * n
    cr = counts[::-1]
    ct = np.cumsum(cr)
    idx = int(np.searchsorted(ct, t - 1e-12))
    xr = sorted_x[::-1]
    idx = min(idx, xr.size - 1)
    prev = float(ct[idx - 1]) if idx > 0 else 0.0
    head = float(np.dot(cr[:idx], xr[:idx]))
    es = (head + (t - prev) * xr[idx]) / t
    return var, float(es)


def risk_measures(
    x: np.ndarray,
    levels: Sequence[float],
    *,
    rng: np.random.Generator | None = None,
    draws: int = 0,
) -> dict[str, Any]:
    """VaR and ES at ``levels`` with optional bootstrap standard errors."""
    s = np.sort(np.asarray(x, dtype=np.float64))
    out: dict[str, Any] = {"var": {}, "es": {}}
    for a in levels:
        out["var"][f"{a:.2f}"] = lower_quantile(s, a)
        out["es"][f"{a:.2f}"] = expected_shortfall(s, a)
    if rng is not None and draws > 0 and s.size > 1:
        n = s.size
        v = {f"{a:.2f}": np.empty(draws) for a in levels}
        e = {f"{a:.2f}": np.empty(draws) for a in levels}
        for d in range(draws):
            counts = np.bincount(rng.integers(0, n, n), minlength=n)
            for a in levels:
                vv, ee = _weighted_var_es(s, counts, a)
                v[f"{a:.2f}"][d], e[f"{a:.2f}"][d] = vv, ee
        out["var_se"] = {k: float(np.std(w, ddof=1)) for k, w in v.items()}
        out["es_se"] = {k: float(np.std(w, ddof=1)) for k, w in e.items()}
    return out


def safe_div(a: float, b: float) -> float | None:
    return float(a / b) if b > 0 and math.isfinite(a) and math.isfinite(b) else None


# ------------------------------------------------------------------------ inputs
@dataclass
class SimInput:
    """Everything one unit needs (person-level arrays: in memory / ignored files only)."""

    unit_id: str
    marginals: Marginals
    household_index: np.ndarray
    rho: float  # 0 -> independent
    scenarios: list[dict[str, Any]]
    attachments: tuple[float, ...] = spec.INDIVIDUAL_ATTACHMENTS
    observed_total: float | None = None  # model-free reference for the external budget
    seed: int | None = None
    block_reps: int = spec.BLOCK_REPS
    tail_threshold: float = spec.TAIL_STRESS_THRESHOLD
    tracked_pairs: tuple[np.ndarray, np.ndarray] = field(
        default_factory=lambda: (np.empty(0, np.int64), np.empty(0, np.int64))
    )

    def __post_init__(self) -> None:
        if self.seed is None:
            self.seed = spec.unit_seed(self.unit_id)
        if self.household_index.shape != (self.marginals.n,):
            raise ValueError("household index must have one entry per person")
        if not 0.0 <= self.rho < 1.0:
            raise ValueError("latent household correlation must lie in [0, 1)")
        if self.marginals.n * self.block_reps > 4 * spec.CHUNK_ELEMENTS:
            raise ValueError("a block would exceed the memory bound")

    @property
    def n(self) -> int:
        return int(self.marginals.n)


def tracked_pairs(household_index: np.ndarray, limit: int = spec.TRACKED_PAIRS):
    """First two members of the first ``limit`` multi-member households (population order)."""
    order = np.arange(household_index.size)
    first: dict[int, int] = {}
    pairs_i: list[int] = []
    pairs_j: list[int] = []
    for idx in order:
        h = int(household_index[idx])
        if h in first:
            if first[h] >= 0:
                pairs_i.append(first[h])
                pairs_j.append(int(idx))
                first[h] = -1
            if len(pairs_i) >= limit:
                break
        else:
            first[h] = int(idx)
    return np.asarray(pairs_i, np.int64), np.asarray(pairs_j, np.int64)


# ---------------------------------------------------------------------- one block
def _scenario_arrays(
    y: np.ndarray,
    sc: Mapping[str, Any],
    g_common: np.ndarray,
    attachments: Sequence[float],
    tail_threshold: float,
    tmp: np.ndarray,
    tmp2: np.ndarray,
) -> dict[str, np.ndarray]:
    kind, value = sc["kind"], float(sc["value"])
    if kind == "level":
        mult = np.full(y.shape[1], 1.0 + value)
        np.multiply(y, mult, out=tmp)
    elif kind == "factor":
        mult = np.exp(value * g_common - 0.5 * value**2)
        np.multiply(y, mult, out=tmp)
    elif kind == "tail":
        np.subtract(y, tail_threshold, out=tmp)
        np.maximum(tmp, 0.0, out=tmp)
        tmp *= value
        tmp += np.minimum(y, tail_threshold)
    else:
        raise ValueError(f"unknown scenario kind {kind!r}")
    s = tmp.sum(axis=0)
    n_a = len(attachments)
    loss = np.empty((n_a, y.shape[1]))
    count = np.empty((n_a, y.shape[1]), dtype=np.int32)
    ident = 0.0
    for k, a in enumerate(attachments):
        np.subtract(tmp, a, out=tmp2)
        np.maximum(tmp2, 0.0, out=tmp2)
        loss[k] = tmp2.sum(axis=0)
        count[k] = (tmp > a).sum(axis=0)
        retained = np.minimum(tmp, a).sum(axis=0)
        denom = np.maximum(np.abs(s), 1.0)
        ident = max(ident, float(np.max(np.abs(s - retained - loss[k]) / denom)))
    return {"S": s, "L": loss, "count": count, "ident": np.asarray(ident)}


def simulate_block(inp: SimInput, block: int) -> dict[str, Any]:
    """Simulate one block of ``block_reps`` replications for every derived scenario."""
    k = inp.block_reps
    ss = np.random.SeedSequence([int(inp.seed or 0), int(block)])
    s_marg, s_fac, s_common = ss.spawn(3)
    rng_m, rng_f, rng_c = (np.random.default_rng(x) for x in (s_marg, s_fac, s_common))
    n = inp.n
    if inp.rho == 0.0:
        y = inp.marginals.sample_direct(rng_m, k)
    else:
        n_h = int(inp.household_index.max()) + 1 if n else 0
        f = rng_f.standard_normal((n_h, k))
        z = rng_m.standard_normal((n, k))
        z *= math.sqrt(1.0 - inp.rho)
        z += math.sqrt(inp.rho) * f[inp.household_index]
        u = special.ndtr(z)
        del z, f
        y = inp.marginals.ppf_matrix(u)
        del u
    g_common = rng_c.standard_normal(k)
    out: dict[str, Any] = {"scenarios": {}}
    tmp = np.empty_like(y)
    tmp2 = np.empty_like(y)
    for sc in inp.scenarios:
        out["scenarios"][sc["id"]] = _scenario_arrays(
            y, sc, g_common, inp.attachments, inp.tail_threshold, tmp, tmp2
        )
    base = out["scenarios"][spec.SCENARIO_BASE]["S"]
    kk = max(1, math.ceil(TOP_FRACTION * n))
    if n >= 1:
        top1 = y.max(axis=0)
        topk = np.partition(y, n - kk, axis=0)[n - kk :].sum(axis=0) if kk < n else base
        pos = base > 0
        out["top1_share"] = np.where(pos, top1 / np.where(pos, base, 1.0), 0.0)
        out["topk_share"] = np.where(pos, topk / np.where(pos, base, 1.0), 0.0)
    i_idx, j_idx = inp.tracked_pairs
    if i_idx.size:
        a, b = y[i_idx], y[j_idx]
        out["pairs"] = np.stack(
            [a.sum(1), b.sum(1), (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)]
        )
    return out


@dataclass
class Series:
    """Per-replication aggregate series of one unit (concatenated over blocks)."""

    scenarios: dict[str, dict[str, np.ndarray]]
    top1_share: np.ndarray
    topk_share: np.ndarray
    pairs: np.ndarray | None
    ident_max_error: float
    reps: int


def run_blocks(inp: SimInput, blocks: Sequence[int]) -> Series:
    parts = [simulate_block(inp, b) for b in blocks]
    scen: dict[str, dict[str, np.ndarray]] = {}
    for sid in parts[0]["scenarios"]:
        scen[sid] = {
            "S": np.concatenate([p["scenarios"][sid]["S"] for p in parts]),
            "L": np.concatenate([p["scenarios"][sid]["L"] for p in parts], axis=1),
            "count": np.concatenate(
                [p["scenarios"][sid]["count"] for p in parts], axis=1
            ),
        }
    ident = max(
        float(p["scenarios"][sid]["ident"]) for p in parts for sid in p["scenarios"]
    )
    pairs = np.sum([p["pairs"] for p in parts], axis=0) if "pairs" in parts[0] else None
    return Series(
        scenarios=scen,
        top1_share=np.concatenate([p["top1_share"] for p in parts]),
        topk_share=np.concatenate([p["topk_share"] for p in parts]),
        pairs=pairs,
        ident_max_error=ident,
        reps=len(parts) * inp.block_reps,
    )


def merge_series(a: Series, b: Series) -> Series:
    scen = {
        sid: {
            "S": np.concatenate([a.scenarios[sid]["S"], b.scenarios[sid]["S"]]),
            "L": np.concatenate([a.scenarios[sid]["L"], b.scenarios[sid]["L"]], axis=1),
            "count": np.concatenate(
                [a.scenarios[sid]["count"], b.scenarios[sid]["count"]], axis=1
            ),
        }
        for sid in a.scenarios
    }
    pairs = None if a.pairs is None or b.pairs is None else a.pairs + b.pairs
    return Series(
        scenarios=scen,
        top1_share=np.concatenate([a.top1_share, b.top1_share]),
        topk_share=np.concatenate([a.topk_share, b.topk_share]),
        pairs=pairs,
        ident_max_error=max(a.ident_max_error, b.ident_max_error),
        reps=a.reps + b.reps,
    )


# ---------------------------------------------------------------- convergence rule
def _bootstrap_rng(inp: SimInput, reps: int, tag: int = 0) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence(
            [spec.RISK_BOOTSTRAP_SEED, int(inp.seed or 0) % 2**32, reps, tag]
        )
    )


def convergence_status(inp: SimInput, series: Series) -> dict[str, Any]:
    s = series.scenarios[spec.SCENARIO_BASE]["S"]
    rm = risk_measures(
        s,
        (0.99,),
        rng=_bootstrap_rng(inp, series.reps, 1),
        draws=spec.RISK_BOOTSTRAP_DRAWS,
    )
    es, var = rm["es"]["0.99"], rm["var"]["0.99"]
    rel_es = safe_div(rm["es_se"]["0.99"], es)
    rel_var = safe_div(rm["var_se"]["0.99"], var)
    c = spec.CONVERGENCE
    # a degenerate (all-equal) aggregate has zero variability: nothing to converge
    met = (rel_es is None or rel_es <= c["es99_relative_se"]) and (
        rel_var is None or rel_var <= c["var99_relative_se"]
    )
    return {
        "reps": series.reps,
        "es99_relative_se": rel_es,
        "var99_relative_se": rel_var,
        "met": bool(met),
    }


def run_unit(
    inp: SimInput,
    *,
    min_reps: int = spec.MIN_REPS,
    extension: int = spec.EXTENSION_REPS,
    max_reps: int | None = None,
) -> tuple[Series, list[dict[str, Any]]]:
    """Simulate until the frozen convergence rule holds or the size-specific cap is hit."""
    cap = max_reps if max_reps is not None else spec.max_reps(inp.n)
    per = inp.block_reps
    next_block = 0
    series: Series | None = None
    history: list[dict[str, Any]] = []
    target = min_reps
    while True:
        n_new = (target - (0 if series is None else series.reps)) // per
        part = run_blocks(inp, range(next_block, next_block + n_new))
        next_block += n_new
        series = part if series is None else merge_series(series, part)
        status = convergence_status(inp, series)
        history.append(status)
        if status["met"] or series.reps >= cap:
            return series, history
        target = min(series.reps + extension, cap)


# ---------------------------------------------------------------------- analytics
def analytic_summary(
    marg: Marginals, attachments: Sequence[float], tail_threshold: float
) -> dict[str, Any]:
    mean_i = marg.mean()
    var_i = marg.variance()
    out: dict[str, Any] = {
        "mean_S": float(mean_i.sum()),
        "sum_individual_variances": float(var_i.sum()),
        "sd_S_independent": float(math.sqrt(max(var_i.sum(), 0.0))),
        "expected_excess_total": {
            f"{int(a)}": float(marg.expected_excess(a).sum()) for a in attachments
        },
        "expected_excess_at_tail_threshold": float(
            marg.expected_excess(tail_threshold).sum()
        ),
    }
    return out


def scenario_analytics(
    marg: Marginals,
    sc: Mapping[str, Any],
    attachments: Sequence[float],
    tail_threshold: float,
    *,
    independent: bool,
) -> dict[str, Any]:
    """Closed-form values of a derived scenario where they exist (else ``None``)."""
    kind, value = sc["kind"], float(sc["value"])
    mu = float(marg.mean().sum())
    var = float(marg.variance().sum())
    excess: dict[str, float | None] = {}
    if kind == "level":
        m = 1.0 + value
        mean = m * mu
        variance = m**2 * var if independent else None
        for a in attachments:
            excess[f"{int(a)}"] = float(m * marg.expected_excess(a / m).sum())
    elif kind == "factor":
        mean = mu
        variance = math.exp(value**2) * (var + mu**2) - mu**2 if independent else None
        excess = {f"{int(a)}": None for a in attachments}
    elif kind == "tail":
        t0 = tail_threshold
        mean = mu + (value - 1.0) * float(marg.expected_excess(t0).sum())
        variance = None
        for a in attachments:
            if a >= t0:
                a_eq = t0 + (a - t0) / value
                excess[f"{int(a)}"] = float(value * marg.expected_excess(a_eq).sum())
            else:
                excess[f"{int(a)}"] = float(
                    marg.expected_excess(a).sum()
                    + (value - 1.0) * marg.expected_excess(t0).sum()
                )
    else:
        raise ValueError(kind)
    return {"mean_S": mean, "variance_S": variance, "expected_excess_total": excess}


# ------------------------------------------------------------------- summaries
def _series_stats(x: np.ndarray) -> dict[str, Any]:
    r = x.size
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if r > 1 else 0.0
    s = np.sort(x)
    return {
        "mean": mean,
        "mc_se_mean": sd / math.sqrt(r),
        "sd": sd,
        "cv": safe_div(sd, mean),
        "median": lower_quantile(s, 0.5),
        "quantiles": {f"{q:.2f}": lower_quantile(s, q) for q in spec.REPORT_QUANTILES},
    }


def _exceed_stats(x: np.ndarray, budget: float) -> dict[str, Any]:
    r = x.size
    over = x > budget
    n_over = int(over.sum())
    p = n_over / r
    gap = np.maximum(x - budget, 0.0)
    e = float(gap.mean())
    return {
        "budget": float(budget),
        "p_exceed": p,
        "p_exceed_mc_se": math.sqrt(p * (1 - p) / r),
        "n_exceedances": n_over,
        "expected_excess": e,
        "expected_excess_mc_se": float(gap.std(ddof=1) / math.sqrt(r))
        if r > 1
        else 0.0,
        "conditional_excess": float(gap[over].mean()) if n_over else None,
        "n_conditional": n_over,
    }


def summarize(
    inp: SimInput,
    series: Series,
    history: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    marg = inp.marginals
    n = inp.n
    ana = analytic_summary(marg, inp.attachments, inp.tail_threshold)
    base_mean_model = ana["mean_S"]
    reps = series.reps
    rng_b = _bootstrap_rng(inp, reps, 0)
    independent = inp.rho == 0.0
    out: dict[str, Any] = {
        "unit": inp.unit_id,
        "n_persons": n,
        "n_households": int(inp.household_index.max()) + 1 if n else 0,
        "latent_household_correlation": inp.rho,
        "reps": reps,
        "blocks": reps // inp.block_reps,
        "block_reps": inp.block_reps,
        "convergence_history": list(history),
        "analytic_base": ana,
        "identity_max_relative_error": series.ident_max_error,
        "scenarios": {},
    }
    for sc in inp.scenarios:
        sid = sc["id"]
        s = series.scenarios[sid]["S"]
        stats = _series_stats(s)
        is_base = sid == spec.SCENARIO_BASE
        rm = risk_measures(
            s,
            spec.VAR_LEVELS,
            rng=rng_b,
            draws=spec.RISK_BOOTSTRAP_DRAWS,
        )
        a_sc = scenario_analytics(
            marg, sc, inp.attachments, inp.tail_threshold, independent=independent
        )
        block: dict[str, Any] = {
            "definition": dict(sc),
            "aggregate": {
                **stats,
                "analytic_mean": a_sc["mean_S"],
                "analytic_variance": a_sc["variance_S"],
                "variance_inflation_vs_independent": safe_div(
                    stats["sd"] ** 2, ana["sum_individual_variances"]
                )
                if is_base
                else None,
                "var": rm["var"],
                "var_mc_se": rm["var_se"],
                "es": rm["es"],
                "es_mc_se": rm["es_se"],
                "per_person_mean": stats["mean"] / n if n else None,
                "per_person_sd_of_average": stats["sd"] / n if n else None,
            },
            "budget_model_implied": {
                f"{m:.2f}": _exceed_stats(s, (1.0 + m) * base_mean_model)
                for m in spec.BUDGET_MARGINS
            },
            "aggregate_attachments": {
                f"{f:.2f}": _exceed_stats(s, f * base_mean_model)
                for f in spec.AGGREGATE_ATTACHMENT_FRACTIONS
            },
            "individual_attachments": {},
        }
        if inp.observed_total is not None:
            block["budget_external_observed_total"] = {
                f"{m:.2f}": _exceed_stats(s, (1.0 + m) * inp.observed_total)
                for m in spec.BUDGET_MARGINS
            }
        for k, a in enumerate(inp.attachments):
            loss = series.scenarios[sid]["L"][k]
            cnt = series.scenarios[sid]["count"][k]
            e_l = float(loss.mean())
            e_n = float(cnt.mean())
            lm = (
                risk_measures(
                    loss, spec.VAR_LEVELS, rng=rng_b, draws=spec.RISK_BOOTSTRAP_DRAWS
                )
                if is_base
                else risk_measures(loss, spec.VAR_LEVELS)
            )
            p_any = float((cnt > 0).mean())
            block["individual_attachments"][f"{int(a)}"] = {
                "attachment": float(a),
                "expected_count_exceeding": e_n,
                "expected_count_mc_se": float(cnt.std(ddof=1) / math.sqrt(reps)),
                "p_at_least_one": p_any,
                "p_at_least_one_mc_se": math.sqrt(p_any * (1 - p_any) / reps),
                "expected_aggregate_excess": e_l,
                "expected_aggregate_excess_mc_se": float(
                    loss.std(ddof=1) / math.sqrt(reps)
                ),
                "analytic_expected_aggregate_excess": a_sc["expected_excess_total"].get(
                    f"{int(a)}"
                ),
                "expected_retained": stats["mean"] - e_l,
                "excess_share_of_total": safe_div(e_l, stats["mean"]),
                "sd_aggregate_excess": float(loss.std(ddof=1)),
                "per_person_expected_excess": e_l / n if n else None,
                "mean_excess_per_exceedance": safe_div(e_l, e_n),
                "var": lm["var"],
                "es": lm["es"],
                "var_mc_se": lm.get("var_se"),
                "es_mc_se": lm.get("es_se"),
            }
        out["scenarios"][sid] = block
    out["largest_expenditure_contribution"] = {
        "mean_share_of_total_from_largest_single_expenditure": float(
            series.top1_share.mean()
        ),
        "mean_share_of_total_from_top_1_percent_of_persons": float(
            series.topk_share.mean()
        ),
        "note": "averages over simulated replications of draws from the model; no simulated value is reported",
    }
    if series.pairs is not None and series.pairs.shape[1]:
        out["tracked_pair_pearson"] = pair_pearson(series.pairs, reps)
    out["tail_effective_sample_size"] = {
        f"{a:.2f}": round((1.0 - a) * reps) for a in spec.ES_LEVELS
    }
    return out


def pair_pearson(stats: np.ndarray, reps: int) -> dict[str, Any]:
    sa, sb, saa, sbb, sab = stats
    ma, mb = sa / reps, sb / reps
    va, vb = saa / reps - ma**2, sbb / reps - mb**2
    cov = sab / reps - ma * mb
    ok = (va > 0) & (vb > 0)
    r = cov[ok] / np.sqrt(va[ok] * vb[ok])
    return {
        "n_pairs": int(ok.sum()),
        "mean_pearson": float(r.mean()) if r.size else None,
        "note": "Pearson correlation of simulated expenditures within tracked household pairs; not the latent correlation",
    }
