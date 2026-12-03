"""Assemble the aggregate-only exploratory-analysis report (Phase 3, exploratory).

``build_report`` is a pure function of the development panel frames and the
registry: no clock, no random numbers, no I/O.  Identical inputs give an identical
JSON document.  Every number passes through the disclosure gates of
:mod:`healthcare_cost.analysis.disclosure`, and the finished document is audited for
identifier-like content before it is returned.

The report is exploratory and retrospective.  It tests no hypothesis, fits no
model and chooses no hyperparameter; it freezes nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from healthcare_cost.analysis import associations as assoc
from healthcare_cost.analysis import composition as comp
from healthcare_cost.analysis import diagnostics as diag
from healthcare_cost.analysis import disclosure as dz
from healthcare_cost.analysis import dynamics as dyn
from healthcare_cost.analysis import summaries as summ
from healthcare_cost.analysis import weighted as wtd
from healthcare_cost.data import cohorts_amendment as ca
from healthcare_cost.data.dev_frame import (
    FEATURE_POLICIES,
    PanelFrame,
    feature_matrix,
    ingested_audit_names,
)
from healthcare_cost.data.registry import policy_members, verify_policy_isolation
from healthcare_cost.evaluation import high_cost as hc

FloatArray = NDArray[np.float64]
POOLED: Final = "pooled_observed_sample"
REPORT_SCHEMA_VERSION: Final = 1
COHORT_A: Final = ca.COHORT_A
COHORT_BC: Final = ca.COHORT_BC_PRIMARY
COHORT_R7: Final = ca.COHORT_BC_R7_SENSITIVITY
SECONDARY_A: Final = f"secondary_payer|{ca.COHORT_A}"
SECONDARY_BC: Final = f"secondary_payer|{ca.COHORT_BC_PRIMARY}"
THRESHOLDS: Final = hc.FIXED_THRESHOLDS_CONSTANT_2024
FIGURE_NAMES: Final = (
    "fig01_expenditure_distribution",
    "fig02_positive_expenditure_distribution",
    "fig03_tail_distribution",
    "fig04_lorenz_curves",
    "fig05_top_fraction_concentration",
    "fig06_high_cost_transition_matrix",
    "fig07_persistence_by_baseline_group",
    "fig08_historical_ranking_capture",
    "fig09_panel_comparison",
    "fig10_predictor_missingness",
    "fig11_correlation_diagnostics",
)
CORRELATION_VARIABLES: Final = (
    "TOTEXPY1",
    "RXEXPY1",
    "OBVEXPY1",
    "OPTEXPY1",
    "ERTEXPY1",
    "IPTEXPY1",
    "DVTEXPY1",
    "HHAEXPY1",
    "HHNEXPY1",
    "VISEXPY1",
    "OTHEXPY1",
)


@dataclass(frozen=True)
class CohortArrays:
    """Arrays of one cohort in one panel (constant 2024 dollars unless nominal)."""

    y1: FloatArray
    y2: FloatArray
    y1_nominal: FloatArray
    y2_nominal: FloatArray
    weight: FloatArray
    varstr: np.ndarray
    varpsu: np.ndarray


def cohort_arrays(panel: PanelFrame, cohort: str) -> CohortArrays:
    m = panel.mask(cohort)
    o = panel.outcomes.loc[m]
    return CohortArrays(
        y1=o["y1"].to_numpy(),
        y2=o["y2"].to_numpy(),
        y1_nominal=o["y1_nominal"].to_numpy(),
        y2_nominal=o["y2_nominal"].to_numpy(),
        weight=panel.design.loc[m, "longwt"].to_numpy(),
        varstr=panel.design.loc[m, "varstr"].to_numpy(),
        varpsu=panel.design.loc[m, "varpsu"].to_numpy(),
    )


def _pool(parts: Mapping[str, FloatArray]) -> dict[str, FloatArray]:
    return summ.panel_arrays(parts)


def _label(panel: PanelFrame) -> str:
    return f"{panel.source_id}"


def pooled_frames(
    panels: Mapping[str, PanelFrame], cohort: str
) -> tuple[pd.DataFrame, pd.DataFrame, FloatArray]:
    """Feature values, codes and the (constant-dollar) year-2 outcome, pooled."""
    values, codes, y2 = [], [], []
    for p in panels.values():
        m = p.mask(cohort)
        values.append(p.features.loc[m].reset_index(drop=True))
        codes.append(p.codes.loc[m].reset_index(drop=True))
        y2.append(p.outcomes.loc[m, "y2"].to_numpy())
    v = pd.concat(values, ignore_index=True)
    c = pd.concat(codes, ignore_index=True).fillna(-1000).astype(np.int16)
    return v, c, np.concatenate(y2)


# ------------------------------------------------------------------------ sections
def sample_section(
    panels: Mapping[str, PanelFrame], registry: Mapping[str, Any]
) -> dict[str, Any]:
    names = list(policy_members(registry, "primary"))
    out: dict[str, Any] = {"panels": {}}
    miss: dict[str, Mapping[str, Any]] = {}
    for sid, p in panels.items():
        block = {
            "panel": p.panel,
            "years": list(p.years),
            "eligibility_impact": comp.eligibility_waterfall(p),
            "composition": {
                "cohort_A": comp.composition_block(p, COHORT_A),
                "primary_BC": comp.composition_block(p, COHORT_BC),
            },
            "predictor_missingness_cohort_A": comp.predictor_missingness(
                p, COHORT_A, names
            ),
            "cohort_counts": {
                "A": dz.safe_count(int(p.mask(COHORT_A).sum())),
                "primary_BC": dz.safe_count(int(p.mask(COHORT_BC).sum())),
                "R7_sensitivity": dz.safe_count(int(p.mask(COHORT_R7).sum())),
                "A_not_BC": dz.safe_count(
                    int(p.mask(ca.COHORT_A_NOT_BC_PRIMARY).sum())
                ),
                "secondary_payer_A": dz.safe_count(int(p.mask(SECONDARY_A).sum())),
                "secondary_payer_BC": dz.safe_count(int(p.mask(SECONDARY_BC).sum())),
            },
            "households_cohort_A": dz.safe_count(
                int(np.unique(p.ids["household"].to_numpy()[p.mask(COHORT_A)]).size)
            ),
        }
        miss[sid] = block["predictor_missingness_cohort_A"]
        out["panels"][sid] = block
    ids = list(panels)
    if len(ids) == 2:
        out["cross_panel_missingness"] = comp.cross_panel_missingness(
            miss, ids[0], ids[1]
        )
    return out


def expenditure_section(
    panels: Mapping[str, PanelFrame],
) -> dict[str, Any]:
    arrays = {sid: cohort_arrays(p, COHORT_A) for sid, p in panels.items()}
    out: dict[str, Any] = {
        "cohort": "A (unweighted observed sample)",
        "units_primary": "constant 2024 US dollars (health Fisher price index, each variable's own reference year)",
        "pooled_note": (
            "pooled_observed_sample concatenates persons of both panels (panels weighted by "
            "sample size); it is NOT an equal-panel survey-weighted statistic (see survey_weighted)"
        ),
        "no_trimming_or_winsorizing": True,
    }
    for year, attr in (("year1", "y1"), ("year2", "y2")):
        for basis, suffix in (("constant_2024", ""), ("nominal", "_nominal")):
            groups = _pool({s: getattr(a, attr + suffix) for s, a in arrays.items()})
            out[f"{year}_{basis}"] = {
                g: {
                    "all_persons": summ.distribution_summary(v),
                    "positive_only": summ.positive_summary(v),
                }
                for g, v in groups.items()
            }
    return out


def concentration_section(panels: Mapping[str, PanelFrame]) -> dict[str, Any]:
    arrays = {sid: cohort_arrays(p, COHORT_A) for sid, p in panels.items()}
    out: dict[str, Any] = {
        "weighted_concentration": "not implemented: no defensible, independently tested weighted definition is approved",
        "interpretation_limit": "share of spending held by high-spending persons; no 'avoidable spending' reading",
    }
    blocks: dict[str, dict[str, Any]] = {}
    for year, attr in (("year1", "y1"), ("year2", "y2")):
        groups = _pool({s: getattr(a, attr) for s, a in arrays.items()})
        blocks[year] = {g: summ.concentration_summary(v) for g, v in groups.items()}
    out.update(blocks)
    diff: dict[str, Any] = {}
    for g in blocks["year1"]:
        a, b = blocks["year1"][g], blocks["year2"][g]
        if a.get("gini") is not None and b.get("gini") is not None:
            diff[g] = {
                "gini_y2_minus_y1": b["gini"] - a["gini"],
                "top_share_y2_minus_y1": {
                    k: b["top_share"][k] - a["top_share"][k] for k in a["top_share"]
                },
            }
    out["year2_minus_year1"] = diff
    return out


def high_cost_section(
    panels: Mapping[str, PanelFrame], weighted_blocks: Mapping[str, Any]
) -> dict[str, Any]:
    arrays = {sid: cohort_arrays(p, COHORT_A) for sid, p in panels.items()}
    out: dict[str, Any] = {
        "thresholds_constant_2024": [int(t) for t in THRESHOLDS],
        "definition": "x >= threshold (inclusive), constant 2024 dollars",
        "unweighted_cohort_A": {},
        "development_95th_percentile_exploratory": {},
        "weighted_primary_BC": weighted_blocks,
        "threshold_vs_top_k": (
            "fixed dollar thresholds select a data-dependent number of persons; the top-k "
            "capacity (ceil(0.05 n)) is a fixed count; both are reported and ties are noted"
        ),
    }
    for year, attr in (("year1", "y1"), ("year2", "y2")):
        groups = _pool({s: getattr(a, attr) for s, a in arrays.items()})
        out["unweighted_cohort_A"][year] = {
            g: summ.high_cost_block(v) for g, v in groups.items()
        }
        out["development_95th_percentile_exploratory"][year] = {
            g: summ.development_percentile_block(v) for g, v in groups.items()
        }
    return out


def dynamics_section(panels: Mapping[str, PanelFrame]) -> dict[str, Any]:
    arrays = {sid: cohort_arrays(p, COHORT_A) for sid, p in panels.items()}
    y1 = _pool({s: a.y1 for s, a in arrays.items()})
    y2 = _pool({s: a.y2 for s, a in arrays.items()})
    out: dict[str, Any] = {
        "note": "retrospective description; not a prediction model; no causal reading; "
        "regression to the mean is expected when groups are formed on year-1 values",
        "transitions": {},
        "correlations": {},
        "baseline_groups": {},
        "historical_ranking": {},
    }
    for g in y1:
        a, b = y1[g], y2[g]
        trans: dict[str, Any] = {}
        for t in THRESHOLDS:
            trans[f"fixed_{int(t)}"] = dyn.transition_block(a, b, float(t))
        t1 = hc.final_threshold(a)
        t2 = hc.final_threshold(b)
        block = dyn.transition_block(a, b, (t1, t2))
        block["label"] = (
            "within-year development 95th percentile (exploratory; thresholds differ by year)"
        )
        trans["within_year_p95_exploratory"] = block
        out["transitions"][g] = trans
        out["correlations"][g] = dyn.correlation_block(a, b)
        out["baseline_groups"][g] = dyn.baseline_groups(a, b)
        out["historical_ranking"][g] = dyn.historical_ranking(a, b)
    return out


def weighted_section(panels: Mapping[str, PanelFrame]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "primary_cohort": "amended primary B/C: A and ALL5RDS == 1",
        "methods": "descriptive only: equal-panel weighted means (B), composite totals (A); no variance estimates",
    }
    for key, cohort in (("primary_BC", COHORT_BC), ("R7_sensitivity", COHORT_R7)):
        arrays = {sid: cohort_arrays(p, cohort) for sid, p in panels.items()}
        w = {s: a.weight for s, a in arrays.items()}
        block: dict[str, Any] = {"panels": {}}
        for sid, a in arrays.items():
            block["panels"][sid] = {
                "weights": wtd.weight_diagnostics(a.weight),
                "year1": wtd.weighted_year_block(a.y1, a.weight),
                "year2": wtd.weighted_year_block(a.y2, a.weight),
            }
        block["composite_year1"] = wtd.composite_block(
            {s: a.y1 for s, a in arrays.items()}, w
        )
        block["composite_year2"] = wtd.composite_block(
            {s: a.y2 for s, a in arrays.items()}, w
        )
        block["design"] = wtd.design_description(
            {s: a.varstr for s, a in arrays.items()},
            {s: a.varpsu for s, a in arrays.items()},
        )
        out[key] = block
    decomposition: dict[str, Any] = {}
    for sid, p in panels.items():
        ma = p.mask(COHORT_A)
        in_bc = p.cohorts.loc[ma, COHORT_BC].to_numpy(bool)
        a = cohort_arrays(p, COHORT_A)
        decomposition[sid] = {
            "year1": wtd.effect_decomposition(a.y1, in_bc, a.weight),
            "year2": wtd.effect_decomposition(a.y2, in_bc, a.weight),
        }
    out["weighted_vs_unweighted_same_population"] = {
        "definition": "mean_A_unweighted -> mean_BC_unweighted is the composition effect; "
        "-> mean_BC_weighted is the weighting effect",
        "panels": decomposition,
    }
    return out


def association_section(
    panels: Mapping[str, PanelFrame], registry: Mapping[str, Any]
) -> dict[str, Any]:
    feats, codes, y2 = pooled_frames(panels, COHORT_A)
    cols = {c: feats[c].to_numpy() for c in feats.columns}
    out: dict[str, Any] = {
        "outcome": "second-year total expenditure, constant 2024 dollars, cohort A, pooled observed sample",
        "no_hypothesis_tests": True,
        "topics": assoc.topic_associations(cols, y2),
    }
    by_panel: dict[str, Any] = {}
    for sid, p in panels.items():
        m = p.mask(COHORT_A)
        yp = p.outcomes.loc[m, "y2"].to_numpy()
        found: dict[str, float] = {}
        for names in assoc.TOPICS.values():
            for name in names:
                if name in p.features:
                    rho = assoc.continuous_association(
                        p.features.loc[m, name].to_numpy(), yp
                    )
                    if rho.get("spearman_with_y2") is not None:
                        found[name] = rho["spearman_with_y2"]
        by_panel[sid] = found
    out["by_panel_spearman"] = by_panel
    health: dict[str, Any] = {}
    for name in assoc.HEALTH_STATUS:
        if name in feats:
            valid = np.isfinite(feats[name].to_numpy())
            health[name] = {
                "by_category": assoc.group_summary(y2, feats[name].to_numpy(), valid),
                "by_item_state": assoc.missingness_stratified(
                    y2, codes[name].to_numpy()
                ),
            }
    out["health_status"] = health
    ins: dict[str, Any] = {}
    for name in assoc.INSURANCE:
        if name in feats:
            valid = np.isfinite(feats[name].to_numpy())
            ins[name] = {
                "by_category": assoc.group_summary(y2, feats[name].to_numpy(), valid)
            }
    out["insurance"] = ins
    demo: dict[str, Any] = {}
    if "AGEY1X" in feats:
        age = feats["AGEY1X"].to_numpy()
        labels = assoc.age_band_labels(age)
        demo["age_band"] = assoc.group_summary(y2, labels, labels != "missing")
        demo["age_continuous"] = assoc.continuous_association(age, y2)
    for name in assoc.DEMOGRAPHIC_CATEGORICAL:
        if name in feats:
            valid = np.isfinite(feats[name].to_numpy())
            demo[name] = assoc.group_summary(y2, feats[name].to_numpy(), valid)
    out["demographics"] = demo
    return out


def separate_policy_associations(
    panels: Mapping[str, PanelFrame],
) -> dict[str, Any]:
    feats, codes, y2 = pooled_frames(panels, COHORT_A)
    timing = (
        "information timing relative to a forecast origin is unresolved in the registry; "
        "descriptive association only, no causal claim"
    )
    flags: dict[str, Any] = {}
    for name in assoc.CONDITION_FLAGS:
        if name in feats:
            valid = np.isfinite(feats[name].to_numpy())
            flags[name] = {
                "by_category": assoc.group_summary(y2, feats[name].to_numpy(), valid),
                "by_item_state": assoc.missingness_stratified(
                    y2, codes[name].to_numpy()
                ),
            }
    socio: dict[str, Any] = {}
    for name in assoc.SOCIOECONOMIC_CONTINUOUS:
        if name in feats:
            x = feats[name].to_numpy()
            entry = assoc.continuous_association(x, y2)
            if name == "FAMINCY1":
                finite = x[np.isfinite(x)]
                entry["share_negative_values_kept_as_legitimate"] = (
                    float(np.mean(finite < 0)) if finite.size else None
                )
            entry["by_item_state"] = assoc.missingness_stratified(
                y2, codes[name].to_numpy()
            )
            socio[name] = entry
    for name in assoc.SOCIOECONOMIC_CATEGORICAL:
        if name in feats:
            valid = np.isfinite(feats[name].to_numpy())
            socio[name] = {
                "by_category": assoc.group_summary(y2, feats[name].to_numpy(), valid)
            }
    return {
        "condition_flag_sensitivity_policy": {
            "timing_limit": timing,
            "variables": flags,
        },
        "demographic_sensitivity_socioeconomic": {
            "timing_limit": timing,
            "variables": socio,
        },
    }


def feature_diagnostics_section(
    panels: Mapping[str, PanelFrame], registry: Mapping[str, Any]
) -> dict[str, Any]:
    primary = list(policy_members(registry, "primary"))
    audit = set(ingested_audit_names(registry))
    out: dict[str, Any] = {
        "policies": {},
        "recommendations_are_diagnostic_only": (
            "no primary predictor is removed, no supervised selection is made, no outcome-informed "
            "feature is created; handling of redundancy is a model-specific Phase 4A decision"
        ),
        "variable_profiles": {},
        "identities": {},
        "missing_patterns": {},
        "collinearity": {},
    }
    for pol in FEATURE_POLICIES:
        iso = verify_policy_isolation(registry, pol)
        sizes = {
            sid: feature_matrix(p, registry, pol).shape[1] for sid, p in panels.items()
        }
        leaked = sorted(
            {
                c
                for p in panels.values()
                for c in feature_matrix(p, registry, pol).columns
            }
            & audit
        )
        out["policies"][pol] = {
            "registry_isolation": iso,
            "n_columns_by_panel": sizes,
            "audit_variables_in_feature_matrix": leaked,
        }
    numeric_cols = [
        c
        for c in primary
        if c not in diag.NOMINAL_CATEGORICAL
        and c in panels[next(iter(panels))].features
    ]
    for sid, p in panels.items():
        m = p.mask(COHORT_A)
        out["variable_profiles"][sid] = {
            c: diag.variable_profile(
                p.features.loc[m, c].to_numpy(), p.codes.loc[m, c].to_numpy()
            )
            for c in primary
            if c in p.features
        }
        out["missing_patterns"][sid] = diag.missing_patterns(
            p.codes.loc[m, [c for c in primary if c in p.codes]]
        )
        nom = p.nominal.loc[m]
        total = nom["TOTEXPY1"].to_numpy() if "TOTEXPY1" in nom else None
        if total is not None:
            out["identities"][sid] = {
                "total_equals_sum_of_ten_service_types": diag.accounting_identity(
                    total,
                    {c: nom[c].to_numpy() for c in diag.SERVICE_COMPONENTS if c in nom},
                ),
                "total_minus_sum_of_eight_registered_sources": diag.accounting_identity(
                    total,
                    {c: nom[c].to_numpy() for c in diag.REGISTERED_SOURCES if c in nom},
                ),
            }
    feats, _codes, _y2 = pooled_frames(panels, COHORT_A)
    cross: dict[str, Any] = {}
    for c in primary:
        if c in feats:
            cross[c] = diag.cross_panel_levels(
                {
                    sid: p.features.loc[p.mask(COHORT_A), c].to_numpy()
                    for sid, p in panels.items()
                }
            )
    out["cross_panel_levels"] = {
        c: v
        for c, v in cross.items()
        if v.get("applicable") and any(v["levels_only_in"].values())
    }
    out["n_variables_checked_for_cross_panel_levels"] = len(cross)
    variants = {
        "all_numeric_primary": numeric_cols,
        "without_total_and_source_dollar_totals": [
            c for c in numeric_cols if not c.startswith("TOT")
        ],
        "service_components_only": list(diag.SERVICE_COMPONENTS),
    }
    for name, cols in variants.items():
        cols = [c for c in cols if c in feats]
        out["collinearity"][name] = {
            "pooled_observed_sample": diag.collinearity(
                feats[cols], variance_names=cols
            ),
        }
    out["nominal_categorical_excluded_from_vif"] = list(diag.NOMINAL_CATEGORICAL)
    corr_cols = [c for c in CORRELATION_VARIABLES if c in feats]
    matrix = assoc_matrix(feats[corr_cols], _y2)
    out["selected_spearman_matrix"] = matrix
    return out


def assoc_matrix(frame: pd.DataFrame, y2: FloatArray) -> dict[str, Any]:
    """Spearman matrix of selected year-1 components and the year-2 outcome."""
    cols = list(frame.columns)
    data = frame.to_numpy(dtype=np.float64)
    ok = np.all(np.isfinite(data), axis=1)
    x = np.column_stack([data[ok], y2[ok]])
    names = [*cols, "TOTEXPY2"]
    m = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v = dyn.spearman(x[:, i], x[:, j])
            m[i, j] = m[j, i] = np.nan if v is None else v
    return {
        "variables": names,
        "n_complete_cases": dz.safe_count(int(ok.sum())),
        "spearman": [[None if np.isnan(v) else float(v) for v in row] for row in m],
    }


def secondary_payer_section(panels: Mapping[str, PanelFrame]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "population": "cohort A, PRVEVY1 == 1, TOTPRVY2 applicable; persons who lose coverage in year 2 are retained",
        "outcome": "TOTPRVY2 (private-insurance payments), constant 2024 dollars",
        "caveat": (
            "private payments are not employer liability, claims paid by a stop-loss carrier or "
            "any insurer's cost; exploratory only"
        ),
    }
    y2 = {
        s: p.outcomes.loc[p.mask(SECONDARY_A), "totprvy2"].to_numpy()
        for s, p in panels.items()
    }
    y1 = {
        s: p.features.loc[p.mask(SECONDARY_A), "TOTPRVY1"].to_numpy()
        for s, p in panels.items()
        if "TOTPRVY1" in p.features
    }
    g2 = _pool(y2)
    out["totprvy2"] = {
        g: {
            "all_persons": summ.distribution_summary(v),
            "positive_only": summ.positive_summary(v),
            "concentration": summ.concentration_summary(v),
            "high_cost": summ.high_cost_block(v),
        }
        for g, v in g2.items()
    }
    if y1:
        g1 = _pool(y1)
        out["totprvy1_comparable"] = {
            g: {"all_persons": summ.distribution_summary(v)} for g, v in g1.items()
        }
        out["persistence_totprvy1_to_totprvy2"] = {
            g: {
                "fixed_25000": dyn.transition_block(g1[g], g2[g], 25000.0),
                "within_year_p95_exploratory": dyn.transition_block(
                    g1[g], g2[g], (hc.final_threshold(g1[g]), hc.final_threshold(g2[g]))
                ),
                "correlations": dyn.correlation_block(g1[g], g2[g]),
            }
            for g in g2
        }
    arrays = {
        s: p.outcomes.loc[p.mask(SECONDARY_BC), "totprvy2"].to_numpy()
        for s, p in panels.items()
    }
    w = {
        s: p.design.loc[p.mask(SECONDARY_BC), "longwt"].to_numpy()
        for s, p in panels.items()
    }
    out["weighted_descriptive_primary_BC_base"] = {
        "panels": {s: wtd.weighted_year_block(arrays[s], w[s]) for s in arrays},
        "composite": wtd.composite_block(arrays, w),
    }
    return out


def panel_difference_section(
    panels: Mapping[str, PanelFrame], sections: Mapping[str, Any]
) -> dict[str, Any]:
    ids = list(panels)
    out: dict[str, Any] = {
        "panels": ids,
        "no_trend_or_forecast_claim": "two panels, one pair of adjacent year pairs; no time-series inference",
        "panel_28_not_inspected": True,
    }
    if len(ids) != 2:
        return out
    a, b = ids

    def pick(sid: str) -> dict[str, Any]:
        e = sections["expenditure"]
        c = sections["concentration"]
        h = sections["high_cost"]["unweighted_cohort_A"]
        d = sections["dynamics"]
        t = d["transitions"][sid]["fixed_25000"]
        return {
            "n_persons": e["year2_constant_2024"][sid]["all_persons"]["n"],
            "mean_y1_constant": e["year1_constant_2024"][sid]["all_persons"].get(
                "mean"
            ),
            "mean_y2_constant": e["year2_constant_2024"][sid]["all_persons"].get(
                "mean"
            ),
            "mean_y1_nominal": e["year1_nominal"][sid]["all_persons"].get("mean"),
            "mean_y2_nominal": e["year2_nominal"][sid]["all_persons"].get("mean"),
            "median_y2_constant": e["year2_constant_2024"][sid]["all_persons"].get(
                "median"
            ),
            "zero_prevalence_y1": e["year1_constant_2024"][sid]["all_persons"].get(
                "zero_prevalence"
            ),
            "zero_prevalence_y2": e["year2_constant_2024"][sid]["all_persons"].get(
                "zero_prevalence"
            ),
            "high_cost_25k_prevalence_y1": h["year1"][sid]["ge_25000"]["prevalence"],
            "high_cost_25k_prevalence_y2": h["year2"][sid]["ge_25000"]["prevalence"],
            "gini_y1": c["year1"][sid].get("gini"),
            "gini_y2": c["year2"][sid].get("gini"),
            "top5_share_y2": (c["year2"][sid].get("top_share") or {}).get("top_5pct"),
            "persistence_25k": t["rates"]["persistence_p_hc_y2_given_hc_y1"],
            "spearman_y1_y2": d["correlations"][sid]["spearman"],
            "mean_age": sections["sample"]["panels"][sid]["composition"]["cohort_A"]
            .get("age", {})
            .get("mean"),
            "share_nonvalid_predictor": sections["sample"]["panels"][sid][
                "predictor_missingness_cohort_A"
            ]["persons_with_at_least_one_nonvalid_predictor"],
        }

    pa, pb = pick(a), pick(b)
    out["metrics"] = {a: pa, b: pb}
    diffs: dict[str, Any] = {}
    for k in pa:
        x, y = pa[k], pb[k]
        if isinstance(x, int | float) and isinstance(y, int | float):
            diffs[k] = {
                "difference_second_minus_first": y - x,
                "ratio_second_over_first": (y / x if x else None),
            }
    out["differences"] = diffs
    out["price_conversion_effect"] = (
        "nominal and constant-2024 means are both shown; the cross-panel gap in constant dollars "
        "is the nominal gap adjusted for the price index only"
    )
    return out


def risk_section(panels: Mapping[str, PanelFrame]) -> dict[str, Any]:
    arrays = {sid: cohort_arrays(p, COHORT_A) for sid, p in panels.items()}
    out: dict[str, Any] = {
        "scope": "individual-level empirical annual expenditure risk measures, cohort A, unweighted",
        "not": "not portfolio VaR; not a stop-loss premium; no severity fitting; no simulation",
    }
    for year, attr in (("year1", "y1"), ("year2", "y2")):
        groups = _pool({s: getattr(a, attr) for s, a in arrays.items()})
        out[year] = {g: summ.risk_block(v) for g, v in groups.items()}
    return out


def fairness_section(panels: Mapping[str, PanelFrame]) -> dict[str, Any]:
    names = sorted({c for p in panels.values() for c in p.audit.columns})
    out: dict[str, Any] = {
        "use": "audit stratification only; aggregates only; never in a feature matrix",
        "claims": "no causal or discrimination claim",
        "variables": {},
    }
    audit = pd.concat(
        [p.audit.loc[p.mask(COHORT_A)].reset_index(drop=True) for p in panels.values()],
        ignore_index=True,
    )
    acodes = pd.concat(
        [
            p.audit_codes.loc[p.mask(COHORT_A)].reset_index(drop=True)
            for p in panels.values()
        ],
        ignore_index=True,
    ).fillna(-1000)
    y2 = np.concatenate(
        [p.outcomes.loc[p.mask(COHORT_A), "y2"].to_numpy() for p in panels.values()]
    )
    for name in names:
        vals = audit[name].to_numpy()
        valid = np.isfinite(vals)
        out["variables"][name] = {
            "representation_and_missingness": comp._distribution(
                vals, acodes[name].to_numpy().astype(int)
            ),
            "outcome_by_group": assoc.group_summary(y2, vals, valid),
        }
    return out


def figure_data_section(panels: Mapping[str, PanelFrame]) -> dict[str, Any]:
    arrays = {sid: cohort_arrays(p, COHORT_A) for sid, p in panels.items()}
    out: dict[str, Any] = {}
    for year, attr in (("year1", "y1"), ("year2", "y2")):
        groups = _pool({s: getattr(a, attr) for s, a in arrays.items()})
        out[year] = {
            g: {
                "linear_histogram": summ.linear_histogram_data(v),
                "log_histogram_positive": summ.log_histogram_data(v),
                "ecdf": summ.ecdf_data(v),
                "ccdf": summ.ccdf_data(v),
            }
            for g, v in groups.items()
        }
    return out


# ------------------------------------------------------------------------- assemble
def build_report(
    panels: Mapping[str, PanelFrame],
    registry: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """The complete aggregate-only report (deterministic; audited before return)."""
    weighted = weighted_section(panels)
    sections: dict[str, Any] = {}
    sections["sample"] = sample_section(panels, registry)
    sections["expenditure"] = expenditure_section(panels)
    sections["concentration"] = concentration_section(panels)
    sections["high_cost"] = high_cost_section(
        panels,
        {
            sid: {"year1": b["year1"]["high_cost"], "year2": b["year2"]["high_cost"]}
            for sid, b in weighted["primary_BC"]["panels"].items()
        },
    )
    sections["dynamics"] = dynamics_section(panels)
    sections["associations"] = association_section(panels, registry)
    sections["associations_sensitivity_policies"] = separate_policy_associations(panels)
    sections["feature_diagnostics"] = feature_diagnostics_section(panels, registry)
    sections["survey_weighted"] = weighted
    sections["secondary_payer"] = secondary_payer_section(panels)
    sections["panel_differences"] = panel_difference_section(panels, sections)
    sections["financial_risk"] = risk_section(panels)
    sections["fairness_audit"] = fairness_section(panels)
    report: dict[str, Any] = {
        "report_type": "exploratory_analysis_phase3",
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "EXPLORATORY: not confirmatory; H1-H4 untested; nothing is frozen",
        "scope": "development panels only (aggregates); the sealed holdout is not opened",
        "provenance": dict(provenance),
        "sections": sections,
        "figures": list(FIGURE_NAMES),
        "figure_data": figure_data_section(panels),
    }
    dz.require_clean(report)
    return report
