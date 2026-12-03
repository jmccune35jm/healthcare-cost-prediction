"""Deterministic Markdown rendering of the aggregate report.

The Markdown is a pure function of the JSON report (and an optional hand-written
interpretation template whose ``{{path|format}}`` placeholders are resolved from the
report, so quoted numbers cannot drift from the data).  Suppressed values render as
``suppressed``; unavailable values as ``n/a``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

POOLED: Final = "pooled_observed_sample"
_PLACEHOLDER = re.compile(r"\{\{([^{}|]+)(?:\|([a-z0-9_]+))?\}\}")


# --------------------------------------------------------------------- formatting
def money(v: Any) -> str:
    return "suppressed" if v is None else f"${v:,.0f}"


def num(v: Any, digits: int = 2) -> str:
    if v is None:
        return "n/a"
    return f"{v:,.{digits}f}"


def pct(v: Any, digits: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{digits}f}%"


def count(v: Any) -> str:
    return "suppressed" if v is None else f"{v:,}"


FORMATS: Final = {
    "money": money,
    "pct": pct,
    "pct0": lambda v: pct(v, 0),
    "pct2": lambda v: pct(v, 2),
    "num": num,
    "num1": lambda v: num(v, 1),
    "num3": lambda v: num(v, 3),
    "count": count,
    "ratio": lambda v: "n/a" if v is None else f"{v:.2f}x",
}


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def lookup(report: Mapping[str, Any], path: str) -> Any:
    """Resolve ``a.b.c`` (dict keys; integer segments index lists)."""
    node: Any = report
    for part in path.strip().split("."):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def resolve_template(text: str, report: Mapping[str, Any]) -> str:
    def repl(m: re.Match[str]) -> str:
        value = lookup(report, m.group(1))
        fmt = FORMATS.get(m.group(2) or "", None)
        if fmt is not None:
            return fmt(value)
        return "n/a" if value is None else str(value)

    return _PLACEHOLDER.sub(repl, text)


# ------------------------------------------------------------------------ sections
def _groups(report: Mapping[str, Any]) -> list[str]:
    return list(report["sections"]["expenditure"]["year2_constant_2024"])


def _sample(report: Mapping[str, Any]) -> str:
    s = report["sections"]["sample"]["panels"]
    rows = []
    for sid, p in s.items():
        c = p["cohort_counts"]
        rows.append(
            [
                f"{sid} (Panel {p['panel']}, {p['years'][0]}/{p['years'][1]})",
                count(c["A"]),
                count(p["households_cohort_A"]),
                count(c["primary_BC"]),
                count(c["R7_sensitivity"]),
                count(c["A_not_BC"]),
                count(c["secondary_payer_A"]),
            ]
        )
    out = [
        table(
            [
                "panel",
                "cohort A persons",
                "A households",
                "primary B/C",
                "R7 sensitivity",
                "A not B/C",
                "secondary payer (A)",
            ],
            rows,
        ),
        "",
        "**Eligibility impact (records)**",
        "",
    ]
    wf_rows = []
    for key in s[next(iter(s))]["eligibility_impact"]["sequential"]:
        wf_rows.append(
            [
                key,
                *[count(s[sid]["eligibility_impact"]["sequential"][key]) for sid in s],
            ]
        )
    out.append(table(["step", *s], wf_rows))
    out += ["", "Marginal loss by rule (all other cohort-A rules satisfied):", ""]
    m_rows = []
    for key in s[next(iter(s))]["eligibility_impact"]["marginal"]:
        m_rows.append(
            [key, *[count(s[sid]["eligibility_impact"]["marginal"][key]) for sid in s]]
        )
    out.append(table(["rule", *s], m_rows))
    out += ["", "**Composition of cohort A**", ""]
    comp_rows = []
    for sid, p in s.items():
        c = p["composition"]["cohort_A"]
        age = c.get("age", {})
        sex = c.get("SEX", {}).get("categories", {})
        comp_rows.append(
            [
                sid,
                num(age.get("mean"), 1),
                pct((sex.get("2") or {}).get("share")),
                pct((c.get("age_band", {}).get("65+") or {}).get("share")),
                pct((c.get("age_band", {}).get("0-17") or {}).get("share")),
                pct(
                    p["predictor_missingness_cohort_A"][
                        "persons_with_at_least_one_nonvalid_predictor"
                    ]
                ),
            ]
        )
    out.append(
        table(
            [
                "panel",
                "mean age",
                "SEX=2 share",
                "age 65+",
                "age 0-17",
                "any non-valid primary predictor",
            ],
            comp_rows,
        )
    )
    cp = report["sections"]["sample"].get("cross_panel_missingness")
    if cp:
        out += [
            "",
            f"Largest cross-panel item-missing differences ({cp['metric']}):",
            "",
        ]
        out.append(
            table(
                ["variable", "difference (pp)"],
                [[k, num(v, 2)] for k, v in cp["largest_absolute_differences"].items()],
            )
        )
    return "\n".join(out)


def _expenditure(report: Mapping[str, Any]) -> str:
    e = report["sections"]["expenditure"]
    out = [e["pooled_note"], ""]
    for year, label in (("year1", "Year 1"), ("year2", "Year 2")):
        for basis, blabel in (
            ("constant_2024", "constant 2024 dollars"),
            ("nominal", "nominal dollars (sensitivity)"),
        ):
            out += [f"**{label}, {blabel}, all persons**", ""]
            rows = []
            for g, d in e[f"{year}_{basis}"].items():
                a = d["all_persons"]
                q = a.get("quantiles", {})
                rows.append(
                    [
                        g,
                        count(a["n"]),
                        pct(a.get("zero_prevalence")),
                        money(a.get("mean")),
                        money(a.get("median")),
                        money(a.get("sd")),
                        money(a.get("iqr")),
                        money(q.get("p95")),
                        money(q.get("p99")),
                        num(a.get("skewness"), 1),
                        num(a.get("excess_kurtosis"), 0),
                        num(a.get("mean_over_median"), 2),
                        num(a.get("cv"), 2),
                    ]
                )
            out.append(
                table(
                    [
                        "group",
                        "n",
                        "zero",
                        "mean",
                        "median",
                        "SD",
                        "IQR",
                        "p95",
                        "p99",
                        "skew",
                        "ex.kurt",
                        "mean/median",
                        "CV",
                    ],
                    rows,
                )
            )
            out.append("")
        out += [f"**{label}, constant 2024 dollars, positive expenditure only**", ""]
        rows = []
        for g, d in e[f"{year}_constant_2024"].items():
            a = d["positive_only"]
            q = a.get("quantiles", {})
            rows.append(
                [
                    g,
                    count(a["n"]),
                    money(a.get("mean")),
                    money(q.get("p25")),
                    money(a.get("median")),
                    money(q.get("p75")),
                    money(q.get("p95")),
                    money(q.get("p99")),
                    num(a.get("skewness"), 1),
                    num(a.get("cv"), 2),
                ]
            )
        out.append(
            table(
                [
                    "group",
                    "n",
                    "mean",
                    "p25",
                    "median",
                    "p75",
                    "p95",
                    "p99",
                    "skew",
                    "CV",
                ],
                rows,
            )
        )
        out.append("")
    return "\n".join(out)


def _concentration(report: Mapping[str, Any]) -> str:
    c = report["sections"]["concentration"]
    out = [f"Weighted concentration: {c['weighted_concentration']}.", ""]
    rows = []
    for year, label in (("year1", "Y1"), ("year2", "Y2")):
        for g, b in c[year].items():
            if not b.get("gini") and b.get("defined") is not True:
                rows.append([label, g, "undefined", "", "", "", "", "", ""])
                continue
            t = b["top_share"]
            rows.append(
                [
                    label,
                    g,
                    num(b["gini"], 3),
                    pct(t["top_1pct"]),
                    pct(t["top_5pct"]),
                    pct(t["top_10pct"]),
                    pct(t["top_20pct"]),
                    pct(b["bottom_50pct_share"], 2),
                    num(b.get("gini_among_positive"), 3),
                ]
            )
    out.append(
        table(
            [
                "year",
                "group",
                "Gini",
                "top 1%",
                "top 5%",
                "top 10%",
                "top 20%",
                "bottom 50%",
                "Gini (positive only)",
            ],
            rows,
        )
    )
    return "\n".join(out)


def _high_cost(report: Mapping[str, Any]) -> str:
    h = report["sections"]["high_cost"]
    out = [
        f"Definition: {h['definition']}. {h['threshold_vs_top_k']}.",
        "",
        "**Unweighted, cohort A**",
        "",
    ]
    rows = []
    for year in ("year1", "year2"):
        for g, blocks in h["unweighted_cohort_A"][year].items():
            for key, b in blocks.items():
                rows.append(
                    [
                        year,
                        g,
                        key.replace("ge_", ">= $"),
                        count(b["n_high_cost"]),
                        pct(b["prevalence"], 2),
                        pct(b["expenditure_share"]),
                    ]
                )
    out.append(
        table(
            [
                "year",
                "group",
                "threshold",
                "n high-cost",
                "prevalence",
                "expenditure share",
            ],
            rows,
        )
    )
    out += [
        "",
        "**Exploratory full-development 95th percentile** (lower empirical quantile; not the frozen threshold)",
        "",
    ]
    rows = []
    for year in ("year1", "year2"):
        for g, b in h["development_95th_percentile_exploratory"][year].items():
            if b:
                rows.append(
                    [
                        year,
                        g,
                        money(b["threshold"]),
                        count(b["n_at_or_above_threshold"]),
                        pct(b["prevalence_at_or_above"], 2),
                        pct(b["expenditure_share_at_or_above"]),
                        count(b["top_k_capacity"]),
                        count(b["n_tied_at_threshold_value"]),
                    ]
                )
    out.append(
        table(
            [
                "year",
                "group",
                "threshold",
                "n at/above",
                "prevalence",
                "expenditure share",
                "top-k capacity",
                "n tied at value",
            ],
            rows,
        )
    )
    out += ["", "**Survey-weighted, primary B/C cohort (within-panel weights)**", ""]
    rows = []
    for sid, blocks in h["weighted_primary_BC"].items():
        for year in ("year1", "year2"):
            for key, b in blocks[year].items():
                rows.append(
                    [
                        sid,
                        year,
                        key.replace("ge_", ">= $"),
                        count(b["n_high_cost_unweighted"]),
                        pct(b["weighted_prevalence"], 2),
                        pct(b["weighted_expenditure_share"]),
                    ]
                )
    out.append(
        table(
            [
                "panel",
                "year",
                "threshold",
                "n (unweighted)",
                "weighted prevalence",
                "weighted expenditure share",
            ],
            rows,
        )
    )
    return "\n".join(out)


def _transitions(report: Mapping[str, Any]) -> str:
    d = report["sections"]["dynamics"]
    out = [d["note"], ""]
    rows = []
    for g, ts in d["transitions"].items():
        for key, t in ts.items():
            r = t["rates"]
            c = t["counts"]
            rows.append(
                [
                    g,
                    key,
                    count(c["not_hc_y1_not_hc_y2"]),
                    count(c["not_hc_y1_hc_y2"]),
                    count(c["hc_y1_not_hc_y2"]),
                    count(c["hc_y1_hc_y2"]),
                    pct(r["persistence_p_hc_y2_given_hc_y1"]),
                    pct(r["p_hc_y2_given_not_hc_y1"], 2),
                    pct(r["share_of_hc_y2_not_hc_y1"]),
                ]
            )
    out.append(
        table(
            [
                "group",
                "definition",
                "n00",
                "n01 (emerging)",
                "n10",
                "n11 (persistent)",
                "persistence",
                "P(HC Y2 | not HC Y1)",
                "share of Y2 HC not HC in Y1",
            ],
            rows,
        )
    )
    out += ["", "**Correlations, year 1 vs year 2 (constant dollars)**", ""]
    out.append(
        table(
            ["group", "Pearson", "Spearman", "Pearson log1p"],
            [
                [
                    g,
                    num(c["pearson"], 3),
                    num(c["spearman"], 3),
                    num(c["pearson_log1p"], 3),
                ]
                for g, c in d["correlations"].items()
            ],
        )
    )
    out += ["", f"**Year-2 outcome by year-1 group ({POOLED})**", ""]
    rows = []
    for b in d["baseline_groups"][POOLED]:
        rows.append(
            [
                b["group"],
                count(b["n"]),
                money(b.get("mean_y1")),
                money(b.get("mean_y2")),
                money(b.get("median_y2")),
                num(b.get("y2_over_y1_mean"), 2),
                pct(b.get("share_y2_zero")),
            ]
        )
    out.append(
        table(
            [
                "year-1 group",
                "n",
                "mean Y1",
                "mean Y2",
                "median Y2",
                "Y2/Y1 mean",
                "Y2 zero",
            ],
            rows,
        )
    )
    return "\n".join(out)


def _ranking(report: Mapping[str, Any]) -> str:
    r = report["sections"]["dynamics"]["historical_ranking"]
    out = [next(iter(r.values()))["definition"], ""]
    rows = []
    for g, b in r.items():
        for key in ("top_1pct", "top_5pct", "top_10pct"):
            x = b[key]
            rows.append(
                [
                    g,
                    key,
                    count(x["k"]),
                    pct(x["capture_historical"]),
                    pct(x["capture_uniform_random_expectation"]),
                    pct(x["capture_perfect_hindsight_upper_bound"]),
                    num(x["lift_over_random"], 2),
                    pct(x["fraction_of_hindsight"]),
                    pct(x["overlap_with_realized_top_k"]),
                    count(x["n_tied_at_cutoff_score"]),
                ]
            )
    out.append(
        table(
            [
                "group",
                "capacity",
                "k",
                "historical capture",
                "random",
                "perfect hindsight (upper bound)",
                "lift",
                "fraction of hindsight",
                "overlap with realized top-k",
                "n tied at cutoff",
            ],
            rows,
        )
    )
    return "\n".join(out)


def _associations(report: Mapping[str, Any]) -> str:
    a = report["sections"]["associations"]
    out = [a["outcome"], "", "No hypothesis tests or p-values are produced.", ""]
    rows = []
    for topic, block in a["topics"].items():
        for name, e in block.items():
            rows.append(
                [
                    topic,
                    name,
                    count(e.get("n_valid")),
                    pct(e.get("share_zero_x")),
                    num(e.get("spearman_with_y2"), 3),
                    num(e.get("pearson_log1p_with_y2"), 3),
                    num(e.get("pearson_with_y2"), 3),
                ]
            )
    out.append(
        table(
            [
                "topic",
                "variable",
                "n valid",
                "zero",
                "Spearman with Y2",
                "Pearson log1p",
                "Pearson",
            ],
            rows,
        )
    )
    out += ["", "**Year-2 outcome by any year-1 use (pooled)**", ""]
    rows = []
    for block in a["topics"].values():
        for name, e in block.items():
            for g in e["by_any_use"]:
                rows.append(
                    [
                        name,
                        g["category"],
                        count(g.get("n")),
                        money(g.get("mean_y2")),
                        money(g.get("median_y2")),
                        num(g.get("standardized_difference_vs_rest"), 2),
                    ]
                )
    out.append(
        table(
            [
                "variable",
                "year-1 use",
                "n",
                "mean Y2",
                "median Y2",
                "std. difference vs other group",
            ],
            rows,
        )
    )
    for key, title in (("health_status", "Health status"), ("insurance", "Insurance")):
        out += ["", f"**{title}: year-2 outcome by category**", ""]
        rows = []
        for name, e in a[key].items():
            for g in e["by_category"]:
                rows.append(
                    [
                        name,
                        g["category"],
                        count(g.get("n")),
                        money(g.get("mean_y2")),
                        money(g.get("median_y2")),
                        pct(g.get("zero_prevalence_y2")),
                        num(g.get("standardized_difference_vs_rest"), 2),
                    ]
                )
        out.append(
            table(
                [
                    "variable",
                    "category",
                    "n",
                    "mean Y2",
                    "median Y2",
                    "zero Y2",
                    "std. diff",
                ],
                rows,
            )
        )
    out += ["", "**Demographics**", ""]
    rows = []
    for name, e in a["demographics"].items():
        if isinstance(e, list):
            for g in e:
                rows.append(
                    [
                        name,
                        g["category"],
                        count(g.get("n")),
                        money(g.get("mean_y2")),
                        money(g.get("median_y2")),
                        num(g.get("standardized_difference_vs_rest"), 2),
                    ]
                )
    out.append(
        table(["variable", "category", "n", "mean Y2", "median Y2", "std. diff"], rows)
    )
    sens = report["sections"]["associations_sensitivity_policies"]
    for key, title in (
        ("condition_flag_sensitivity_policy", "Condition flags (sensitivity policy)"),
        (
            "demographic_sensitivity_socioeconomic",
            "Socioeconomic variables (sensitivity policy)",
        ),
    ):
        out += ["", f"**{title}** - {sens[key]['timing_limit']}", ""]
        rows = []
        for name, e in sens[key]["variables"].items():
            if "by_category" in e:
                for g in e["by_category"]:
                    rows.append(
                        [
                            name,
                            g["category"],
                            count(g.get("n")),
                            money(g.get("mean_y2")),
                            money(g.get("median_y2")),
                            num(g.get("standardized_difference_vs_rest"), 2),
                        ]
                    )
            else:
                rows.append(
                    [
                        name,
                        "(continuous)",
                        count(e.get("n_valid")),
                        "",
                        "",
                        f"Spearman {num(e.get('spearman_with_y2'), 3)}",
                    ]
                )
        out.append(
            table(
                [
                    "variable",
                    "category",
                    "n",
                    "mean Y2",
                    "median Y2",
                    "std. diff / rank corr.",
                ],
                rows,
            )
        )
    return "\n".join(out)


def _features(report: Mapping[str, Any]) -> str:
    f = report["sections"]["feature_diagnostics"]
    out = [
        f["recommendations_are_diagnostic_only"],
        "",
        "**Feature policies (registry isolation and column counts)**",
        "",
    ]
    rows = []
    for pol, b in f["policies"].items():
        rows.append(
            [
                pol,
                ", ".join(f"{k}: {v}" for k, v in b["n_columns_by_panel"].items()),
                "none"
                if not b["audit_variables_in_feature_matrix"]
                else b["audit_variables_in_feature_matrix"],
            ]
        )
    out.append(table(["policy", "columns by panel", "audit variables in matrix"], rows))
    out += ["", "**Accounting identities (nominal dollars)**", ""]
    rows = []
    for sid, ids in f["identities"].items():
        for key, b in ids.items():
            rows.append(
                [
                    sid,
                    key,
                    count(b.get("n_complete")),
                    pct(b.get("share_exact")),
                    pct(b.get("share_within_tolerance")),
                    num(b.get("mean_residual"), 2),
                ]
            )
    out.append(
        table(
            [
                "panel",
                "identity",
                "n complete",
                "exact",
                "within $4",
                "mean residual ($)",
            ],
            rows,
        )
    )
    out += ["", "**Missing-value patterns**", ""]
    rows = []
    for sid, b in f["missing_patterns"].items():
        rows.append(
            [
                sid,
                count(b["n"]),
                pct(b["share_with_no_missing_predictor"]),
                b["n_distinct_patterns"],
                b["n_patterns_with_fewer_than_11_persons"],
            ]
        )
    out.append(
        table(
            [
                "panel",
                "n",
                "no non-valid predictor",
                "distinct patterns",
                "patterns with < 11 persons",
            ],
            rows,
        )
    )
    out += ["", "**Constant, near-constant and sparse primary predictors**", ""]
    rows = []
    for sid, profs in f["variable_profiles"].items():
        const = [n for n, p in profs.items() if p.get("is_constant")]
        near = [
            n
            for n, p in profs.items()
            if p.get("is_near_constant") and not p.get("is_constant")
        ]
        sparse = [n for n, p in profs.items() if p.get("n_sparse_levels")]
        rows.append(
            [
                sid,
                ", ".join(const) or "none",
                ", ".join(near) or "none",
                ", ".join(sparse) or "none",
            ]
        )
    out.append(
        table(
            [
                "panel",
                "constant",
                "near-constant (top value >= 99%)",
                "has levels with < 11 persons",
            ],
            rows,
        )
    )
    out += [
        "",
        "**Collinearity (pooled, listwise complete cases; diagnostic only)**",
        "",
    ]
    rows = []
    for name, v in f["collinearity"].items():
        b = v[POOLED]
        vif = b.get("vif")
        rows.append(
            [
                name,
                b.get("n_variables_analysed", "n/a"),
                count(b.get("n_complete_cases")),
                b.get("numerical_rank", "n/a"),
                num(b.get("condition_number_standardized"), 1),
                "singular" if vif is None else num(max(vif.values()), 1),
                ", ".join(b.get("exact_dependency_variables", [])) or "none",
            ]
        )
    out.append(
        table(
            [
                "variable set",
                "variables",
                "n",
                "rank",
                "condition number",
                "max VIF",
                "exact-dependency variables",
            ],
            rows,
        )
    )
    out += [
        "",
        "Strongest pairwise correlations (|Pearson| >= 0.90) by variable set:",
        "",
    ]
    rows = []
    for name, v in f["collinearity"].items():
        for p in v[POOLED].get("pairs_with_abs_correlation_at_least_0_90", [])[:8]:
            rows.append([name, p["a"], p["b"], num(p["pearson"], 3)])
    out.append(table(["variable set", "a", "b", "Pearson"], rows) if rows else "None.")
    return "\n".join(out)


def _weighted(report: Mapping[str, Any]) -> str:
    w = report["sections"]["survey_weighted"]
    out = [w["methods"], ""]
    for key, label in (
        ("primary_BC", "Primary B/C (A and ALL5RDS == 1)"),
        ("R7_sensitivity", "R7 sensitivity"),
    ):
        b = w[key]
        out += [f"**{label}: panel weighted means**", ""]
        rows = []
        for sid, p in b["panels"].items():
            wd = p["weights"]
            rows.append(
                [
                    sid,
                    count(wd["n"]),
                    num(wd.get("weight_total_millions"), 1),
                    num(wd.get("kish_effective_n"), 0),
                    num(wd.get("weight_design_effect_kish"), 2),
                    money(p["year1"]["weighted_mean"]),
                    money(p["year2"]["weighted_mean"]),
                    pct(p["year1"]["weighted_zero_prevalence"]),
                    pct(p["year2"]["weighted_zero_prevalence"]),
                    money(p["year2"]["weighted_total"]),
                ]
            )
        out.append(
            table(
                [
                    "panel",
                    "n",
                    "sum of weights (M)",
                    "Kish n_eff",
                    "weight deff",
                    "mean Y1",
                    "mean Y2",
                    "zero Y1",
                    "zero Y2",
                    "weighted total Y2",
                ],
                rows,
            )
        )
        out += ["", "Composite estimators:", ""]
        rows = []
        for yr in ("composite_year1", "composite_year2"):
            c = b[yr]
            rows.append(
                [
                    yr,
                    money(c["estimator_B_equal_panel_weighted_mean"]),
                    money(c["composite_ratio_mean_descriptive"]),
                    money(c["proportional_person_pooled_mean_unweighted"]),
                    money(c["equal_panel_mean_unweighted"]),
                    money(c["estimator_A_composite_total"]),
                ]
            )
        out.append(
            table(
                [
                    "quantity",
                    "B: equal-panel weighted mean",
                    "composite-ratio mean",
                    "person-pooled unweighted mean",
                    "equal-panel unweighted mean",
                    "A: composite total (not a single-year national estimate)",
                ],
                rows,
            )
        )
        out += [
            "",
            f"Design: {b['design']['n_cells_shared']} (VARSTR, VARPSU) cells shared across panels; pooled design df {b['design']['pooled_shared_cells']['design_df']}, single-PSU strata {b['design']['pooled_shared_cells']['single_psu_strata']}.",
            "",
        ]
    out += [
        "**Weighted vs unweighted on the same population (composition vs weighting effects)**",
        "",
    ]
    rows = []
    for sid, yrs in w["weighted_vs_unweighted_same_population"]["panels"].items():
        for yr in ("year1", "year2"):
            d = yrs[yr]
            rows.append(
                [
                    sid,
                    yr,
                    money(d["mean_A_unweighted"]),
                    money(d["mean_BC_unweighted"]),
                    money(d["mean_BC_weighted"]),
                    money(d["composition_effect_A_to_BC"]),
                    money(d["weighting_effect_BC"]),
                    money(d["mean_A_not_BC_unweighted"]),
                ]
            )
    out.append(
        table(
            [
                "panel",
                "year",
                "mean A (unw.)",
                "mean B/C (unw.)",
                "mean B/C (weighted)",
                "composition effect",
                "weighting effect",
                "mean A-not-B/C (unw.)",
            ],
            rows,
        )
    )
    return "\n".join(out)


def _secondary(report: Mapping[str, Any]) -> str:
    s = report["sections"]["secondary_payer"]
    out = [f"{s['population']}. {s['caveat']}.", ""]
    rows = []
    for g, b in s["totprvy2"].items():
        a, c = b["all_persons"], b["concentration"]
        pos = b["positive_only"]
        rows.append(
            [
                g,
                count(a["n"]),
                pct(a.get("zero_prevalence")),
                money(a.get("mean")),
                money(a.get("median")),
                money(pos.get("median")),
                num(c.get("gini"), 3),
                pct((c.get("top_share") or {}).get("top_5pct")),
                pct(b["high_cost"]["ge_25000"]["prevalence"], 2),
                count(b["high_cost"]["ge_25000"]["n_high_cost"]),
            ]
        )
    out.append(
        table(
            [
                "group",
                "n",
                "zero",
                "mean",
                "median",
                "median (positive)",
                "Gini",
                "top 5% share",
                ">= $25k",
                "n >= $25k",
            ],
            rows,
        )
    )
    if "persistence_totprvy1_to_totprvy2" in s:
        out += ["", "Persistence of private payments TOTPRVY1 to TOTPRVY2:", ""]
        rows = []
        for g, b in s["persistence_totprvy1_to_totprvy2"].items():
            t = b["fixed_25000"]["rates"]
            p5 = b["within_year_p95_exploratory"]["rates"]
            rows.append(
                [
                    g,
                    pct(t["persistence_p_hc_y2_given_hc_y1"]),
                    pct(p5["persistence_p_hc_y2_given_hc_y1"]),
                    num(b["correlations"]["spearman"], 3),
                ]
            )
        out.append(
            table(
                [
                    "group",
                    "persistence at $25k",
                    "persistence within-year p95",
                    "Spearman",
                ],
                rows,
            )
        )
    return "\n".join(out)


def _panels(report: Mapping[str, Any]) -> str:
    d = report["sections"]["panel_differences"]
    out = [d["no_trend_or_forecast_claim"] + "; Panel 28 not inspected.", ""]
    if "metrics" not in d:
        return "\n".join(out)
    panels = list(d["metrics"])
    rows = []
    for k in d["metrics"][panels[0]]:
        vals = [d["metrics"][p][k] for p in panels]
        diff = d["differences"].get(k, {})
        fmt = (
            (lambda v: pct(v, 2))
            if ("prevalence" in k or "share" in k or "persistence" in k)
            else (
                lambda v: (
                    "n/a"
                    if v is None
                    else (f"{v:,.2f}" if abs(v) < 1000 else f"{v:,.0f}")
                )
            )
        )
        rows.append(
            [
                k,
                *[fmt(v) for v in vals],
                fmt(diff.get("difference_second_minus_first")),
                num(diff.get("ratio_second_over_first"), 3),
            ]
        )
    out.append(table(["metric", *panels, "difference", "ratio"], rows))
    out += ["", d["price_conversion_effect"] + "."]
    return "\n".join(out)


def _risk(report: Mapping[str, Any]) -> str:
    r = report["sections"]["financial_risk"]
    out = [f"{r['scope']}. {r['not']}.", ""]
    rows = []
    for year in ("year1", "year2"):
        for g, b in r[year].items():
            if not b:
                continue
            rows.append(
                [
                    year,
                    g,
                    money(b["aggregate"]),
                    money(b["mean"]),
                    money(b["sd"]),
                    money(b["var_individual"]["95"]),
                    money(b["es_individual"]["95"]),
                    money(b["var_individual"]["99"]),
                    money(b["es_individual"]["99"]),
                ]
            )
    out.append(
        table(
            [
                "year",
                "group",
                "aggregate",
                "mean",
                "SD",
                "VaR 95 (individual)",
                "ES 95",
                "VaR 99",
                "ES 99",
            ],
            rows,
        )
    )
    out += [
        "",
        "Observed excess above attachment (illustrative layer, not a premium):",
        "",
    ]
    rows = []
    for year in ("year1", "year2"):
        for g, b in r[year].items():
            if not b:
                continue
            for a, e in b["excess_above_attachment"].items():
                rows.append(
                    [
                        year,
                        g,
                        a.replace("a_", "$"),
                        count(e["n_exceeding"]),
                        money(e["total_excess"]),
                        pct(e["share_of_aggregate"], 2),
                    ]
                )
    out.append(
        table(
            [
                "year",
                "group",
                "attachment",
                "n exceeding",
                "total excess",
                "share of aggregate",
            ],
            rows,
        )
    )
    return "\n".join(out)


def _fairness(report: Mapping[str, Any]) -> str:
    f = report["sections"]["fairness_audit"]
    out = [f"{f['use']}. {f['claims']}.", ""]
    rows = []
    for name, v in f["variables"].items():
        rep = v["representation_and_missingness"].get("categories", {})
        by = {str(g["category"]): g for g in v["outcome_by_group"]}
        for cat, d in rep.items():
            g = by.get(cat, {})
            rows.append(
                [
                    name,
                    cat,
                    count(d["n"]),
                    pct(d["share"]),
                    money(g.get("mean_y2")),
                    money(g.get("median_y2")),
                    pct(g.get("zero_prevalence_y2")),
                    pct(g.get("high_cost_25k_prevalence_y2"), 2),
                ]
            )
    out.append(
        table(
            [
                "audit variable",
                "category",
                "n",
                "share",
                "mean Y2",
                "median Y2",
                "zero Y2",
                ">= $25k",
            ],
            rows,
        )
    )
    return "\n".join(out)


SECTIONS: Final = (
    ("6. Sample composition, eligibility and missingness", _sample),
    ("7. Expenditure distributions", _expenditure),
    ("8. Concentration", _concentration),
    ("9. High-cost prevalence and thresholds", _high_cost),
    (
        "10-11. Transitions, persistence and historical ranking",
        lambda r: _transitions(r) + "\n\n" + _ranking(r),
    ),
    ("12. Utilization and expenditure associations", _associations),
    ("13. Feature diagnostics", _features),
    ("14. Survey-weighted descriptive analysis", _weighted),
    ("15. Secondary payer (private insurance payments)", _secondary),
    ("16. Panel differences (Panel 26 vs 27)", _panels),
    ("17. Financial risk foundations", _risk),
    ("18. Fairness diagnostics (audit only)", _fairness),
)


def render_markdown(
    report: Mapping[str, Any], interpretation: str | None = None
) -> str:
    prov = report["provenance"]
    parts = [
        "# Exploratory statistical analysis (Phase 3)",
        "",
        f"**Status:** {report['status']}.",
        f"**Scope:** {report['scope']}.",
        "",
        "Aggregates only. Counts below 11 are suppressed; no maxima, no quantile above the 99th percentile, no identifiers, no person-level records. Generated by `python -m healthcare_cost.analysis.run`; do not edit by hand.",
        "",
        "## Provenance",
        "",
        table(
            ["item", "value"],
            [
                [k, f"`{v}`" if isinstance(v, str) else v]
                for k, v in prov.items()
                if k != "environment"
            ],
        ),
        "",
    ]
    env = prov.get("environment")
    if env:
        parts += [
            "Environment: " + ", ".join(f"{k} {v}" for k, v in env.items()) + ".",
            "",
        ]
    for title, fn in SECTIONS:
        parts += [f"## {title}", "", fn(report), ""]
    parts += ["## Figures", ""]
    for name in report.get("figures", []):
        parts += [f"![{name}](figures/{name}.png)", ""]
    if interpretation:
        parts += [
            "## 20. Interpretation and Phase 4A recommendations",
            "",
            resolve_template(interpretation, report),
            "",
        ]
    return "\n".join(parts).rstrip() + "\n"
