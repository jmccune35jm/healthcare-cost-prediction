"""Figures rendered **from the aggregate report only** (never from person-level data).

Every figure takes the JSON-ready report produced by
:func:`healthcare_cost.analysis.report.build_report`, so a figure cannot show more
than the report discloses: no person-level scatter, no exact maxima, no identifiers.
Non-interactive ``Agg`` backend; fixed style and sizes; no embedded timestamps.

Labelling conventions: zero expenditure is shown separately or stated explicitly;
log scales exclude zeros and say so; open upper bins and truncated tails are named.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

# keep matplotlib's cache/config inside the (git-ignored) artifacts directory so no
# global or home-directory setting is touched
os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts") / "mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from healthcare_cost.analysis.report import FIGURE_NAMES

POOLED: Final = "pooled_observed_sample"
COLORS: Final = {"HC-244": "#1f77b4", "HC-252": "#d62728", POOLED: "#222222"}
DPI: Final = 130
FIGURES: Final = FIGURE_NAMES
YEARS: Final = (("year1", "Year 1"), ("year2", "Year 2"))


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "healthcare-cost",
        }
    )


def _save(fig: Any, directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, format="png", metadata={"Software": None}, bbox_inches="tight")
    plt.close(fig)
    return path


def _groups(report: Mapping[str, Any]) -> list[str]:
    return list(report["sections"]["expenditure"]["year2_constant_2024"])


def fig01(report: Mapping[str, Any], out: Path) -> Path:
    fd = report["figure_data"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for j, (year, title) in enumerate(YEARS):
        ax = axes[0, j]
        for g, d in fd[year].items():
            h = d["linear_histogram"]
            if not h:
                continue
            edges = np.asarray(h["lower_edges"])
            share = np.asarray(h["share_of_positive"])
            ax.step(edges, share, where="post", color=COLORS.get(g), label=g, lw=1.4)
        ax.set_title(f"{title}: positive expenditure (linear, open last bin)")
        ax.set_xlabel("constant 2024 dollars (zeros excluded)")
        ax.set_ylabel("share of positive spenders per bin")
        ax.legend(frameon=False)
        ax = axes[1, j]
        for g, d in fd[year].items():
            e = d["ecdf"]
            if e["level"]:
                ax.plot(e["value"], e["level"], color=COLORS.get(g), label=g, lw=1.4)
        ax.set_xscale("symlog", linthresh=100)
        ax.set_title(f"{title}: ECDF (all persons, zeros included; to 99th pct)")
        ax.set_xlabel("constant 2024 dollars (symlog)")
        ax.set_ylabel("cumulative share of persons")
    fig.suptitle("Expenditure distribution, cohort A (unweighted observed samples)")
    fig.tight_layout()
    return _save(fig, out, FIGURES[0])


def fig02(report: Mapping[str, Any], out: Path) -> Path:
    fd = report["figure_data"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (year, title) in zip(axes, YEARS, strict=True):
        for g, d in fd[year].items():
            h = d["log_histogram_positive"]
            if not h:
                continue
            ax.step(
                h["lower_edges"],
                h["share_of_positive"],
                where="post",
                color=COLORS.get(g),
                label=g,
                lw=1.4,
            )
        ax.set_xscale("log")
        ax.set_title(f"{title}: positive expenditure, log scale")
        ax.set_xlabel(
            "constant 2024 dollars (log10 bins; zeros excluded; open last bin)"
        )
        ax.legend(frameon=False)
    axes[0].set_ylabel("share of positive spenders per bin")
    fig.tight_layout()
    return _save(fig, out, FIGURES[1])


def fig03(report: Mapping[str, Any], out: Path) -> Path:
    fd = report["figure_data"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (year, title) in zip(axes, YEARS, strict=True):
        for g, d in fd[year].items():
            c = d["ccdf"]
            if c:
                ax.loglog(
                    c["x"], c["share_at_or_above"], color=COLORS.get(g), label=g, lw=1.4
                )
        ax.set_title(f"{title}: share of persons at or above x (CCDF)")
        ax.set_xlabel(
            "constant 2024 dollars (log); curve stops where < 11 persons remain"
        )
        ax.legend(frameon=False)
    axes[0].set_ylabel("share of all persons (log)")
    fig.tight_layout()
    return _save(fig, out, FIGURES[2])


def fig04(report: Mapping[str, Any], out: Path) -> Path:
    conc = report["sections"]["concentration"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, (year, title) in zip(axes, YEARS, strict=True):
        ax.plot([0, 1], [0, 1], color="#888888", ls="--", lw=1, label="equality")
        for g, block in conc[year].items():
            lor = block.get("lorenz")
            if lor:
                ax.plot(
                    lor["population_share"],
                    lor["cumulative_share"],
                    color=COLORS.get(g),
                    label=f"{g} (Gini {block['gini']:.2f})",
                    lw=1.4,
                )
        ax.set_title(f"{title}: Lorenz curve (resolved to the 99th percentile)")
        ax.set_xlabel("cumulative share of persons, ascending expenditure")
        ax.legend(frameon=False)
    axes[0].set_ylabel("cumulative share of expenditure")
    fig.tight_layout()
    return _save(fig, out, FIGURES[3])


def fig05(report: Mapping[str, Any], out: Path) -> Path:
    conc = report["sections"]["concentration"]
    keys = ["top_1pct", "top_5pct", "top_10pct", "top_20pct"]
    fig, ax = plt.subplots(figsize=(8, 4))
    groups = [g for g in conc["year1"] if conc["year1"][g].get("top_share")]
    width = 0.8 / (2 * max(len(groups), 1))
    for gi, g in enumerate(groups):
        for yi, (year, _) in enumerate(YEARS):
            vals = [conc[year][g]["top_share"][k] for k in keys]
            pos = np.arange(len(keys)) + (gi * 2 + yi) * width
            ax.bar(
                pos,
                vals,
                width,
                color=COLORS.get(g),
                alpha=1.0 if yi else 0.55,
                label=f"{g} {YEARS[yi][1]}",
            )
    ax.set_xticks(np.arange(len(keys)) + width * (len(groups) - 0.5))
    ax.set_xticklabels(["top 1%", "top 5%", "top 10%", "top 20%"])
    ax.set_ylabel("share of total expenditure")
    ax.set_title("Top-fraction concentration (unweighted, cohort A)")
    ax.legend(frameon=False, ncol=3, fontsize=7)
    fig.tight_layout()
    return _save(fig, out, FIGURES[4])


def fig06(report: Mapping[str, Any], out: Path) -> Path:
    trans = report["sections"]["dynamics"]["transitions"][POOLED]
    keys = ["fixed_25000", "fixed_50000", "fixed_100000"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, key in zip(axes, keys, strict=True):
        t = trans[key]
        c = t["counts"]
        cells = np.array(
            [
                [c["not_hc_y1_not_hc_y2"], c["not_hc_y1_hc_y2"]],
                [c["hc_y1_not_hc_y2"], c["hc_y1_hc_y2"]],
            ],
            dtype=object,
        )
        shade = np.array(
            [[0.0 if v is None else float(v) for v in row] for row in cells]
        )
        ax.imshow(np.log1p(shade), cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                v = cells[i, j]
                ax.text(
                    j,
                    i,
                    "suppressed (<11)" if v is None else f"{v}",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
        ax.set_xticks([0, 1], ["not high-cost Y2", "high-cost Y2"])
        ax.set_yticks([0, 1], ["not high-cost Y1", "high-cost Y1"])
        ax.set_title(f"x >= ${t['threshold_y1']:,.0f}")
        ax.grid(False)
        p = t["rates"]["persistence_p_hc_y2_given_hc_y1"]
        ax.set_xlabel(
            "persistence P(HC Y2 | HC Y1) = " + ("n/a" if p is None else f"{p:.2f}")
        )
    fig.suptitle(
        "High-cost transition counts, pooled observed sample (constant 2024 dollars)"
    )
    fig.tight_layout()
    return _save(fig, out, FIGURES[5])


def fig07(report: Mapping[str, Any], out: Path) -> Path:
    groups = report["sections"]["dynamics"]["baseline_groups"][POOLED]
    labels, m1, m2 = [], [], []
    for g in groups:
        if g["n"] is None or g["group"].startswith("top_"):
            continue
        labels.append(
            g["group"].replace("positive_y1_decile_", "D").replace("zero_y1", "zero")
        )
        m1.append(g["mean_y1"])
        m2.append(g["mean_y2"])
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, m1, 0.4, label="mean year-1 expenditure", color="#9ecae1")
    ax.bar(x + 0.2, m2, 0.4, label="mean year-2 expenditure", color="#08519c")
    ax.set_yscale("symlog", linthresh=100)
    ax.set_xticks(x, labels)
    ax.set_xlabel("year-1 group: zero, then deciles of positive year-1 expenditure")
    ax.set_ylabel("constant 2024 dollars (symlog)")
    ax.set_title(
        "Persistence by baseline group (descriptive; regression to the mean expected)"
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, out, FIGURES[6])


def fig08(report: Mapping[str, Any], out: Path) -> Path:
    rank = report["sections"]["dynamics"]["historical_ranking"]
    fracs = ["top_1pct", "top_5pct", "top_10pct"]
    fig, axes = plt.subplots(1, len(rank), figsize=(4 * len(rank), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (g, block) in zip(axes, rank.items(), strict=True):
        x = np.arange(len(fracs))
        series = [
            ("capture_uniform_random_expectation", "uniform random", "#bdbdbd"),
            ("capture_historical", "year-1 expenditure ranking", "#3182bd"),
            (
                "capture_perfect_hindsight_upper_bound",
                "perfect hindsight (upper bound)",
                "#31a354",
            ),
        ]
        for i, (key, label, color) in enumerate(series):
            ax.bar(
                x + (i - 1) * 0.27,
                [block[f][key] for f in fracs],
                0.27,
                label=label,
                color=color,
            )
        ax.set_xticks(x, ["top 1%", "top 5%", "top 10%"])
        ax.set_title(g)
        ax.set_ylabel("share of year-2 expenditure captured")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(
        "Historical ranking capture (not a model; hindsight is an upper bound)"
    )
    fig.tight_layout()
    return _save(fig, out, FIGURES[7])


def fig09(report: Mapping[str, Any], out: Path) -> Path:
    diff = report["sections"]["panel_differences"]
    metrics = diff.get("metrics", {})
    panels = list(metrics)
    keys = [
        ("zero_prevalence_y2", "zero prevalence Y2"),
        ("high_cost_25k_prevalence_y2", "share >= $25k Y2"),
        ("gini_y2", "Gini Y2"),
        ("top5_share_y2", "top-5% share Y2"),
        ("persistence_25k", "persistence at $25k"),
        ("spearman_y1_y2", "Spearman Y1-Y2"),
    ]
    fig, axes = plt.subplots(1, len(keys), figsize=(12, 3.2))
    for ax, (k, title) in zip(axes, keys, strict=True):
        vals = [metrics[p].get(k) for p in panels]
        ax.bar(
            range(len(panels)),
            [np.nan if v is None else v for v in vals],
            color=[COLORS.get(p) for p in panels],
        )
        ax.set_xticks(range(len(panels)), [p.replace("HC-", "") for p in panels])
        ax.set_title(title, fontsize=8)
    fig.suptitle("Panel comparison (descriptive; two panels, no trend inference)")
    fig.tight_layout()
    return _save(fig, out, FIGURES[8])


def fig10(report: Mapping[str, Any], out: Path) -> Path:
    miss = report["sections"]["sample"]["panels"]
    panels = list(miss)
    rows: dict[str, float] = {}
    for p in panels:
        for name, v in miss[p]["predictor_missingness_cohort_A"][
            "per_variable"
        ].items():
            s = v["state_share"]
            total = sum(x for k, x in s.items() if k != "valid" and x is not None)
            rows[name] = max(rows.get(name, 0.0), total)
    top = sorted(rows, key=lambda n: -rows[n])[:20]
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(top))
    for i, p in enumerate(panels):
        per = miss[p]["predictor_missingness_cohort_A"]["per_variable"]
        st = [per[n]["state_share"].get("structural") or 0.0 for n in top]
        im = [per[n]["state_share"].get("item_missing") or 0.0 for n in top]
        off = (i - (len(panels) - 1) / 2) * 0.38
        ax.barh(
            y + off,
            st,
            0.38,
            color="#bdbdbd" if i == 0 else "#969696",
            label=f"{p} structural",
        )
        ax.barh(
            y + off, im, 0.38, left=st, color=COLORS.get(p), label=f"{p} item missing"
        )
    ax.set_yticks(y, top)
    ax.invert_yaxis()
    ax.set_xlabel(
        "share of cohort A (structural = inapplicable; item = refused/unknown)"
    )
    ax.set_title(
        "Predictor missingness: 20 primary predictors with the largest non-valid share"
    )
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return _save(fig, out, FIGURES[9])


def fig11(report: Mapping[str, Any], out: Path) -> Path:
    block = report["sections"]["feature_diagnostics"]["selected_spearman_matrix"]
    names = block["variables"]
    m = np.array(
        [[np.nan if v is None else v for v in row] for row in block["spearman"]]
    )
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(m, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(names)), names, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman correlation")
    ax.set_title(
        "Selected year-1 components and year-2 total: Spearman (pooled, complete cases)"
    )
    fig.tight_layout()
    return _save(fig, out, FIGURES[10])


def render_all(report: Mapping[str, Any], directory: Path) -> list[Path]:
    """Render every required figure; returns the written paths in order."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    _style()
    funcs = (
        fig01,
        fig02,
        fig03,
        fig04,
        fig05,
        fig06,
        fig07,
        fig08,
        fig09,
        fig10,
        fig11,
    )
    return [f(report, directory) for f in funcs]
