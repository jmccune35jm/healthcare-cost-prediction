"""Phase 4A clarifications of two Phase 2B / Phase 3 statements (aggregate only).

These functions *document*; they never rewrite the frozen EDA outputs.

1. **Accounting identity.**  Phase 2B checked ``TOTEXP = sum of ten payment sources``
   (SLF, MCR, MCD, PRV, VA, TRI, OFD, STL, WCP, OSR) and reported discrepancies of up to
   $4; Phase 3 reported ``TOTEXP - sum of eight registered sources`` (the ten sources
   with OFD + STL + OSR grouped as the published ``TOTOTH``).  Phase 2B also verified
   ``TOTOTH = OFD + STL + OSR`` exactly, so the two sums are *algebraically identical
   for every person*; they are the same identity.  :func:`accounting_reconciliation`
   recomputes both residuals on cohort A and counts the persons for which they differ.

2. **Weighted versus unweighted level.**  :func:`weighting_decomposition` splits the gap
   between the person-pooled unweighted mean and the equal-panel survey-weighted mean
   of year-2 expenditure into composition (cohort A to primary B/C), panel aggregation
   (person-pooled to equal-panel) and survey weighting, all on matched cohorts, using
   only the committed Phase 3 report values.

Reported counts follow the Phase 3 disclosure rules (cells below 11 suppressed, no
maxima, no quantile above the 99th percentile).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.analysis import disclosure
from healthcare_cost.data import cohorts_amendment, price_index
from healthcare_cost.data.access import AccessPolicy
from healthcare_cost.data.dev_frame import DEV_SOURCES, PanelFrame
from healthcare_cost.data.ingest import Schema, read_records
from healthcare_cost.data.layout import parse_sas_layout

TEN_SOURCES: Final = (
    "SLF",
    "MCR",
    "MCD",
    "PRV",
    "VA",
    "TRI",
    "OFD",
    "STL",
    "WCP",
    "OSR",
)
EIGHT_SOURCES: Final = ("SLF", "MCR", "MCD", "PRV", "VA", "TRI", "WCP", "OTH")
BAND_VALUES: Final = (-4, -3, -2, -1, 0, 1, 2, 3, 4)


def _names(years: tuple[str, ...] = ("Y1", "Y2")) -> list[str]:
    out: list[str] = []
    for y in years:
        out += [f"TOTEXP{y}", *(f"TOT{s}{y}" for s in (*TEN_SOURCES, "OTH"))]
    return out


def residual_summary(residual: np.ndarray) -> dict[str, Any]:
    """Counts of integer-dollar residual bands (small cells suppressed, no maxima)."""
    r = np.asarray(residual, dtype=np.int64)
    n = int(r.size)
    bands: dict[str, int | None] = {}
    for v in BAND_VALUES:
        bands[str(v)] = disclosure.safe_count(int((r == v).sum()))
    bands["<=-5"] = disclosure.safe_count(int((r <= -5).sum()))
    bands[">=5"] = disclosure.safe_count(int((r >= 5).sum()))
    return {
        "n": n,
        "share_exact": float((r == 0).mean()),
        "share_abs_le_1": float((np.abs(r) <= 1).mean()),
        "share_abs_gt_1": float((np.abs(r) > 1).mean()),
        "share_abs_ge_4": float((np.abs(r) >= 4).mean()),
        "signed_band_counts": bands,
    }


def accounting_from_columns(
    columns: Mapping[str, np.ndarray], year: str
) -> dict[str, Any]:
    """Compare the ten-source and eight-source residuals on complete, nonreserved rows."""
    total = columns[f"TOTEXP{year}"]
    parts = {s: columns[f"TOT{s}{year}"] for s in (*TEN_SOURCES, "OTH")}
    ok = np.isfinite(total)
    for arr in parts.values():
        ok &= np.isfinite(arr)
    res10 = total[ok] - sum(parts[s][ok] for s in TEN_SOURCES)
    res8 = total[ok] - sum(parts[s][ok] for s in EIGHT_SOURCES)
    oth_gap = parts["OTH"][ok] - (
        parts["OFD"][ok] + parts["STL"][ok] + parts["OSR"][ok]
    )
    return {
        "n_complete": int(ok.sum()),
        "ten_individual_sources": residual_summary(res10),
        "eight_sources_with_grouped_TOTOTH": residual_summary(res8),
        "TOTOTH_minus_OFD_STL_OSR": residual_summary(oth_gap),
        "persons_where_ten_and_eight_residuals_differ": disclosure.safe_count(
            int((res10 != res8).sum())
        ),
        "identical_for_every_person": bool(np.array_equal(res10, res8)),
    }


def _column_pass(
    path: Path, schema: Schema, source_id: str, grant: Any
) -> dict[str, np.ndarray]:
    names = [n for n in _names() if n in schema]
    cols: dict[str, list[float]] = {n: [] for n in names}
    for rec in read_records(
        path, schema, source_id=source_id, grant=grant, strict=False
    ):
        for n in names:
            try:
                nv = rec.numeric(n)
            except Exception:  # unparseable -> not usable for the identity
                cols[n].append(float("nan"))
                continue
            cols[n].append(float("nan") if nv.as_written < 0 else float(nv.value))
    return {n: np.asarray(v, dtype=np.float64) for n, v in cols.items()}


def accounting_reconciliation(root: Path) -> dict[str, Any]:
    """Recompute both identities on cohort A of each development panel."""
    from healthcare_cost.data.dev_frame import load_development_panels

    config = json.loads((root / "configs/data_sources.json").read_text("utf-8"))
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    panels: dict[str, PanelFrame] = load_development_panels(
        config_path=root / "configs/data_sources.json",
        registry_path=root / "configs/variable_registry.json",
        price_index_path=root / "configs/price_index.json",
        raw_root=root / "data/raw/meps",
        processed_root=root / "data/processed/meps_dev",
    )
    policy = AccessPolicy.from_sources_config(config, authorized=DEV_SOURCES)
    out: dict[str, Any] = {}
    for source in config["sources"]:
        sid = source["source_id"]
        if sid not in DEV_SOURCES:
            continue
        sub = source["dest_subdir"]
        text = (root / "data/raw/meps" / sub / f"{sub}su.txt").read_text("utf-8")
        meta = registry["panels"][sid]
        schema = Schema.from_layout(
            parse_sas_layout(text),
            documented_record_length=meta["documented_record_length"],
            documented_variable_count=meta["documented_variable_count"],
        )
        cols = _column_pass(
            root / "data/processed/meps_dev" / sub / f"{sub}.dat",
            schema,
            sid,
            policy.grant(sid, "parse"),
        )
        mask = panels[sid].mask(cohorts_amendment.COHORT_A)
        cohort = {n: v[mask] for n, v in cols.items()}
        out[sid] = {y: accounting_from_columns(cohort, y) for y in ("Y1", "Y2")}
    return out


def weighting_decomposition(eda: Mapping[str, Any]) -> dict[str, Any]:
    """Composition / panel-aggregation / weighting ladder from committed EDA values.

    Ladder for year-2 expenditure, primary B/C unless stated:

    * L0  person-pooled unweighted mean (Phase 3 'proportional person-pooled')
    * L1  equal-panel unweighted mean
    * L2  equal-panel survey-weighted mean (estimator B)

    ``panel_aggregation = L1 - L0`` and ``weighting = L2 - L1`` on the *same* B/C
    cohort.  Composition (cohort A to B/C) is measured per panel with the unweighted
    mean on both cohorts.
    """
    sec = eda["sections"]["survey_weighted"]
    comp = sec["primary_BC"]["composite_year2"]
    l0 = float(comp["proportional_person_pooled_mean_unweighted"])
    l1 = float(comp["equal_panel_mean_unweighted"])
    l2 = float(comp["estimator_B_equal_panel_weighted_mean"])
    panels = sec["weighted_vs_unweighted_same_population"]["panels"]
    composition = {
        sid: {
            "mean_A_unweighted": float(p["year2"]["mean_A_unweighted"]),
            "mean_BC_unweighted": float(p["year2"]["mean_BC_unweighted"]),
            "mean_BC_weighted": float(p["year2"]["mean_BC_weighted"]),
            "composition_effect_A_to_BC": float(
                p["year2"]["composition_effect_A_to_BC"]
            ),
            "weighting_effect_BC": float(p["year2"]["weighting_effect_BC"]),
        }
        for sid, p in panels.items()
    }
    equal_a = float(np.mean([c["mean_A_unweighted"] for c in composition.values()]))
    return {
        "year2_primary_BC": {
            "equal_panel_unweighted_mean_cohort_A": equal_a,
            "composition_effect_equal_panel_unweighted_A_to_BC": l1 - equal_a,
            "L0_person_pooled_unweighted": l0,
            "L1_equal_panel_unweighted": l1,
            "L2_equal_panel_weighted_estimator_B": l2,
            "panel_aggregation_effect_L1_minus_L0": l1 - l0,
            "survey_weighting_effect_L2_minus_L1": l2 - l1,
            "total_L2_minus_L0": l2 - l0,
            "share_of_total_from_weighting": (l2 - l1) / (l2 - l0)
            if l2 != l0
            else None,
        },
        "composition_and_weighting_by_panel": composition,
        "interpretation": "the Phase 3 comparison of L2 with L0 mixed a panel-aggregation "
        "effect with the weighting effect; separated here on matched cohorts",
    }


def build_report(root: Path, eda: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "document": "phase4a_reconciliation",
        "scope": "aggregate clarification only; frozen EDA outputs are not modified",
        "accounting_identity": accounting_reconciliation(root),
        "weighting_decomposition": weighting_decomposition(eda),
        "price_index_reference_year": price_index.REFERENCE_YEAR,
    }
