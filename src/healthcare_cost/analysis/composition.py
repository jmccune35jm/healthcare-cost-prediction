"""Sample composition, eligibility impact and predictor missingness (aggregate only).

Descriptive statements about *who is in the analytic sample* and *which items are
missing*; no statement about the direction or size of selection bias is made.  A
missing value is classified by the documented reserved code of the variable's own
panel (see :mod:`healthcare_cost.data.dev_frame`): ``structural`` (inapplicable),
``item_missing`` (refused / don't know / not ascertained / cannot be computed), or
``valid`` (including a legitimate zero, reported separately as ``share_zero``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
import pandas as pd

from healthcare_cost.analysis import associations as assoc
from healthcare_cost.analysis import diagnostics as diag
from healthcare_cost.analysis import disclosure as dz
from healthcare_cost.data import cohorts_amendment as ca
from healthcare_cost.data.dev_frame import PanelFrame, code_kind

HOUSEHOLD_SIZE_BINS: Final = (
    ("1", 1, 1),
    ("2", 2, 2),
    ("3", 3, 3),
    ("4", 4, 4),
    ("5+", 5, 10**6),
)
DISTRIBUTION_VARIABLES: Final = ("SEX", "REGIONY1", "INSCOVY1", "UNINSY1", "RTHLTH1")


def eligibility_waterfall(panel: PanelFrame) -> dict[str, Any]:
    """Sequential and marginal impact of every eligibility rule (counts only)."""
    f = panel.flags
    n = len(f)
    r1 = f["longwt_positive"].to_numpy(bool)
    r2 = (f["yearind"] == 1).to_numpy()
    y1 = f["totexpy1_applicable"].to_numpy(bool)
    y2 = f["totexpy2_applicable"].to_numpy(bool)
    all5 = (f["all5rds"] == 1).to_numpy()
    died = (f["died"] == 1).to_numpy()
    base = r1 & r2
    a_mask = base & y1 & y2
    steps = {
        "entries_on_file": n,
        "R1_longwt_positive": int(r1.sum()),
        "R1_and_R2_yearind_1": int(base.sum()),
        "plus_totexpy1_applicable": int((base & y1).sum()),
        "cohort_A_plus_totexpy2_applicable": int(a_mask.sum()),
        "primary_BC_A_and_all5rds": int((a_mask & all5).sum()),
        "R7_sensitivity_A_and_(all5rds_or_died)": int((a_mask & (all5 | died)).sum()),
    }
    # marginal loss of each rule, holding all other rules of cohort A fixed
    marginal = {
        "lost_only_to_longwt_not_positive": int((~r1 & r2 & y1 & y2).sum()),
        "lost_only_to_yearind_not_1": int((r1 & ~r2 & y1 & y2).sum()),
        "lost_only_to_totexpy1_inapplicable": int((r1 & r2 & ~y1 & y2).sum()),
        "lost_only_to_totexpy2_inapplicable": int((r1 & r2 & y1 & ~y2).sum()),
        "A_members_lost_by_requiring_all5rds": int((a_mask & ~all5).sum()),
    }
    return {
        "sequential": {k: dz.safe_count(v) for k, v in steps.items()},
        "marginal": {k: dz.safe_count(v) for k, v in marginal.items()},
        "note": "counts of records; no inference about the direction of selection bias",
    }


def _distribution(values: np.ndarray, codes: np.ndarray) -> dict[str, Any]:
    n = values.size
    kinds = np.asarray([code_kind(int(c)) for c in codes], dtype=object)
    valid = np.isfinite(values)
    cats = sorted(set(values[valid].tolist()))
    if len(cats) > assoc.MAX_CATEGORIES:
        return {"too_many_categories": True}
    labels: list[str] = [str(assoc._label(c)) for c in cats]
    counts = [int(np.count_nonzero(valid & (values == c))) for c in cats]
    for name in ("structural", "item_missing", "parse_failure", "other"):
        k = int(np.count_nonzero(kinds == name))
        if k:
            labels.append(f"missing_{name}")
            counts.append(k)
    shown = dz.suppress_vector(counts)
    return {
        "n": dz.safe_count(n),
        "categories": {
            lab: {"n": s, "share": None if s is None else c / n}
            for lab, c, s in zip(labels, counts, shown, strict=True)
        },
    }


def composition_block(panel: PanelFrame, cohort: str) -> dict[str, Any]:
    """Persons, households, household size, age, sex, region, insurance, health status."""
    m = panel.mask(cohort)
    hh = panel.ids["household"].to_numpy()[m]
    persons = int(m.sum())
    per_household = np.bincount(np.unique(hh, return_inverse=True)[1])
    sizes = [
        int(np.count_nonzero((per_household >= lo) & (per_household <= hi)))
        for _, lo, hi in HOUSEHOLD_SIZE_BINS
    ]
    shown = dz.suppress_vector(sizes)
    out: dict[str, Any] = {
        "persons": dz.safe_count(persons),
        "households": dz.safe_count(int(per_household.size)),
        "eligible_persons_per_household": {
            label: {"households": s}
            for (label, _, _), s in zip(HOUSEHOLD_SIZE_BINS, shown, strict=True)
        },
    }
    feats, codes = panel.features, panel.codes
    if "AGEY1X" in feats:
        age = feats["AGEY1X"].to_numpy()[m]
        labels = assoc.age_band_labels(age)
        order = [f"{lo}-{hi}" if hi < 200 else f"{lo}+" for lo, hi in assoc.AGE_BANDS]
        counts = [int(np.count_nonzero(labels == lab)) for lab in order] + [
            int(np.count_nonzero(labels == "missing"))
        ]
        shown = dz.suppress_vector(counts)
        out["age_band"] = {
            lab: {"n": s, "share": None if s is None else c / persons}
            for lab, c, s in zip([*order, "missing"], counts, shown, strict=True)
        }
        valid_age = age[np.isfinite(age)]
        out["age"] = {
            "mean": float(valid_age.mean()) if valid_age.size else None,
            "quantiles": dz.safe_quantiles(valid_age, (0.05, 0.25, 0.50, 0.75, 0.95)),
        }
    for name in DISTRIBUTION_VARIABLES:
        if name in feats:
            out[name] = _distribution(
                feats[name].to_numpy()[m], codes[name].to_numpy()[m]
            )
    return out


def predictor_missingness(
    panel: PanelFrame, cohort: str, names: Sequence[str]
) -> dict[str, Any]:
    """State shares and reserved-code frequencies for the named predictors."""
    m = panel.mask(cohort)
    cols = [n for n in names if n in panel.features.columns]
    codes = panel.codes.loc[m, cols]
    per_variable: dict[str, Any] = {}
    reserved: dict[str, Any] = {}
    age = panel.features["AGEY1X"].to_numpy()[m] if "AGEY1X" in panel.features else None
    for name in cols:
        prof = diag.variable_profile(
            panel.features[name].to_numpy()[m], codes[name].to_numpy()
        )
        per_variable[name] = {
            "state_share": prof["state_share"],
            "share_zero_among_valid": prof.get("share_zero"),
        }
        values = codes[name].to_numpy()
        freq = {
            str(int(c)): dz.safe_count(int(np.count_nonzero(values == c)))
            for c in sorted(set(values[values != 0].tolist()))
        }
        if freq:
            reserved[name] = freq
        structural = np.asarray([code_kind(int(v)) == "structural" for v in values])
        if age is not None and structural.mean() >= 0.01:
            young = np.isfinite(age) & (age < 18)
            old = np.isfinite(age) & (age >= 18)
            per_variable[name]["structural_share_age_under_18"] = (
                float(structural[young].mean()) if young.sum() >= dz.MIN_CELL else None
            )
            per_variable[name]["structural_share_age_18_plus"] = (
                float(structural[old].mean()) if old.sum() >= dz.MIN_CELL else None
            )
    any_nonvalid = (codes.to_numpy() != 0).any(axis=1)
    return {
        "n_variables": len(cols),
        "persons_with_at_least_one_nonvalid_predictor": float(any_nonvalid.mean())
        if any_nonvalid.size
        else None,
        "per_variable": per_variable,
        "reserved_code_frequencies": reserved,
        "undocumented_negative_values_kept_as_legitimate": {
            k: dz.safe_count(v)
            for k, v in panel.undocumented_negative.items()
            if k in cols
        },
    }


def cross_panel_missingness(
    by_panel: Mapping[str, Mapping[str, Any]], first: str, second: str
) -> dict[str, Any]:
    """Item-missing share differences (second minus first panel), in percentage points."""
    a = by_panel[first]["per_variable"]
    b = by_panel[second]["per_variable"]
    diffs: dict[str, float] = {}
    for name in sorted(set(a) & set(b)):
        x = a[name]["state_share"].get("item_missing")
        y = b[name]["state_share"].get("item_missing")
        if x is not None and y is not None:
            diffs[name] = 100.0 * (y - x)
    ranked = sorted(diffs.items(), key=lambda kv: -abs(kv[1]))[:15]
    return {
        "metric": f"item_missing share, {second} minus {first}, percentage points",
        "n_variables_compared": len(diffs),
        "largest_absolute_differences": dict(ranked),
    }


def eligible_flags(panel: PanelFrame) -> pd.DataFrame:
    return panel.cohorts[[ca.COHORT_A, ca.COHORT_BC_PRIMARY]]
