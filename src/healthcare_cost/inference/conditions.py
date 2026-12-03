"""Predefined inferential conditions and multiplicity handling (amendment 001, final).

Everything here is fixed *before* any holdout access.  The conditions decide
whether a comparison may carry a formal rejection claim; they never select a
different inference method.  A comparison that fails any condition is reported
descriptively and enters the Holm family with the non-rejecting placeholder
``p = 1`` (the family is never shrunk).

The thresholds are prespecified conventions chosen conservatively relative to the
validated synthetic range (design df about 105 to 143, up to 13 percent
single-PSU strata); they are **not** simulation-calibrated and the design-df
threshold alone is not evidence of validity.

H4 is a prespecified *descriptive* expenditure-capture question: the fixed-top-k
linearized procedure does not account for uncertainty in the sample-dependent
ranking cutoff, so H4 never yields a formal rejection claim.  Its multiplicity
placeholder is ``1`` and is not an empirically estimated p-value.

Nothing in this module reads data; it is exercised on synthetic input only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from healthcare_cost.inference import amendment_methods as am
from healthcare_cost.inference.multiplicity import holm_adjust

FloatArray = NDArray[np.float64]

ALPHA: Final = 0.05
HYPOTHESES: Final = ("H1", "H2", "H3", "H4")
FORMAL_HYPOTHESES: Final = ("H1", "H2", "H3")
DESCRIPTIVE_ONLY: Final = ("H4",)

MIN_DESIGN_DF: Final = 100
MAX_SINGLE_PSU_STRATUM_FRACTION: Final = 0.15
MAX_LONELY_SCALE: Final = 1.25
MAX_LOO_SHIFT_IN_SE: Final = 0.5
MAX_PSU_VARIANCE_SHARE: Final = 0.10
PLACEHOLDER_P_VALUE: Final = 1.0

CONDITION_CODES: Final = (
    "C1_denominator_positive_and_finite",
    "C2_statistic_finite",
    "C3_variance_finite_and_positive",
    "C4_design_df_at_least_minimum",
    "C5_single_psu_strata_fraction_within_range",
    "C6_lonely_psu_scale_within_range",
    "C7_max_leave_one_psu_out_shift_within_range",
    "C8_max_psu_variance_share_within_range",
    "C9_p_value_computed_in_unit_interval",
)

POLICY_RECORD: Final[dict[str, Any]] = {
    "min_design_df": MIN_DESIGN_DF,
    "max_single_psu_stratum_fraction": MAX_SINGLE_PSU_STRATUM_FRACTION,
    "max_lonely_scale": MAX_LONELY_SCALE,
    "max_leave_one_psu_out_shift_in_standard_errors": MAX_LOO_SHIFT_IN_SE,
    "max_psu_share_of_variance": MAX_PSU_VARIANCE_SHARE,
    "p_value_placeholder": PLACEHOLDER_P_VALUE,
    "alpha": ALPHA,
    "condition_codes": list(CONDITION_CODES),
}


@dataclass(frozen=True)
class ConditionReport:
    """Outcome of the prespecified conditions for one comparison."""

    passed: bool
    failed: tuple[str, ...]
    measures: Mapping[str, float | int | None]
    p_value: float | None = field(default=None)

    @property
    def formal_inference_allowed(self) -> bool:
        return self.passed


def _influence(
    n_totals: FloatArray, d_totals: FloatArray, structure: am.SurveyStructure
) -> tuple[float, float]:
    """(max leave-one-PSU-out shift in standard errors, max PSU variance share)."""
    n_sum, d_sum = float(n_totals.sum()), float(d_totals.sum())
    theta = n_sum / d_sum
    z = am.ratio_scores(n_totals, d_totals, theta)
    variance = float(am.stratified_sum_of_squares(z, structure))
    se = math.sqrt(variance)
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = (n_sum - n_totals) / (d_sum - d_totals)
    loo = np.where(d_sum - d_totals > 0, loo, theta)
    shift = float(np.max(np.abs(loo - theta)) / se)
    n_h = structure.n_psu_in_stratum
    sums = np.add.reduceat(z, structure.starts)
    centered = z - np.repeat(sums / n_h, n_h)
    factor = np.repeat(np.where(n_h > 1, n_h / np.maximum(n_h - 1, 1), 0.0), n_h)
    share = float(np.max(factor * centered**2 * structure.lonely_scale) / variance)
    return shift, share


def assess_conditions(
    n_totals: FloatArray, d_totals: FloatArray, structure: am.SurveyStructure
) -> ConditionReport:
    """Evaluate every prespecified condition for a paired-difference comparison.

    ``n_totals``/``d_totals`` are the PSU totals of the paired squared-error
    difference and of the person count (see :mod:`amendment_methods`).  Any
    numerical failure is reported as a failed condition, never raised.
    """
    failed: list[str] = []
    measures: dict[str, float | int | None] = {
        "n_psus": structure.n_psus,
        "n_strata": structure.n_strata,
        "design_df": structure.design_df,
        "single_psu_strata": structure.n_lonely,
        "single_psu_stratum_fraction": structure.n_lonely / structure.n_strata,
        "lonely_scale": structure.lonely_scale,
    }
    n_sum = float(np.sum(n_totals))
    d_sum = float(np.sum(d_totals))
    if not (math.isfinite(d_sum) and d_sum > 0):
        failed.append("C1_denominator_positive_and_finite")
    if not math.isfinite(n_sum) or "C1_denominator_positive_and_finite" in failed:
        failed.append("C2_statistic_finite")
        return ConditionReport(False, tuple(dict.fromkeys(failed)), measures)
    theta = n_sum / d_sum
    measures["theta"] = theta
    z = am.ratio_scores(n_totals, d_totals, theta)
    variance = float(am.stratified_sum_of_squares(z, structure))
    measures["variance"] = variance if math.isfinite(variance) else None
    p_value: float | None = None
    if math.isfinite(variance) and variance > 0:
        p_value = am.p_linearized_t(n_totals, d_totals, structure)
        shift, share = _influence(n_totals, d_totals, structure)
        measures["max_loo_shift_in_se"] = shift
        measures["max_psu_variance_share"] = share
        if not shift <= MAX_LOO_SHIFT_IN_SE:
            failed.append("C7_max_leave_one_psu_out_shift_within_range")
        if not share <= MAX_PSU_VARIANCE_SHARE:
            failed.append("C8_max_psu_variance_share_within_range")
    else:
        failed.append("C3_variance_finite_and_positive")
    if not math.isfinite(theta):
        failed.append("C2_statistic_finite")
    if structure.design_df < MIN_DESIGN_DF:
        failed.append("C4_design_df_at_least_minimum")
    if measures["single_psu_stratum_fraction"] > MAX_SINGLE_PSU_STRATUM_FRACTION:  # type: ignore[operator]
        failed.append("C5_single_psu_strata_fraction_within_range")
    if structure.lonely_scale > MAX_LONELY_SCALE:
        failed.append("C6_lonely_psu_scale_within_range")
    if p_value is None or not (math.isfinite(p_value) and 0.0 <= p_value <= 1.0):
        failed.append("C9_p_value_computed_in_unit_interval")
        p_value = None
    ordered = tuple(c for c in CONDITION_CODES if c in failed)
    return ConditionReport(not ordered, ordered, measures, p_value)


def family_p_values(
    reports: Mapping[str, ConditionReport | None],
) -> dict[str, float]:
    """Holm inputs: the real p-value only for H1-H3 that pass every condition.

    H4 and any H1-H3 comparison that fails (or is missing) receive the
    non-rejecting placeholder ``1``; the family always keeps four members.
    """
    out: dict[str, float] = {}
    for h in HYPOTHESES:
        report = reports.get(h) if h in FORMAL_HYPOTHESES else None
        if report is not None and report.passed and report.p_value is not None:
            out[h] = float(report.p_value)
        else:
            out[h] = PLACEHOLDER_P_VALUE
    return out


def decide_family(
    reports: Mapping[str, ConditionReport | None], alpha: float = ALPHA
) -> dict[str, dict[str, Any]]:
    """Holm decisions over the unchanged four-comparison family.

    The H4 entry never carries an estimated p-value: ``p_value`` is ``None`` and
    the placeholder is flagged as such.  A formal rejection claim is possible only
    for an H1-H3 comparison whose conditions all hold.
    """
    inputs = family_p_values(reports)
    adjusted = holm_adjust(inputs)
    out: dict[str, dict[str, Any]] = {}
    for h in HYPOTHESES:
        report = reports.get(h) if h in FORMAL_HYPOTHESES else None
        formal = report is not None and report.passed
        out[h] = {
            "mode": "formal" if formal else "descriptive",
            "p_value": report.p_value if formal and report is not None else None,
            "multiplicity_input": inputs[h],
            "placeholder": not formal,
            "holm_adjusted": adjusted[h] if formal else None,
            "reject": bool(formal and adjusted[h] <= alpha),
            "failed_conditions": [] if report is None else list(report.failed),
        }
    return out
