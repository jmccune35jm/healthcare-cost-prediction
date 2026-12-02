"""Explicit tests of Phase 1 mathematical *conventions* clarified in Phase 2A.

These tests document behavior that was already implemented. They do not change
any public behavior; they pin down which outputs are measurements and which are
computational conventions for mathematically undefined cases.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from healthcare_cost.evaluation import (
    aggregate_error,
    aggregate_ratio_status,
    relative_aggregate_error,
)
from healthcare_cost.financial_risk.measures import (
    aggregate_expenditure,
    expected_shortfall,
    value_at_risk,
)
from healthcare_cost.statistics import (
    concentration_is_defined,
    gini_coefficient,
    lorenz_curve,
    top_k_share,
)


# ---------------------------------------------------------- zero-total concentration
@pytest.mark.parametrize("n", [1, 2, 5, 10])
def test_top_k_share_zero_total_is_k_over_n_convention(n: int) -> None:
    zeros = np.zeros(n)
    assert not concentration_is_defined(zeros)
    for k in range(n + 1):
        assert top_k_share(zeros, k) == k / n


def test_zero_total_conventions_are_indistinguishable_without_the_status_flag() -> None:
    all_zero = np.zeros(4)
    equal_positive = np.full(4, 7.0)
    # The numbers coincide ...
    assert top_k_share(all_zero, 2) == top_k_share(equal_positive, 2) == 0.5
    assert gini_coefficient(all_zero) == gini_coefficient(equal_positive) == 0.0
    # ... but only the second is an observed share.
    assert not concentration_is_defined(all_zero)
    assert concentration_is_defined(equal_positive)


def test_zero_total_lorenz_curve_is_the_diagonal() -> None:
    p, share = lorenz_curve(np.zeros(5))
    np.testing.assert_allclose(share, p)
    np.testing.assert_allclose(p, np.linspace(0.0, 1.0, 6))


def test_defined_status_requires_a_strictly_positive_total() -> None:
    assert concentration_is_defined([0.0, 0.0, 1e-12])
    assert not concentration_is_defined([0.0, 0.0])
    with pytest.raises(ValueError, match="nonnegative"):
        concentration_is_defined([1.0, -1.0])


def test_status_helper_does_not_change_existing_outputs() -> None:
    x = [0.0, 1.0, 3.0, 6.0]
    before = (top_k_share(x, 2), gini_coefficient(x))
    concentration_is_defined(x)
    assert (top_k_share(x, 2), gini_coefficient(x)) == before
    assert before[0] == pytest.approx(0.9)


# ----------------------------------------------------- relative aggregate error
def test_relative_aggregate_error_zero_over_zero_is_a_convention() -> None:
    assert relative_aggregate_error([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert aggregate_ratio_status([0.0, 0.0], [0.0, 0.0]) == "zero_over_zero"


def test_relative_aggregate_error_x_over_zero_is_undefined() -> None:
    assert math.isnan(relative_aggregate_error([0.0, 0.0], [1.0, 0.0]))
    assert aggregate_ratio_status([0.0, 0.0], [1.0, 0.0]) == "undefined"


def test_meaningful_zero_is_distinguished_from_the_convention() -> None:
    y = [10.0, 20.0]
    # A perfect aggregate forecast: a genuine zero relative error.
    assert relative_aggregate_error(y, [20.0, 10.0]) == 0.0
    assert aggregate_ratio_status(y, [20.0, 10.0]) == "defined"
    # The same numeric output 0.0 arises from the 0/0 convention.
    assert relative_aggregate_error([0.0], [0.0]) == 0.0
    assert aggregate_ratio_status([0.0], [0.0]) != "defined"


def test_ratio_status_respects_weights() -> None:
    # Zero weight on the only nonzero actual makes the weighted actual total zero.
    assert aggregate_ratio_status([5.0, 0.0], [0.0, 0.0], [0.0, 1.0]) == (
        "zero_over_zero"
    )
    assert aggregate_ratio_status([5.0, 0.0], [0.0, 2.0], [0.0, 1.0]) == "undefined"
    assert aggregate_ratio_status([5.0, 0.0], [0.0, 0.0], [1.0, 1.0]) == "defined"


def test_ratio_status_agrees_with_error_value() -> None:
    cases = [([0, 0], [0, 0]), ([0, 0], [3, 0]), ([2, 2], [1, 1]), ([2, 2], [4, 0])]
    for y, p in cases:
        status = aggregate_ratio_status(y, p)
        value = relative_aggregate_error(y, p)
        if status == "undefined":
            assert math.isnan(value)
        elif status == "zero_over_zero":
            assert value == 0.0
        else:
            assert value == pytest.approx(aggregate_error(y, p) / sum(y))


def test_ratio_status_rejects_negative_actuals() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        aggregate_ratio_status([-1.0, 2.0], [0.0, 0.0])


# --------------------------------- individual VaR/ES versus aggregate risk
def test_individual_var_is_not_the_aggregate_var() -> None:
    individual = [0.0, 100.0]  # equally likely single-person outcomes
    alpha = 0.7
    var_individual = value_at_risk(individual, alpha)
    sum_of_individual_vars = 2 * var_individual
    # Aggregate of two independent draws: outcomes 0, 100, 100, 200 equally likely.
    aggregate_outcomes = [a + b for a in individual for b in individual]
    var_aggregate = value_at_risk(aggregate_outcomes, alpha)
    assert var_individual == 100.0
    assert sum_of_individual_vars == 200.0
    assert var_aggregate == 100.0
    assert var_aggregate < sum_of_individual_vars


def test_expected_shortfall_does_not_aggregate_by_summation_under_independence() -> (
    None
):
    individual = [0.0, 100.0]
    alpha = 0.5
    es_individual = expected_shortfall(individual, alpha)
    aggregate_outcomes = [a + b for a in individual for b in individual]
    es_aggregate = expected_shortfall(aggregate_outcomes, alpha)
    assert es_individual == 100.0
    assert es_aggregate == pytest.approx(150.0)
    assert es_aggregate < 2 * es_individual


def test_weighted_individual_var_uses_person_weights_not_totals() -> None:
    values = [10.0, 20.0, 30.0]
    weights = [1.0, 1.0, 8.0]
    # Weighted cross-section: 80 % of the population has spending 30.
    assert value_at_risk(values, 0.5, weights) == 30.0
    # A weighted *total* is a different quantity entirely.
    assert aggregate_expenditure(values, weights) == 270.0
