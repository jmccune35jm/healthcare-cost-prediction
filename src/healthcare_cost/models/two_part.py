"""Two-part expenditure model mathematics.

Law of total expectation. Let ``Y >= 0`` be expenditure and ``D = 1{Y > 0}``.
Then, for covariates ``x``,

    E[Y | x] = P(D = 1 | x) * E[Y | D = 1, x] + P(D = 0 | x) * 0
             = p(x) * mu(x),

where ``p(x)`` is the probability of positive spending and ``mu(x)`` is the
conditional mean of *positive* expenditure. Here ``mu`` is a mean **on the
original (dollar) scale**; if a model for ``log Y | Y > 0`` is used, retransforming
to ``mu`` (smearing, distributional assumptions) is the estimator's job and is
out of scope for these pure functions.

These functions only combine supplied components. They fit nothing and make no
statement about which part-model is appropriate.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from healthcare_cost._validation import (
    FloatArray,
    as_vector,
    as_weights,
    check_same_length,
)
from healthcare_cost.financial_risk.measures import aggregate_expenditure


def expected_expenditure(
    p_positive: ArrayLike,
    mean_positive: ArrayLike,
) -> FloatArray:
    """Return ``p_positive * mean_positive`` elementwise.

    Parameters
    ----------
    p_positive
        Probabilities of positive spending, each in ``[0, 1]``.
    mean_positive
        Conditional means of positive expenditure, each finite and ``>= 0``. When
        ``p_positive == 0`` its value does not affect the product but must still
        be valid.
    """
    p = as_vector(p_positive, "p_positive")
    mu = as_vector(mean_positive, "mean_positive", nonnegative=True)
    check_same_length(p_positive=p, mean_positive=mu)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p_positive must lie in [0, 1]")
    return p * mu


def expected_total_expenditure(
    p_positive: ArrayLike,
    mean_positive: ArrayLike,
    sample_weight: ArrayLike | None = None,
) -> float:
    """Aggregate expected expenditure ``sum_i w_i * p_i * mu_i``.

    Unweighted (``sample_weight=None``) gives the sample total of conditional
    means; with weights it gives the weighted total. Linearity of expectation
    makes this the expected aggregate whatever the dependence between
    individuals; it says nothing about aggregate *variance*.
    """
    expected = expected_expenditure(p_positive, mean_positive)
    w = as_weights(sample_weight, expected.size)
    return aggregate_expenditure(expected, w)
