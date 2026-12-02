"""Model-related mathematics (no fitted models in Phase 1)."""

from healthcare_cost.models.two_part import (
    expected_expenditure,
    expected_total_expenditure,
)

__all__ = ["expected_expenditure", "expected_total_expenditure"]
