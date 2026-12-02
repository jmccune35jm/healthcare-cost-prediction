"""Inference utilities for frozen holdout predictions.

Everything here is mathematics validated on *synthetic* data.  Nothing in this
package reads, or is authorized to read, MEPS person-level records, and no
empirical inference is performed in Phase 2C.
"""

from healthcare_cost.inference.bootstrap import (
    BOOTSTRAP_SEED,
    N_FINAL_REPLICATES,
    REPLICATE_CHUNK,
    ClusterIndex,
    HypothesisResult,
    StatChunk,
    capture_difference_statistic,
    centered_p_value,
    mse_difference_statistic,
    percentile_interval,
    rmse_difference_statistic,
    run_hypothesis_family,
    studentized_interval,
    studentized_p_value,
)
from healthcare_cost.inference.multiplicity import holm_adjust, holm_reject

__all__ = [
    "BOOTSTRAP_SEED",
    "N_FINAL_REPLICATES",
    "REPLICATE_CHUNK",
    "ClusterIndex",
    "HypothesisResult",
    "StatChunk",
    "capture_difference_statistic",
    "centered_p_value",
    "holm_adjust",
    "holm_reject",
    "mse_difference_statistic",
    "percentile_interval",
    "rmse_difference_statistic",
    "run_hypothesis_family",
    "studentized_interval",
    "studentized_p_value",
]
