"""Healthcare expenditure prediction and financial risk modeling (research code).

The package holds the study's mathematical utilities, data pipeline, model
development, predictive-distribution, aggregate-risk and final-holdout code, and the
governance and verification tools. It contains no data and no fitted models.
"""

# Must run before NumPy is imported anywhere in the process; see
# healthcare_cost.governance.runtime for details.
from healthcare_cost.governance.runtime import apply_thread_limits

apply_thread_limits()

__version__ = "1.0.0"
