"""Healthcare cost prediction and financial risk modeling (research code).

Phase 1 provides pure mathematical utilities only. No empirical estimator,
dataset loader or fitted model exists in this package yet.
"""

# Must run before NumPy is imported anywhere in the process; see
# healthcare_cost.governance.runtime for details.
from healthcare_cost.governance.runtime import apply_thread_limits

apply_thread_limits()

__version__ = "0.1.0"
