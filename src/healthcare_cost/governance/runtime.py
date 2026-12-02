"""Bounded parallelism and numerical-library thread defaults.

Project policy: unless explicitly overridden, no more than two workers and no
more than two native (BLAS/OpenMP) threads are used.

This module deliberately does **not** import NumPy. Thread-count environment
variables are read by native libraries when they are first loaded, so they must
be set before ``numpy`` is imported. ``healthcare_cost/__init__.py`` calls
:func:`apply_thread_limits` first for that reason. If ``numpy`` has already been
imported by the time ``healthcare_cost`` is imported, the limits cannot take
effect for that process; export the variables in the shell (as the CI workflow
does) in that case.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

DEFAULT_MAX_WORKERS = 2

THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def apply_thread_limits(
    max_threads: int = DEFAULT_MAX_WORKERS,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Set thread-limit variables that are not already defined.

    Existing values are respected (``setdefault`` semantics), so a user or CI
    job can choose a different bound explicitly. Returns the values in effect
    for every variable in :data:`THREAD_ENV_VARS`.
    """
    if isinstance(max_threads, bool) or not isinstance(max_threads, int):
        raise TypeError("max_threads must be an integer")
    if max_threads < 1:
        raise ValueError("max_threads must be at least 1")
    env = os.environ if environ is None else environ
    for var in THREAD_ENV_VARS:
        env.setdefault(var, str(max_threads))
    return {var: env[var] for var in THREAD_ENV_VARS}


def resolve_n_jobs(n_jobs: int | None = None) -> int:
    """Return the worker count to use.

    ``None`` yields :data:`DEFAULT_MAX_WORKERS` (2). An explicit positive integer
    is honoured unchanged, so exceeding the default is always a deliberate
    choice. Non-positive values (including the scikit-learn style ``-1`` meaning
    "all cores") are rejected to keep parallelism bounded.
    """
    if n_jobs is None:
        return DEFAULT_MAX_WORKERS
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int):
        raise TypeError("n_jobs must be an integer or None")
    if n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer; -1/0 are not supported")
    return n_jobs
