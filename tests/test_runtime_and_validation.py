"""Thread bounds, worker resolution and shared validation helpers."""

import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from healthcare_cost import _validation as v
from healthcare_cost.governance.runtime import (
    DEFAULT_MAX_WORKERS,
    THREAD_ENV_VARS,
    apply_thread_limits,
    resolve_n_jobs,
)

SRC = Path(__file__).resolve().parents[1] / "src"


class TestThreadLimits:
    def test_defaults_to_two(self):
        assert DEFAULT_MAX_WORKERS == 2
        env: dict[str, str] = {}
        result = apply_thread_limits(environ=env)
        assert set(result) == set(THREAD_ENV_VARS)
        assert all(value == "2" for value in env.values())
        assert result == env

    def test_existing_values_are_respected(self):
        env = {"OMP_NUM_THREADS": "1"}
        apply_thread_limits(environ=env)
        assert env["OMP_NUM_THREADS"] == "1"
        assert env["OPENBLAS_NUM_THREADS"] == "2"

    def test_custom_bound(self):
        env: dict[str, str] = {}
        apply_thread_limits(4, environ=env)
        assert env["MKL_NUM_THREADS"] == "4"

    @pytest.mark.parametrize("bad", [0, -1])
    def test_invalid_bound_value(self, bad):
        with pytest.raises(ValueError, match="at least 1"):
            apply_thread_limits(bad, environ={})

    @pytest.mark.parametrize("bad", [True, 2.0, "2"])
    def test_invalid_bound_type(self, bad):
        with pytest.raises(TypeError, match="integer"):
            apply_thread_limits(bad, environ={})

    def test_importing_package_bounds_threads_in_a_fresh_interpreter(self):
        env = {k: val for k, val in os.environ.items() if k not in THREAD_ENV_VARS}
        env["PYTHONPATH"] = str(SRC)
        env["OPENBLAS_NUM_THREADS"] = "1"  # explicit user choice must survive
        code = (
            "import os, healthcare_cost;"
            "print(*[os.environ[k] for k in "
            "('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',"
            "'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')])"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        assert out == ["2", "1", "2", "2", "2"]

    def test_governance_runtime_does_not_import_numpy(self):
        env = {k: val for k, val in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = str(SRC)
        code = (
            "import sys, healthcare_cost.governance.runtime;"
            "print('numpy' in sys.modules)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert out == "False"


class TestResolveNJobs:
    def test_default(self):
        assert resolve_n_jobs() == 2
        assert resolve_n_jobs(None) == 2

    def test_explicit_override_is_honoured(self):
        assert resolve_n_jobs(1) == 1
        assert resolve_n_jobs(8) == 8

    @pytest.mark.parametrize("bad", [0, -1, -2])
    def test_non_positive(self, bad):
        with pytest.raises(ValueError, match="positive integer"):
            resolve_n_jobs(bad)

    @pytest.mark.parametrize("bad", [True, 2.0, "2"])
    def test_type(self, bad):
        with pytest.raises(TypeError, match="integer"):
            resolve_n_jobs(bad)


class TestValidationHelpers:
    def test_as_vector_returns_float64_copy(self):
        src = np.array([1, 2, 3])
        out = v.as_vector(src, "x")
        assert out.dtype == np.float64
        out[0] = 99
        assert src[0] == 1

    def test_as_vector_accepts_lists_and_numpy_floats(self):
        np.testing.assert_array_equal(v.as_vector([1.5, 2], "x"), [1.5, 2.0])
        np.testing.assert_array_equal(
            v.as_vector(np.array([1], dtype=np.float32), "x"), [1.0]
        )

    @pytest.mark.parametrize(
        "bad", [[1 + 2j], ["1"], [None], [True], np.array([1], dtype=object)]
    )
    def test_as_vector_rejects_non_real(self, bad):
        with pytest.raises(TypeError, match="real numeric"):
            v.as_vector(bad, "x")

    def test_as_weights_none_gives_unit_weights(self):
        np.testing.assert_array_equal(v.as_weights(None, 3), [1, 1, 1])

    def test_exact_fraction_uses_decimal_representation(self):
        assert v.as_exact_fraction(0.07, "a") == Fraction(7, 100)
        assert v.as_exact_fraction(0.95, "a") == Fraction(19, 20)
        assert v.as_exact_fraction(1e-05, "a") == Fraction(1, 100000)
        assert v.as_exact_fraction(np.float64(0.29), "a") == Fraction(29, 100)
        assert v.as_exact_fraction(1, "a") == Fraction(1)
        assert v.as_exact_fraction(np.int64(3), "a") == Fraction(3)
        assert v.as_exact_fraction(Fraction(1, 3), "a") == Fraction(1, 3)

    def test_exact_fraction_rejections(self):
        with pytest.raises(TypeError):
            v.as_exact_fraction(True, "a")
        with pytest.raises(TypeError):
            v.as_exact_fraction("0.5", "a")
        with pytest.raises(ValueError, match="finite"):
            v.as_exact_fraction(math.inf, "a")

    def test_weighted_sum_is_order_independent(self):
        values = np.array([1e16, 1.0, -1e16, 3.0])
        ones = np.ones(4)
        assert v.weighted_sum(values, ones) == v.weighted_sum(values[::-1], ones[::-1])
        assert v.weighted_sum(values, ones) == 4.0
