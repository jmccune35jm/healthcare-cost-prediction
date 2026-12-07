"""Test-infrastructure helpers for the cross-platform engineering tests (Phase 8B-R1).

Nothing here touches scientific, protocol or executor code.  The helpers only decide
which *test-side* comparison applies on which platform:

* the original scientific reference environment is macOS arm64: frozen artifacts,
  committed figures and the committed synthetic-validation reports were all produced
  there, and every exact (byte / digest) comparison is unchanged on it;
* on any other platform (hosted Linux CI) the same behaviours are exercised against
  platform-local synthetic fixtures (see ``platform_fixtures.py``) and decoded-pixel
  figure comparisons (see ``figure_compare.py``).

Set ``HC_TEST_FORCE_PLATFORM_LOCAL=1`` to run the non-reference code paths on the
reference machine as well (used to verify the platform-local fixtures without a Linux
host).
"""

from __future__ import annotations

import os
import platform
import sys
import uuid

REFERENCE_SYSTEM = "darwin"
REFERENCE_MACHINE = "arm64"
FORCE_ENV = "HC_TEST_FORCE_PLATFORM_LOCAL"


def is_reference_environment() -> bool:
    """True on the original macOS arm64 scientific execution environment."""
    return (
        sys.platform == REFERENCE_SYSTEM
        and platform.machine().lower() == REFERENCE_MACHINE
    )


def use_platform_local_paths() -> bool:
    """True when the platform-local (non-reference) test paths apply."""
    return bool(os.environ.get(FORCE_ENV)) or not is_reference_environment()


_DIGIT_TO_LETTER = str.maketrans("0123456789", "ghijklmnop")


def identifier_safe_run_id(prefix: str = "_test_") -> str:
    """A unique run id that can never look like a person identifier.

    The aggregate disclosure audit (``analysis.disclosure``) rejects any string value
    that contains nine or more consecutive digits.  A random hexadecimal suffix holds
    such a run by chance in about 2% of draws, which made a synthetic-evaluation test
    fail intermittently on every platform.  Mapping the decimal digits of the suffix
    to letters keeps the id unique (16**10 values) and removes the chance event; the
    audit itself is unchanged and still rejects long digit strings (tested in
    ``test_phase8b_r1_crossplatform.py``).
    """
    return prefix + uuid.uuid4().hex[:10].translate(_DIGIT_TO_LETTER)
