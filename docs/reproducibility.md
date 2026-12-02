# Reproducibility

## Environment

| Component | Version | Notes |
|---|---|---|
| Python | 3.12.6 (python.org framework build, arm64, Clang 13.0.0) | `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12`; CI pins the same patch version |
| OS used for development | macOS 12.5.1 (arm64) | |
| Virtual environment | project-local `.venv/` (git-ignored) | independent of every other project; no global Python or shell setting is modified |
| pip in `.venv` | 24.2 | bundled with python.org 3.12.6; not pinned by the lock |
| numpy | 2.5.5 | only runtime dependency |
| pytest | 9.2.0 | dev |
| ruff | 0.17.6 | dev: lint and format |
| setuptools | 84.2.1 | dev: build backend for `pip install -e .` with `--no-build-isolation`, so the backend is hash-pinned too |
| iniconfig / packaging / pluggy / Pygments | 2.3.1 / 26.4 / 1.7.0 / 2.21.0 | transitive (pytest) |

Dependency policy: start minimal and add a library only when a phase demonstrably
needs it. pandas, SciPy, statsmodels, scikit-learn and matplotlib were
**evaluated for availability only** (not added): a binary-only dry-run resolution
for CPython 3.12 resolved all of them together with NumPy and pytest/Ruff to one
version set on both macOS arm64 (`macosx_12_0_arm64`) and Linux x86-64
(`manylinux_2_17/2_28`), e.g. pandas 3.1.2, SciPy 1.18.1, statsmodels 0.15.0,
scikit-learn 1.9.1, matplotlib 3.11.2. These versions are *candidates only*;
actual choices and any behavioural-change review (e.g. pandas major-version
changes) happen when each is first needed.

## Setup from scratch

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.lock
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
```

## Verification commands

```bash
.venv/bin/python -m pip check
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python -m pytest
```

## Dependency lock

`requirements.lock` is generated from `pyproject.toml` (runtime dependencies plus
the `dev` extra) by pip-tools 7.7.0 run from a scratch virtual environment that
lives **outside** the repository (so pip-tools is not a project dependency):

```bash
pip-compile pyproject.toml --extra dev --generate-hashes --allow-unsafe \
  --strip-extras --output-file requirements.lock
```

Every pin carries the SHA-256 of **all** distribution files PyPI lists for that
version, so the same lock serves macOS arm64 and Linux x86-64. Installation uses
`--require-hashes`.

Scope of verification of the lock:

* **macOS arm64 (macOS 12.5.1):** installed into `.venv`; `pip check`, Ruff and the
  full test suite run against it.
* **Linux x86-64 and macOS arm64 wheels:** `pip download --require-hashes
  --only-binary=:all:` for CPython 3.12 succeeded for every pin on both platform
  tags, so wheels exist and match the recorded hashes. NumPy resolves to a
  `manylinux_2_27/2_28` wheel, compatible with the Ubuntu 24.04 runner (glibc 2.39).
* **Not verified:** actually installing or running tests on Linux. The dependency
  graph was resolved on macOS; packages that are only needed on other operating
  systems via environment markers (e.g. Windows-only `colorama` for pytest) are
  deliberately absent. Windows is unsupported.

To regenerate after changing dependencies, rerun the command above, review the
diff, and rerun the verification commands.

## Bounded parallelism and threads

Project policy is at most **two** workers and **two** native threads by default.
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS` and `NUMEXPR_NUM_THREADS` default to 2 when
`healthcare_cost` is imported (existing values are respected), and
`healthcare_cost.governance.runtime.resolve_n_jobs()` returns 2 unless a positive
integer is supplied (non-positive values such as `-1` are rejected). The variables
must be set before NumPy is first imported; import `healthcare_cost` first, or
export them in the shell, as the CI workflow does.

## Continuous integration (`.github/workflows/ci.yml`)

Prepared locally; **it has not been run on GitHub-hosted runners, and no remote,
push or hosted execution exists.**

| Setting | Value | Basis |
|---|---|---|
| Runner | `ubuntu-24.04` (explicit, not `ubuntu-latest`) | listed in the `actions/runner-images` README; no `latest` label |
| Python | `3.12.6` via `actions/setup-python`, `check-latest: false` | `actions/python-versions` manifest lists 3.12.6 for `linux`/`x64`/`24.04` |
| `actions/checkout` | `3d3c42e5aac5ba805825da76410c181273ba90b1` (v7.0.1) | commit SHA taken from the tag via `git ls-remote`; lightweight tag |
| `actions/setup-python` | `6d4fd22b20465ccc0f7354476588e8df7c9ca0e0` (v7.1.0) | same method |
| Checkout options | `fetch-depth: 0`, `persist-credentials: false` | |
| Permissions | `contents: read` | no write scopes, no secrets |
| Steps | hash-pinned install, `pip check`, `ruff check`, `ruff format --check`, `pytest` | |

The workflow downloads no empirical data, fits no research model, scores no
holdout and uploads no artifacts. The SHAs and manifest entry were checked on
2 Dec 2026 and should be re-verified when the workflow is first executed or the
actions are updated.

## Randomness and determinism

The mathematical utilities are deterministic; ties are broken by fixed rules
(`mathematical_foundations.md`). Tests that use random synthetic vectors seed
`numpy.random.default_rng` explicitly. Future stochastic work must carry
explicit seeds recorded in configuration.

## Data and artifacts

No data are part of Phase 1. Raw and processed data, person-level outputs, model
binaries and arrays are git-ignored by design (`.gitignore`); see
`data_provenance.md`.
