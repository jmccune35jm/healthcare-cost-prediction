# Healthcare Cost Prediction & Financial Risk Modeling

A quantitative research study combining healthcare expenditure prediction,
actuarial statistics, econometrics, machine learning and financial risk modeling,
planned around prospective individual-level expenditure prediction and aggregate
financial forecasting from publicly available longitudinal survey data.

**This is a research project, not a production insurance pricing system.** It makes
no causal, regulatory-compliance or production-readiness claims, and uses no
employer data, proprietary data or protected health information.

## Status: Phase 1 (foundations)

Phase 1 contains **only pure mathematical utilities tested on synthetic inputs**,
plus governance documents. No empirical dataset has been downloaded, inspected or
modeled, and **there are no empirical results**. Hypotheses and the dataset
partition are provisional; see [`docs/research_protocol.md`](docs/research_protocol.md).

Proposed data (unverified, not yet used): AHRQ Medical Expenditure Panel Survey
(MEPS) panels - see [`docs/data_provenance.md`](docs/data_provenance.md).

## Contents

| Package | Purpose |
|---|---|
| `healthcare_cost.evaluation` | MAE, MSE/RMSE, signed bias, aggregate and relative aggregate error; interval coverage, width, pinball loss |
| `healthcare_cost.models` | two-part expected expenditure $p\cdot\mu$ and its aggregation |
| `healthcare_cost.statistics` | top-k share, Lorenz curve, Gini coefficient |
| `healthcare_cost.financial_risk` | aggregate expenditure, Value at Risk, Expected Shortfall, excess of loss |
| `healthcare_cost.governance` | bounded-thread/worker defaults |
| `healthcare_cost.data`, `.features` | intentionally empty until Phase 2 |

Definitions, conventions and derivations:
[`docs/mathematical_foundations.md`](docs/mathematical_foundations.md).
Other documents: [`docs/roadmap.md`](docs/roadmap.md),
[`docs/reproducibility.md`](docs/reproducibility.md).

## Setup

Requires CPython 3.12 (developed on python.org 3.12.6).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.lock
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
```

```bash
.venv/bin/python -m pip check
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python -m pytest
```

Parallelism and native-library threads are bounded to two by default
([details](docs/reproducibility.md)).

## Example (synthetic numbers)

```python
from healthcare_cost.financial_risk import expected_shortfall, value_at_risk

amounts = [0, 0, 0, 120, 450, 900, 2_000, 15_000]
value_at_risk(amounts, 0.9)  # 15000.0  (x_(ceil(8 * 0.9)) = x_(8))
expected_shortfall(amounts, 0.75)  # 8500.0  (mean of the top 2 of 8)
```

## Licence

Original code and documentation: MIT, see [`LICENSE`](LICENSE). Dataset terms are
separate, pending verification, and the MIT licence does not cover any dataset.
