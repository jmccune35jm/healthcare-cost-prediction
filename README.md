# Healthcare Cost Prediction & Financial Risk Modeling

A quantitative research study combining healthcare expenditure prediction,
actuarial statistics, econometrics, machine learning and financial risk modeling,
planned around prospective individual-level expenditure prediction and aggregate
financial forecasting from publicly available longitudinal survey data.

**This is a research project, not a production insurance pricing system.** It makes
no causal, regulatory-compliance or production-readiness claims, and uses no
employer data, proprietary data or protected health information.

## Status: Phase 4A (model-development protocol and pipeline; synthetic validation only)

Phase 1 delivered pure mathematical utilities tested on synthetic inputs. Phases 2A-2D
verified data provenance, performed structural checks, froze the research design
([`docs/specification_freeze_v1.md`](docs/specification_freeze_v1.md)) and approved
inference amendment 001. Phase 3 is a **development-only, aggregate-only, exploratory**
analysis of Panels 26 and 27 ([`docs/phase3_exploratory_analysis.md`](docs/phase3_exploratory_analysis.md),
`reports/exploratory_analysis.md`). **No predictive model, hyperparameter search or
holdout result exists**: the holdout (HC-257) is sealed and unopened. Nothing in
Phase 3 confirms a hypothesis or freezes a decision; EDA-informed proposals for Phase 4A
are listed for human review in [`docs/phase3_proposed_decisions.md`](docs/phase3_proposed_decisions.md).
Hypotheses are fixed in the frozen specification; see
[`docs/research_protocol.md`](docs/research_protocol.md).

Phase 4A prepared, but did **not** run, the model-development pipeline
(`healthcare_cost.modeling`): preprocessing, nested household-grouped CV, model
adapters, metrics, checkpointing and a guarded real-data loader, all validated on
**synthetic** data only. The protocol
([`docs/model_development_protocol.md`](docs/model_development_protocol.md),
`configs/model_development_protocol_v1.json`) is **PROPOSED**, not frozen: four
choices need your decision first
([`docs/research_spec_amendment_002_proposal.md`](docs/research_spec_amendment_002_proposal.md)).
No model has been fitted on MEPS records and HC-257 remains sealed. Synthetic
validation shows that the pipeline's mechanics behave as specified; it does not show
validity for the MEPS population.

Data: AHRQ Medical Expenditure Panel Survey (MEPS) longitudinal files (data are not committed) - see [`docs/data_provenance.md`](docs/data_provenance.md).

## Contents

| Package | Purpose |
|---|---|
| `healthcare_cost.evaluation` | MAE, MSE/RMSE, signed bias, aggregate and relative aggregate error; interval coverage, width, pinball loss |
| `healthcare_cost.models` | two-part expected expenditure $p\cdot\mu$ and its aggregation |
| `healthcare_cost.statistics` | top-k share, Lorenz curve, Gini coefficient |
| `healthcare_cost.financial_risk` | aggregate expenditure, Value at Risk, Expected Shortfall, excess of loss |
| `healthcare_cost.governance` | bounded-thread/worker defaults |
| `healthcare_cost.data` | MEPS ingestion, cohorts, registry and the development-only frame builder |
| `healthcare_cost.analysis` | Phase 3 aggregate-only exploratory analysis, disclosure rules, figures, protocol |
| `healthcare_cost.modeling` | Phase 4A model-development pipeline (synthetic-validated; real-data use blocked by a guard until the protocol is frozen and authorized) |
| `healthcare_cost.features` | intentionally empty until Phase 4 |

Definitions, conventions and derivations:
[`docs/mathematical_foundations.md`](docs/mathematical_foundations.md).
Other documents: [`docs/roadmap.md`](docs/roadmap.md),
[`docs/reproducibility.md`](docs/reproducibility.md).

## Setup

Requires CPython 3.12 (developed on python.org 3.12.6).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-phase4.lock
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
