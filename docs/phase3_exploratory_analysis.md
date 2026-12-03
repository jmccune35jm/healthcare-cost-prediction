# Phase 3: exploratory statistical analysis (development panels only)

Scope: HC-244 (Panel 26, 2021/2022) and HC-252 (Panel 27, 2022/2023). The sealed
holdout HC-257 is not extracted, parsed, inspected or summarized; the development
feature pipeline (`healthcare_cost.data.dev_frame`) refuses any other source before
any file is opened. No predictive model is fitted, no hyperparameter is searched, no
portfolio is simulated and nothing is frozen. Results are retrospective and
descriptive, and aggregate only (cells below 11 persons are suppressed with
complementary suppression, no maxima, no quantile above the 99th percentile, no
person-level records or identifiers).

## Order of work (pre-analysis discipline)

1. Amendment 001 finalized (annotated local tag `research-spec-v1-amendment-001`).
2. Analysis code and tests written and exercised on **synthetic** panels only.
3. `configs/exploratory_analysis_protocol.json` created and committed **before any
   real-data run** (canonical digest, code digest, authorized panels, cohorts,
   monetary units, statistics, feature policies, missingness conventions, plotting
   conventions, survey weighting, seeds (none), outputs, disclosure restrictions and
   prohibited activities).
4. One real-data run; the output audit rejected SHA-256 digests in the provenance
   block (nine or more consecutive decimal digits inside a hexadecimal digest) before
   anything was written. The audit now ignores whole 40/64-hex digests. This change is
   recorded in `configs/exploratory_analysis_protocol_addendum_001.json` (chained to
   the protocol digest, declares that no result had been seen) and committed before
   the successful run.
5. Report, figures and Markdown generated; interpretation written afterwards.

## Entry points

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -m healthcare_cost.analysis.protocol verify
.venv/bin/python -m healthcare_cost.analysis.run --authorize HC-244 --authorize HC-252
.venv/bin/python -m healthcare_cost.analysis.run --check    # regenerate and compare (rtol 1e-9)
```

Outputs: `reports/exploratory_analysis.json`, `reports/exploratory_analysis.md`,
eleven figures in `reports/figures/`, and `notebooks/01_exploratory_analysis.ipynb`
(presentation layer over the committed JSON; no outputs stored). The interpretation
text (`reports/exploratory_interpretation.md`) is a template whose numbers are filled
in from the report. Person-level frames exist only in memory.

## Method notes

* Primary monetary unit: constant 2024 dollars, each variable converted by its own
  reference calendar year (`amount x I_2024 / I_t`, BEA DHLTRG health index); nominal
  dollars are a sensitivity. Counts, scores, categories, weights and design codes are
  never price-adjusted.
* Reserved codes come from each panel's own SAS layout: -1 and -2 are structural,
  -7/-8/-9/-15 item missing; undocumented negatives (for example negative family
  income) are kept; a parse failure is coded -99. No imputation, no learned
  preprocessing.
* Concentration uses exact rational arithmetic. Risk measures are individual-level
  empirical measures (lower empirical VaR, Acerbi-Tasche expected shortfall); they are
  not portfolio risk measures.
* Survey results are descriptive only (equal-panel weighted mean, composite total,
  comparators); no variance estimate, no hypothesis test.
* The analysis uses no random numbers; runs are deterministic (byte-identical
  JSON, Markdown and PNG files on re-run on the same machine).

## Dependencies

pandas 3.1.2, SciPy 1.18.1, matplotlib 3.11.2 (runtime) and nbformat 5.11.1 (dev) on
numpy 2.5.5 and CPython 3.12.6; install lock `requirements-phase3.lock`. The frozen
`requirements.lock` (SHA-256 `829237ec…0424`) is unchanged.

## Limitations

* Retrospective cohorts; no prospective claim. Two panels give no trend inference.
* Primary B/C requires all five rounds (excludes entrants, decedents, non-completers).
* Total expenditure is not insurer-paid claims or employer liability.
* Listwise multicollinearity diagnostics rest on a small complete-case subset because
  of structural missingness; they are indicative only.
* Figure 1 (linear histograms) draws the open last bin as a thin vertical line.
* Synthetic validation of the code does not show validity for the real MEPS
  population. No claim of cryptographic signing; hosted CI has not run.
