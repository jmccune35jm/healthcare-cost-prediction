# Research specification freeze v1 (Phase 2C)

Status: **FROZEN** (initial research-design freeze), local annotated tag
`research-spec-v1`. Canonical digest (SHA-256, `integrity` block excluded):

`114f2a421ac0683a26de3322962b7c5978ca82485ec3d811aaa673cccc380846`

The frozen file is `configs/research_specification_v1.json`. The original proposed
specification (`configs/research_specification_proposed.json`, digest
`a45f36c4fdc4dbf85a71f651a188b1c8669f4ae67daf7e152f60903caa9536e4`) is preserved
byte for byte and recorded as superseded. This freeze contains **no empirical
statistic**: no expenditure summary, no realized percentile, no fitted model and no
holdout record. HC-257 remains sealed in its archive.

## 1. What is frozen and what is not

| Frozen now | Deferred to a later versioned protocol |
| --- | --- |
| Cohort definitions, applicability guards, structural counts | Hyperparameter grids and exact estimator classes (model-development protocol) |
| Dataset hashes, holdout restrictions, sealed state | Tweedie-power grid details, convergence rules, encoding specifics |
| Outcomes (TOTEXPY2; exploratory TOTPRVY2) and monetary policy | Parameter-uncertainty propagation for the financial-risk simulation (uncertainty protocol) |
| Feature policies and variable lists (54 / 51 / 35 / 65 / 68) | The final scoring script, the access-policy change that opens HC-257, and the holdout PSU-robustness run (final-holdout protocol) |
| Pooling estimators, lonely-PSU rule, fold construction, seeds, tuning budget | |
| H1-H5, Holm family, metrics, selection chain, high-cost conventions | |
| Inference procedure, 20,000 replicates, seed 2026120202, robustness label rule | |
| Frozen statistical code (SHA-256 per module) | |

`fully_specified` is therefore **false** by design; the freeze is the *initial
research-design freeze*, not a model-development, uncertainty-modeling or holdout
freeze. No ambiguity that would make the frozen content self-contradictory
remained at freeze time; the known limitations are recorded in the specification
and below.

## 2. Decisions

| | Resolution |
| --- | --- |
| D1 | R3 (+ TOTEXPY1/Y2 applicability) for estimand A; R7 (within A) for B/C; ALL5RDS-only and common-population analyses pre-specified |
| D2 | Equal panel weighting. Estimator A: composite totals with w = 0.5 LONGWT. Estimator B: equal-weighted mean of within-panel-normalized means. Pooled RMSE = sqrt(mean of panel MSEs). Proportional weighting descriptive only. No AHRQ pooling rule is claimed |
| D3 | TOTPRVY2 among PRVEVY1 = 1; exploratory; not conditioned on second-year coverage; zeros retained |
| D4 | Paired household-cluster bootstrap, centered one-sided p-values, B = 20,000, Holm at 0.05; mandatory Rao-Wu PSU robustness |
| D5 | scikit-learn and statsmodels approved (not installed); 5 outer / 3 inner household folds; at most 12 configurations per tuned family; 2 workers |
| D6 | Lonely PSU: average rule (secondary linearization variance), centered sensitivity |
| D7/D8 | Condition flags excluded from primary; age, sex, region in primary; demographic ablation; socioeconomic variables sensitivity-only; race, ethnicity, nativity, language fairness-audit-only |
| D9 | Fixed 25k/50k/100k constant-2024 dollars plus a development 95th-percentile threshold (lower empirical quantile, >=, training-fold-only in CV, frozen before the holdout) |

## 3. Known limitations carried into the freeze

* The household bootstrap is not a complete complex-survey variance estimator. In
  synthetic validation its one-sided type-I error is 3-6% when loss differentials
  are independent across households but 10% and 20% when they are positively
  dependent within PSUs; the Rao-Wu PSU analysis reduces this to 7% and 11% and
  does not remove it. A rejection is therefore labeled "robust" only if the PSU
  analysis also rejects.
* Power is low under very heavy-tailed outcomes (synthetic extreme-tail MSE power
  about 27%).
* R7 has no AHRQ-documented weighted population; only ALL5RDS = 1 does.
* The TOTEXP versus sum-of-sources discrepancy (at most four dollars) is
  **unresolved**; rounding is not asserted.
* Folds do not respect PSUs shared across households or panels.
* The retrospective design is not a real-time forecast; condition-flag timing is
  unresolved (hence sensitivity-only).

## 4. Integrity verification

```
python -m healthcare_cost.governance.spec_integrity verify [--check-git-tag]
```

The command recomputes the canonical digest; compares it with the digest stored in
the file, the digest pinned in `spec_integrity.py` and the manifest
(`configs/specification_manifest.json`); re-hashes every pinned file and frozen
statistical module; verifies the preserved proposed specification; verifies any
registered amendment; confirms the holdout is sealed in both the specification and
the access policy; and (with `--check-git-tag`) that the file equals its content in
the `research-spec-v1` tag. It exits non-zero on any failure. The tests cover edits
with and without recomputed digests, pinned-file and module changes, missing
files, and amendment rules.

## 5. Amendments

The frozen file is immutable. A change requires a **separate, versioned,
approved** amendment file under `configs/amendments/` that names the clause, the
change, the reason, the approving human and its own digest, bound to this
specification's digest; it is registered in the manifest with consecutive
sequence numbers. An amendment may not open the holdout; opening HC-257 needs its
own approved final-holdout protocol and a reviewed change to the access policy. A
change to a frozen statistical module without an amendment is detected by the
verification above. Regenerating the specification from changed inputs is refused
by the builder (it never overwrites the file).

## 6. Not done in Phase 2C

No EDA, empirical expenditure summaries, empirical 95th percentile, model fitting,
holdout access, remote, push, hosted CI or software release tag. The only tag is
the local annotated `research-spec-v1`.
