# Research specification v1 — proposed amendment 001

**Status: PROPOSED. Not frozen, not approved, no freeze tag.** Awaiting human
review. Nothing here changes `configs/research_specification_v1.json`, its digest
or the `research-spec-v1` tag; this is a separate document.

| Item | Value |
| --- | --- |
| Parent specification digest | `114f2a421ac0683a26de3322962b7c5978ca82485ec3d811aaa673cccc380846` |
| Parent file sha256 | begins `aaca3d97…` |
| Parent tag / approved commit | `research-spec-v1` / `7c0f3eb3188be33224992a7d5b60c6b1728d52ee` |
| Amendment file | `configs/amendments/research_spec_v1_amendment_001_proposed.json` |
| Amendment digest | recorded in the file's `integrity.amendment_digest_sha256` |
| Validation prespecification digest | `4308268e34e22f4649f04afe794ddc0137742394122f972ed7d64b6eaf60d907` |
| Verifier | `python -m healthcare_cost.governance.amendment_integrity` |

No empirical expenditure value, threshold or model fit was computed in Phase 2D.
All inference evidence is synthetic; all eligibility evidence is aggregate counts.
HC-257 was not touched.

## 1. Affected decisions

| Decision | Original (v1) | Proposed revision |
| --- | --- | --- |
| D1 cohorts for B and C | `A and R7` primary; `A and ALL5RDS == 1` an existing sensitivity | `A and ALL5RDS == 1` primary; `A and R7` the sensitivity (roles exchanged, no new cohort) |
| D4 confirmatory inference | household-cluster bootstrap + mandatory Rao–Wu; "robust" needs both to reject | PSU-clustered stratified linearized t, Holm over H1–H4; household bootstrap and person-level Rao–Wu become reported sensitivities |
| D5 cross-validation | 5 outer / 3 inner household folds | unchanged and primary; PSU-grouped sensitivity added |
| D6 lonely PSU | `average` rule, secondary variance only | rule unchanged; the same factor enters the confirmatory variance |

Unaffected: model families, the 12-configuration limit, outcomes, thresholds,
hypothesis definitions, the Holm family (m = 4), the price-index contents.

## 2. Survey eligibility

**Estimand A (unweighted)** is unchanged: `YEARIND == 1 and LONGWT > 0 and TOTEXPY1
applicable and TOTEXPY2 applicable`.

**Estimands B and C (weighted)** become `A and ALL5RDS == 1`. AHRQ documents a weighted
population only for `ALL5RDS == 1` (6,295 cases / 311.5 million for Panel 26; 7,812
cases / 316.7 million for Panel 27). The v1 cohort adds second-year decedents, for
whom no weighted population is documented. The v1 definition is retained as the
sensitivity `BC_R7_sensitivity_v2` (it equals the v1 cohort exactly).

**Did adding the A restrictions to `ALL5RDS == 1` introduce an undocumented
restriction?** No. The guard decomposition (aggregate counts only) shows no
`ALL5RDS == 1` person fails `YEARIND == 1`, `LONGWT > 0` or the expenditure
applicability guard, and the result equals the AHRQ-documented cases and weight
totals in both development panels:

| Panel | ALL5RDS = 1 | + YEARIND = 1 | + LONGWT > 0 | + applicability (= primary) | LONGWT total (M) | documented |
| --- | --- | --- | --- | --- | --- | --- |
| HC-244 (Panel 26) | 6,295 | 6,295 | 6,295 | 6,295 | 311.540 | 6,295 / 311.5 |
| HC-252 (Panel 27) | 7,812 | 7,812 | 7,812 | 7,812 | 316.722 | 7,812 / 316.7 |

The primary weighted cohort therefore represents the documented `ALL5RDS == 1`
population, and no restricted-estimand wording is needed. (It still depends on
future events — participation in all five rounds — so it is a retrospective
population, as before.)

Structural counts, pooled over HC-244 and HC-252 (persons / households):

| Cohort | Persons | Households |
| --- | ---: | ---: |
| `A_R3` (unweighted primary, unchanged) | 14,688 | 7,335 |
| `BC_ALL5RDS_primary_v2` | 14,107 | 7,242 |
| `BC_R7_sensitivity_v2` (= v1 B/C cohort) | 14,235 | 7,302 |
| `A_not_BC_primary_v2` (common-population stratum) | 581 | 518 |
| secondary payer, base `A_R3` | 8,554 | 4,567 |
| secondary payer, base primary | 8,294 | 4,531 |
| secondary payer, base R7 sensitivity | 8,326 | 4,551 |

Secondary payer = base cohort and `PRVEVY1 == 1` and applicable `TOTPRVY2`
(D3, unchanged). The primary cohort has 364 pooled PSU cells in 105 strata with no
single-PSU stratum; `A_not_BC_primary_v2` has 16 single-PSU strata, which is one
reason it is reported as a flagged stratum rather than analysed alone.

**Common-population comparison.** Differences between the unweighted (A) and
weighted (B/C) results are decomposed on the same persons: the 581 persons in A but not
in the primary weighted cohort are reported as their own stratum, so a change in the
cohort is not mistaken for a weighting effect.

## 3. Inference under PSU dependence

### 3.1 Why the Phase 2C rules cannot stand

Phase 2C synthetic validation found null rejection near 10 % and 20 % for the
household bootstrap, 7 % and 11 % for Rao–Wu and 9–11 % for bootstrap-t under two
PSU-dependence levels. Holm cannot repair this: it controls the familywise error only
if the individual p-values are valid, and p-values that reject 10–20 % of true nulls
remain far too small after correction. The original report is preserved unchanged.

### 3.2 Candidate procedures

| Id | Procedure | Justification |
| --- | --- | --- |
| `lin_t` | Stratified PSU-level Taylor linearization of the ratio θ = ΣN_c / ΣD_c; Student t with design df = #PSU − #strata; lonely-PSU `average` factor | the standard design-based variance of a ratio under stratified cluster sampling; a t reference accounts for the finite number of PSUs |
| `wild` | Stratified Rademacher wild-cluster multiplier on PSU scores, null imposed (θ = 0), stratum-centered | respects the PSU as the independent unit; null imposition fixes the centering problem |
| `wild_t` | the same, studentized | tests whether studentization improves calibration |
| `rw_obs`, `rw_mean` | Rao–Wu rescaled PSU bootstrap on the fixed-set statistic, centered at the observed value or at the replicate mean | resampling analogue of the design; tests the centering choice |
| `hh_full`, `rw_full` | the Phase 2C household bootstrap and person-level Rao–Wu with full recomputation (ranks, ties, k, denominator) | reference rules, evaluated on identical samples |
| descriptive | effect sizes and intervals without a significance claim | the fallback if nothing is calibrated |

Because MSE and RMSE orderings coincide, H1–H3 use paired squared-error differences;
the reported effect remains the dollar RMSE improvement. H4 is a ranking functional:
the same ratio linearization is applied to the *capture difference*, not to squared
errors, with the top-k sets held fixed (k = ceil(0.05 n), ties by ascending index).
The person-level Rao–Wu with full recomputation was evaluated on the same samples as a
check on the fixed-set approximation.

### 3.3 Prespecified validation (all synthetic)

The design (candidates, scenarios, dependence structures, tails, nulls and
alternatives, seeds, replicate counts, acceptance criteria, selection rule) was hashed
and written to `reports/inference_amendment_design.json` before any run; every stage
re-derives and checks its digest.

* **Development** (6 scenarios, seeds from 2026120401, B = 499, 250/150/200 sims per
  truth) was used to select a method by a prespecified rule: type-I and T0
  familywise rates at most 0.075, then highest mean power, simplest method within 0.03
  of the best.
* **Final** (12 scenarios, 6 of them new, disjoint seeds from 2026120501, B = 999,
  600/200/400 sims for T0/T1/T2) tested only the development-selected method. Final
  results were not used to change the selection.
* **Truths.** T0 all four hypotheses null; T1 all alternatives; T2 partial null
  (H2 and H4 true nulls, H1 and H3 alternatives).
* **Scenarios** cover independent households, within-household dependence, shared PSU
  dependence (moderate and strong), unequal and equal household and PSU sizes,
  moderate/heavy/extreme lognormal tails (shape 1.0/1.6/2.2), tied rankings (20
  levels), sparse high-cost outcomes (60 % zeros, rare catastrophic values) and
  single-PSU strata. Design df ranges from about 105 to 143 with 5.4–7.5 thousand
  persons.
* **Acceptance.** A null cell passes if its rate is at most 0.065 *and* its Wilson 95 %
  upper bound at most 0.085; it hard-fails above 0.080. A group is calibrated if at
  least 90 % of null cells pass and none hard-fails. The same rule applies to
  familywise rates. Exactly 0.05 is not required and a single numerically-low rate is
  not accepted; every rate is reported with its Monte Carlo SE and Wilson interval.

### 3.4 Results

**Selection (development only):** `lin_t` for H1–H3 and for H4 (every candidate passed
the screen; all except `wild_t` were within 0.03 of the best power for H1–H3, and
`lin_t`, `rw_obs`, `rw_mean` and `rw_full` were within 0.03 for H4, so the prespecified
simplicity tie-break chose `lin_t`).

**Type-I error, final run** (rate per cell; MC SE ≤ about 0.010 per cell):

| Procedure | H1–H3, T0: mean / max (36 cells) | H4, T0: mean / max (12 cells) | H2, H4 nulls under T2: max |
| --- | --- | --- | --- |
| `lin_t` (selected) | 0.046 / 0.065 | 0.038 / 0.052 | 0.053 |
| household bootstrap (`hh_full`) | 0.042 / 0.063 | 0.054 / 0.073 | 0.078 |
| person Rao–Wu (`rw_full`) | 0.043 / 0.060 | 0.056 / 0.078 | 0.068 |

`lin_t` passed 47 of 48 H1–H3 null cells and 24 of 24 H4 null cells with no hard
failure (the one non-passing cell has an upper Wilson bound just above 0.085 at a
point estimate of 0.065). Under the final scenarios the household bootstrap was also
close to nominal for H1–H3, because the prespecified scenarios carry mild-to-moderate
clustering (median design effect 1.0–1.2).

**Supplementary, post hoc:** to check behaviour where clustering is strong, two
additional null scenarios were simulated (500 simulations each, B = 499, 299 for the
references; deviation disclosed — the design file said no scenarios would be added
after the final run, and this check cannot change the selection):

| Scenario (median design effect) | `lin_t` max type-I | `hh_full` max type-I | `rw_full` max type-I | `lin_t` T0 FWER | `hh_full` T0 FWER |
| --- | --- | --- | --- | --- | --- |
| strong PSU (1.27) | 0.052 | 0.078 | 0.074 | 0.030 | 0.042 |
| very strong PSU (1.71) | 0.044 | 0.102 | 0.070 | 0.024 | 0.058 |

The household bootstrap becomes anti-conservative as PSU dependence grows (10 % at
design effect 1.7) while `lin_t` does not. These scenarios still do not reach the
Phase 2C failure levels (10–20 %), which used stronger dependence; behaviour beyond a
design effect of about 1.7 is not established.

**Power** (T1; the alternatives are arbitrary effect sizes chosen to span the range,
so these are comparative, not predictions of real power). `lin_t` mean power across
the 12 scenarios: H1 0.49, H2 0.39, H3 0.23, H4 0.57 (200 simulations per cell, MC SE
about 0.035). It matches the household bootstrap (0.49, 0.39, 0.23, 0.59). H3 is
under-powered at the simulated effect size.

**Joint rejection of the Phase 2C robustness rule** (household bootstrap *and* Rao–Wu
both reject, Holm applied to each): the familywise rate is at most 0.018 under T0 and
0.023 under T2, but mean Holm power drops to H1 0.26, H2 0.19, H3 0.09 and H4 0.31.
The rule is conservative and costs about half the power; it is not needed once the
primary test is calibrated.

**Familywise error** (Holm at 0.05, four-comparison family): selected combination
under the global null T0, mean 0.027, max 0.047 (Wilson upper 0.067); under the
partial null T2, mean 0.017, max 0.033. All 24 familywise cells passed. The
reference rules were also below 0.05 (`hh_full` max 0.032 and `rw_full` max 0.042
under T0).

### 3.5 Proposed inference policy

**H1–H3.** Formal confirmatory inference is retained with `lin_t`.

* *Statistic.* θ = Σ_c N_c / Σ_c D_c over PSU totals; N_c = PSU total of
  (comparator squared error − candidate squared error), D_c = PSU count (estimand A is
  unweighted, as in v1).
* *Variance.* V = L_s Σ_h n_h/(n_h−1) Σ_j (z_hj − z̄_h)², z the linearized PSU
  scores; L_s the D6 `average` factor.
* *Reference.* Student t, df = #PSU − #strata; one-sided H: θ > 0.
* *Clustering unit.* the shared `(VARSTR, VARPSU)` cell; households are nested in it.
* *Null.* θ = 0 (equal MSE).
* *Effect size / CI.* dollar RMSE improvement is reported; the CI for θ is the t
  interval, and the RMSE-scale interval is the monotone transform
  √M_c − √(M_c − θ) at the observed comparator MSE, which ignores the variability of
  M_c and is descriptive and not separately validated.
* *Multiplicity.* Holm over H1–H4 using the same procedure's p-values; no simultaneous
  interval is claimed.
* *Interpretation.* conditional on the fitted models and development-time choices; it
  does not reflect refitting variability.
* *Known failure conditions.* few PSUs / many single-PSU strata; strongly unequal
  weights (validation is unweighted); a few observations dominating the squared-error
  difference; dependence across strata or time; model disagreement concentrated in a
  few PSUs.

**H4.** Formal inference is retained *conditionally*: the same linearized t applied to
the capture difference with fixed top-k sets. The rank cut-off is a function of the
predictions (fixed before outcomes are seen) and of n, so the plug-in is reasonable,
but it ignores the cut-off's sampling variability. The validation supports it in the
tested scenarios (ties, sparse high-cost outcomes, heavy tails) and the person-level
Rao–Wu (full recomputation of ranks, ties, k and the denominator) is retained as a
sensitivity — it was the more liberal of the two (max 0.078). It does not prove the
approximation for MEPS. Failure conditions: very small k, capture dominated by a few
persons, heavy ties at the top-k boundary, rankings that use evaluation outcomes.

**Household bootstrap and the conjunctive rule.** Retained only as a sample-conditional
descriptive sensitivity, never described as a complete complex-survey variance
estimator. The "robust" label stops being a confirmatory criterion; agreement with the
PSU test is reported as a flag.

**Secondary survey-weighted inference (B, C, secondary payer).** Descriptive; design-based
Taylor linearization over `(VARSTR, VARPSU)` with the `average` rule and the `centered`
sensitivity, and Rao–Wu for ranking/threshold statistics; D2 pooling unchanged. The
synthetic validation was unweighted, so performance with unequal LONGWT weights, pooled
panels and domains is **not established** and no confirmatory claim rests on it.

**Fallback.** If the design df of the confirmation panel is below 100 (the lower end of
the validated range, about 105, rounded down), the affected comparisons are reported as
prespecified descriptive analyses — effect sizes and intervals, no significance claim.
The rule uses design counts only, never outcomes, and does not require inspecting the
holdout in advance.

**Formal claims abandoned?** None are abandoned. The Phase 2C household/Rao–Wu
procedures can no longer be cited as giving nominal 5 % control. If the df rule or any
failure condition triggers, the affected comparison is downgraded to descriptive.

**Not claimed:** that synthetic validation proves validity for the actual MEPS
population.

## 4. Cross-validation sensitivity

* The primary design (5 outer / 3 inner household-grouped folds) is unchanged.
* Added: a PSU-grouped development sensitivity keyed on the shared `S<VARSTR>|U<VARPSU>`
  cell **without a panel component**, so a cell present in both panels is one group and
  is never split between training and evaluation.
* Folds are deterministic and outcome-independent: SHA-256 of
  `<seed>|<n_folds>|<cell key>` modulo `n_folds`; outer seed `2026120205`; inner seed
  `2026120205 × 10 + k` for outer fold `k`.
* Households are nested in cells (checked: 0 households span two cells in either
  development panel), so PSU grouping also keeps every household whole.
* Balance on the primary cohort (5 folds): 2,516–3,482 persons per fold (smallest /
  largest 0.72), 65–84 PSU cells per fold, 0 cells cross folds.
* A frozen-hyperparameter sensitivity is acceptable; any score from a run whose
  hyperparameters were selected on the full development sample is a post-selection
  descriptive diagnostic, never confirmatory. No model was fitted in Phase 2D.

## 5. Price-index metadata

`configs/price_index.json` carries `status: verified_retrieved_not_frozen`. The label
describes the file at retrieval time. Its effective status is **frozen through the
file hash pinned in `research-spec-v1`**: any content change, including a relabel,
changes the hash and breaks the freeze. The file is not modified.

## 6. Remaining limitations

* Synthetic validation shows calibration in the simulated scenarios only.
* The scenarios' PSU dependence is a modelling choice; the Phase 2C failure regime
  (10–20 %) was not reproduced and behaviour above a design effect of about 1.7 is
  unknown.
* Unweighted validation only; weighted estimands and domains are unvalidated.
* H4 ignores rank-cut-off variability.
* The holdout design structure is unknown and cannot be inspected; the df rule is the
  only guard.
* Monte Carlo error: 200 simulations per power cell (SE about 0.035) and 400–600 per
  null cell (SE about 0.009–0.013); no cell is exact.
* The lonely-PSU rule is a project choice, not an AHRQ procedure.
* Inference is conditional on the fitted models.

## 7. Governance

* New code only; the ten pinned modules and every artifact in v1's provenance are
  byte-identical (hashes recorded in the amendment and re-verified).
* The amendment is not registered in the specification manifest (the manifest records
  approved amendments only). Approval would add a separate approved amendment, update
  the manifest and create a new tag; none of that is done here.
* HC-257 remains sealed: its archive is untouched, no records are extracted, and the
  access policy denies parse and extract.
* No remote, no push, no new tag.
