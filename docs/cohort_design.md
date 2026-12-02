# Cohort and Temporal Design (Phase 2A proposal; Phase 2B update in Sec. 8)

**Status: PROPOSED. Nothing in this document is frozen.** The partition below is
a recommendation for human review. It has not been implemented in code and no
person-level record has been opened to inform it.

Tags used throughout: **[VERIFIED-DOC]** stated in official AHRQ documentation
retrieved 2026-12-02; **[PROPOSED]** a recommended decision awaiting approval;
**[UNRESOLVED]** a question the documentation does not settle;
**[DEFERRED-2B]** a structural check to run in Phase 2B; **[FROZEN]** none.

Citations use the form *HC-xxx doc, Sec.* for the official documentation page
(`h<id>doc.shtml`/`.pdf`), *HC-xxx su* for the official SAS statements, and
*HC-xxx detail* for the AHRQ file-detail page. Documentation retrieval date:
**2026-12-02** (UTC 18:46:55). Section numbers are those printed in the
documentation tables of contents.

## 1. What the three candidate files are [VERIFIED-DOC]

| File | Title | Panel | Calendar years | Released | Persons (documented) | Variables | Record length |
|---|---|---|---|---|---|---|---|
| HC-244 | MEPS Panel 26 Longitudinal Data File | 26 | 2021-2022 | 2024-09-27 | 6,741 | 2,737 | 7,756 |
| HC-252 | MEPS Panel 27 Longitudinal Data File | 27 | 2022-2023 | 2025-09-26 | 8,292 | 2,648 | 7,499 |
| HC-257 | MEPS Panel 28 Longitudinal Data File | 28 | 2023-2024 | 2026-09-18 | 8,872 | 2,837 | 8,141 |

Sources: AHRQ catalog search record and file-detail pages (release dates, years);
*HC-244 doc Sec. C.2.0* (6,741 persons), *HC-252 doc Sec. C.2.0* (8,292),
*HC-257 doc Sec. C.2.0* (8,872); variable counts and record lengths from the
`INPUT` statements of each *su* file (parsed by `healthcare_cost.data.layout`).
All three IDs are correct and available; none was substituted.

Documented structure of one panel [VERIFIED-DOC]: five rounds over two calendar
years; "Year 1" (Y1) and "Year 2" (Y2) variables carry the suffixes `Y1`/`Y2`;
first-year values come from the first-year Full-Year Consolidated file (FYC) and
second-year values from the second-year FYC (*HC-257 doc Sec. C.2.1.1, Table 1*).
Round 3 straddles the year boundary: for most persons the Round 3 values come
from the *second-year* FYC (*HC-257 doc Sec. C.2.0, footnote 2*), i.e. Round 3 is
interviewed in Year 2.

Documented analytic-group counts (*Table 2, Sec. C.2.1.2* of each file)
[VERIFIED-DOC]; these are documentation figures, **not** counts observed by us:

| | Panel 26 (N=6,741) | Panel 27 (N=8,292) | Panel 28 (N=8,872) |
|---|---|---|---|
| YEARIND=1 (both years) | 6,579 | 8,109 | 8,709 |
| ALL5RDS=1 | 6,295 | 7,812 | 8,389 |
| DIED=1 | 155 | 149 | 149 |
| INST=1 | 21 | 31 | 26 |
| MILITARY=1 | 11 | 20 | 19 |
| ENTRSRVY=1 | 236 | 241 | 259 |
| LEFTUS=1 | 13 | 24 | 13 |
| OTHER=1 | 20 | 24 | 21 |

**Documentation inconsistency.** The *Table 2* column header in HC-244 and HC-252
reads "N=6,078", which matches neither panel (it appears to be copied from a
different panel). The tabulated counts and percentages are internally consistent
with each panel's own N (e.g. 6,579 / 6,741 = 97.60 %; 8,109 / 8,292 = 97.79 %).
We use the file-level N from *Sec. C.2.0* and treat the header as a typographical
error in the documentation. This is reported, not silently corrected.

**Independent observation from archive metadata only [VERIFIED-DOC vs.
observed].** The archive central directory reports uncompressed sizes of
52,296,678 / 62,198,292 / 72,244,696 bytes. Dividing by the documented record
length plus a two-byte CRLF terminator gives exactly 6,741 / 8,292 / 8,872
records, matching the documented N. No record was opened to obtain this.

## 2. Design alternatives

Notation: a *panel* supplies (predictors from Y1) -> (outcome in Y2). Outcome
years: Panel 26 -> 2022, Panel 27 -> 2023, Panel 28 -> 2024.

### Design A - adjacent panels

Development = Panel 26, validation = Panel 27, final holdout = Panel 28.

### Design B - multiple historical development panels, later validation/holdout

Development = pool of earlier panels, validation and holdout = later panels. With
only the three approved files, the earlier panels are limited to Panel 26 (a
single panel) unless Panels 24 (HC-225) and 25 (HC-234) are approved. The
recommended variant **B'** pools Panels 26 and 27 for development:

* Development = Panels 26 + 27 (pooled), model building by household-clustered
  cross-validation inside the pool, with a one-directional *temporal check*
  (train Panel 26, score Panel 27) used as a diagnostic of temporal degradation.
* Final holdout = Panel 28, scored once after all specifications are frozen.

### Design C - strictly non-overlapping calendar periods

Development and validation panels must not share any calendar year with each
other or with the holdout. Among released longitudinal files the only
disjoint triple is Panel 24 (2019-2020), Panel 26 (2021-2022), Panel 28
(2023-2024). This requires **Panel 24 (HC-225), which is not approved for
download**; Panel 27 is excluded entirely because it overlaps Panels 26 and 28.

## 3. Comparison

| Criterion | A | B' (recommended) | C |
|---|---|---|---|
| Person independence across sets | Different persons; panels drawn from different NHIS years **[UNRESOLVED]**: whether any household can recur across panels is not stated in the documentation and cannot be tested with public identifiers (`DUID` embeds the panel number and is encrypted) | Same as A within the pooled development set; household-clustered folds keep household members together **[PROPOSED]** | Same as A |
| Calendar overlap | Panels 26/27 share 2022; 27/28 share 2023 (Y2 of one = Y1 of the next) | Dev pool (2021-2023) and holdout (2023-2024) share 2023; Panels 26/27 share 2022 inside dev | None |
| Outcome-year ordering | 2022 < 2023 < 2024 (strict) | Dev outcomes 2022, 2023 < holdout outcome 2024 (strict) | 2020 < 2022 < 2024 (strict) |
| Predictor-period overlap | Holdout predictors (2023) coincide with validation outcome year (2023) | Holdout predictors (2023) coincide with Panel 27 outcome year (2023) | None |
| Interview timing | Same in all (Round 3 in Y2) | Same | Same; Panel 24 Round 5 is a longer cross-year round (*HC-225 doc, "Notable Changes from Previous Longitudinal Files"*) |
| Attrition | 98.2 % (P28) to 97.6 % (P26) of documented persons are in both years (YEARIND=1) | Same | Same; Panel 24 was extended to nine rounds (*HC-234 notice, Oct 2023*) which changes its round structure |
| Methodology/era changes | Pandemic response-rate and composition effects documented for 2019-2022 data, "recovering since 2023" (*HC-256 doc Sec. 3.1.2*): dev (2021-2022 outcomes/predictors) vs. holdout (2023-2024) straddle the recovery | Same shift; pooling P26+P27 mixes a pandemic-affected and a transitional panel | Panel 24 spans 2020, the most pandemic-disrupted year; phone-based collection concerns (*HC-234 notice*) |
| Variable harmonization | Names identical across the three panels for every registered variable (registry check); only labels' year digits differ | Same | Panel 24 not yet inspected **[DEFERRED-2B]** |
| Documented N for development | 6,741 persons (6,579 both years) | 15,033 persons (14,688 both years) | Panel 24 N not reviewed |
| Power for rare high-cost outcomes | Lowest: the top 1 % of ~6,500 is ~65 persons | Roughly 2.2x A | Depends on Panel 24 N |
| Variance-structure consistency | Panels >= 24 use `VARSTR`/`VARPSU` directly; no HC-036 needed (*HC-257 doc Sec. C.2.1.3, "Pooled Estimations"*) | Same | Same |
| Computational cost | Smallest | ~2x A; still small (records are ~8-9 thousand) | Needs a fourth file |
| Honest label of the holdout | Later-cohort holdout, retrospective | Later-cohort holdout, retrospective | Strict calendar separation, still retrospective |

## 4. "Out-of-time" language [PROPOSED]

Three distinct claims must not be conflated:

1. **Later-cohort holdout.** The holdout panel's outcome year (2024) is later
   than every development outcome year. This is satisfied by A and B'.
2. **Out-of-calendar-period.** No calendar year is shared between the data used
   to build a model and the holdout. Only Design C satisfies this; A and B' do
   not (2023 is the holdout's Y1 and a development outcome year).
3. **Strictly prospective evaluation.** A model is frozen *before* the outcome
   data exist. This is **not** satisfied by any design here: all outcome data
   were already published when the study started (HC-257 was released
   2026-09-18). The holdout evaluation is retrospective on a later cohort.

Reports must call the proposed design a *later-cohort temporal holdout* and must
not describe it as "prospective" or "fully out-of-time" unless Design C is
adopted (and even then only claim 2, not claim 3).

## 5. Recommendation [PROPOSED - not frozen]

**Recommend B'**: develop on Panels 26 + 27 (HC-244 + HC-252, pooled), hold out
Panel 28 (HC-257) untouched until specifications are frozen.

Trade-offs accepted:

* Panel 27 is no longer an untouched validation set; model selection uses
  household-clustered cross-validation within the pool plus the P26->P27 temporal
  check. This costs a clean validation panel but doubles development information
  and so improves feasibility for rare high-cost outcomes.
* The holdout shares calendar year 2023 with Panel 27's outcome year. Common
  2023 price and utilization shocks therefore appear on both sides; the design
  cannot separate "new cohort" from "adjacent year".
* Development data are pandemic-affected or transitional while the holdout is
  recovering (*HC-256 doc Sec. 3.1.2*). A performance gap between development
  and holdout can reflect that shift; it is reported as a limitation rather than
  attributed to model failure.

**Fallback / sensitivities:**

* **A** (strict one-panel-each chain) as the sensitivity for "no pooling": cheap
  and requires no new files.
* **C** as the sensitivity for strict calendar separation, **only if** the user
  approves downloading HC-225 (Panel 24). Not downloaded.

Human decisions requested: (1) approve B' as the primary design; (2) approve or
decline downloading HC-225 and HC-234 for Design C / extended sensitivities;
(3) approve or decline HC-036 (not needed for panels >= 24).

## 6. Prediction date and eligibility [PROPOSED]

* **Prediction time.** Year-1 annual aggregates (expenditures, utilization,
  insurance summaries) are complete only after the Round 3 interview, which falls
  in Year 2 (*HC-257 doc Sec. C.2.0, fn. 2*). The provisional prediction date for
  a person is therefore *after the Round 3 interview*. Year-2 expenditures
  (calendar year) include months that have already elapsed by that date. The
  target is thus "total Year-2 spending predicted from complete Year-1 history",
  not spending in the remaining part of Year 2. [UNRESOLVED] The Round 3
  interview-date window is not stated in the files reviewed; it is a Phase 2B
  structural check from the codebook.
* **Release lag.** PUF release lags the data year by roughly 1.5-2 years (e.g.
  2024 data released 2026-09-18), so the design describes a retrospective
  construct, not an operational timeline.
* **Primary population.** Persons with data in both years (`YEARIND = 1`) and a
  positive `LONGWT`. This conditions on remaining in scope and responding in Year
  2. Persons who died during the two years (`DIED = 1`, 1.7-2.3 % of documented
  records) have truncated Year-2 exposure; whether to retain them is a
  sensitivity (`ALL5RDS = 1` excludes them but also excludes partial-year
  persons). [UNRESOLVED] Direction of the bias from conditioning on survival is
  not assessed in Phase 2A.
* **Reserved codes are not zeros.** Y1/Y2 expenditure variables document
  reserved codes -15, -9, -8, -7, -1 (*su* `VALUE TOTEXPYA`); -1 INAPPLICABLE is
  how a person out of scope in a year appears. These are recoded before any
  arithmetic.

## 7. Items deferred to Phase 2B (structural checks only; no modeling)

1. Confirm `YEARIND`, `ALL5RDS`, `LONGWT > 0` consistency against the codebook.
2. Count records meeting the primary population definition (a documented-vs-
   observed reconciliation), from the development panels only.
3. Round 3 interview-date window and Year-1 variable timing (codebook).
4. Whether expenditure variables carry top-coding or perturbation (not found in
   the reviewed sections; the documented top-coding found concerns age at 85 and
   income, *HC-256 doc Sec. 2.5.3-2.5.4*).
5. Final decision on Panels 24/25 and HC-036 after human approval.

The final holdout (Panel 28) is not inspected in Phase 2B except for
identity/shape checks that do not read outcome values.

## 8. Phase 2B update: approved design, observed structure, eligibility

**Design decision (human review of Phase 2A).** Design B' is approved: HC-244 and
HC-252 are pooled development data; HC-257 is a sealed holdout; HC-225, HC-234
and HC-036 are not downloaded. The final evaluation is called a **later-cohort
retrospective holdout with chronologically later outcomes and shared
calendar-year exposure**. It is never called strictly prospective or fully
out-of-time. The P26-to-P27 comparison is a development-only sensitivity, not
external validation.

**Observed structure** (aggregate counts from `reports/structural_verification.json`,
development panels only). The record counts and every documented Table 2 count
(YEARIND, ALL5RDS, DIED, INST, MILITARY, ENTRSRVY, LEFTUS, OTHER) are reproduced
exactly: 6,741 / 8,292 records and 6,579 / 8,109 persons with YEARIND = 1. The
weighted-population statement in the documentation (LONGWT applied to the
ALL5RDS = 1 persons) is reproduced by the observed weight sums (311.5 M and 316.7
M).

| Rule | HC-244 | HC-252 |
|---|---|---|
| R0 all records | 6,741 | 8,292 |
| R1 LONGWT > 0 | 6,741 | 8,292 |
| R2 YEARIND = 1 | 6,579 | 8,109 |
| R3 YEARIND = 1 and LONGWT > 0 | 6,579 | 8,109 |
| R4 ALL5RDS = 1 | 6,295 | 7,812 |
| R5 YEARIND = 1 and DIED = 0 | 6,512 | 8,048 |
| R6 ALL5RDS = 1 or (ENTRSRVY = 0 and DIED = 1) | 6,446 | 7,957 |
| R7 ALL5RDS = 1 or (DIED = 1 and YEARIND = 1) | 6,362 | 7,873 |

Findings:

* `LONGWT` is positive for **every** record on both files, in every YEARIND group
  (so R1 = R0 and R3 = R2 here). This resolves the Phase 2A question.
* `TOTEXPY1` is applicable exactly when YEARIND is 1 or 2 and `TOTEXPY2` exactly
  when YEARIND is 1 or 3. YEARIND = 1 is therefore necessary and sufficient for
  both annual totals to be defined.
* Every rule uses second-year information (`YEARIND`, `ALL5RDS`, `DIED`); none
  can be applied at a forecast origin. Results describe persons observed in both
  years.
* Households: 3,374 (HC-244) and 4,050 (HC-252); no household has members in two
  (VARSTR, VARPSU) cells; 116 and 131 households have members in different
  YEARIND groups. No DUID or DUPERSID is shared between the two panels; real
  household recurrence across panels remains untestable.

**Recommendation (proposed, decision required):** estimand A (primary): R3 (the
least restrictive rule that defines both years); estimands B and C: R7 (the
documentation's own analytic rule, whose weighted universe the documented
population estimate describes). Sensitivities limited to: estimand A on R7, and
R4 (excludes decedents). Partial-year exposure for decedents and entrants is not
resolved.

**Secondary outcome population (proposed):** persons in the primary cohort with
any private insurance in the first year (`PRVEVY1`), never conditioned on
second-year coverage. Structural counts of first-year-private persons who have no
private coverage in the second year are in the report; they remain in the
population.

**Round 3 window:** the files contain no interview-date variable, so the Phase 2A
question cannot be resolved from public data and remains a stated limitation.

**Expenditure top-coding:** no top-coding or perturbation indicator was found in
the documentation or the layouts; the question is unresolved and is not
investigated by looking at expenditure extremes.

## 9. Phase 2C: frozen eligibility [FROZEN in research_specification_v1]

* **Estimand A:** `YEARIND == 1 and LONGWT > 0 and TOTEXPY1 applicable and TOTEXPY2
  applicable` (R3 with an applicability guard). No ALL5RDS requirement and no
  complete-case rule on predictors.
* **Estimands B/C:** the A rule intersected with R7, `ALL5RDS == 1 or (DIED == 1 and
  YEARIND == 1)`. AHRQ documents a weighted population only for `ALL5RDS == 1`, so
  R7 has no external total; the `ALL5RDS == 1` sensitivity cohort is pre-specified.
* A reserved or negative expenditure code is never recoded to zero.
* Future-dependent criteria are listed per cohort in the specification.
* A common-population analysis (A on BC, B on A) separates the eligibility effect
  from the weighting effect; no inference is attached to it.
* Structural counts (aggregate only) are in `reports/cohort_counts_phase2c.json`
  and in the specification.
