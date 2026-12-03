# Approved specification amendment 001

Status: **APPROVED** (project owner, 2026-12-02), recorded as a separate immutable
record. Nothing in the original proposal or in `research-spec-v1` was edited.

| Item | Value |
| --- | --- |
| Approved record | `configs/amendments/research_spec_v1_amendment_001.json` |
| Amendment manifest | `configs/amendments/amendment_manifest.json` |
| Amendment digest (sha256, canonical JSON, excluding `integrity`) | in the record; verified by `amendment_approval verify` |
| Proposal (unchanged) | `configs/amendments/research_spec_v1_amendment_001_proposed.json`, digest `fa46f2df08020514954e6269648c077dd8f63b30b840520cd6a3911705cb79d8`, checkpoint `fcac2fa` |
| Parent specification (unchanged) | digest `114f2a421ac0683a26de3322962b7c5978ca82485ec3d811aaa673cccc380846`, tag `research-spec-v1` (annotated, commit `7c0f3eb`) |
| Annotated tag | `research-spec-v1-amendment-001` (local, **unsigned**) |
| Tag record | `configs/amendments/amendment_001_tag_record.json` (added in a follow-up commit, because a commit cannot contain its own hash) |

No cryptographic signing is configured or claimed. The holdout (HC-257) remains
sealed; this amendment does not open it. There is no remote and no push.

## Final restrictions

1. **Survey eligibility.** Estimand A unchanged. Primary B and C use
   `A AND ALL5RDS == 1`; the expanded R7 cohort is a sensitivity. The approved
   equal-panel composite weighting formulas stand, and composite totals stay
   distinct from equal-panel means.
2. **H1 to H3 inference.** PSU-clustered stratified linearized t on paired
   squared-error differences, one-sided, design df (#PSU minus #strata), minimum
   design df 100, conditional on the fitted models; dollar RMSE improvement is the
   primary effect size; synthetic-validation limits are disclosed. A finite,
   strictly positive variance is required. Influential-PSU diagnostics and
   numerical failure conditions are predefined (below). **The df threshold is not
   sufficient evidence of validity.** If any condition fails, the comparison is
   reported descriptively with no formal rejection claim, and no alternative
   inference method may be chosen after holdout results are inspected.
3. **H4 is descriptive.** The fixed-top-k linearized t does not account for
   uncertainty in the sample-dependent ranking cutoff, so no formal confirmatory
   rejection claim is made. Top 5% is the primary descriptive comparison; top 1%
   and 10% are sensitivities; full-rank-recomputation Rao-Wu diagnostics,
   household-bootstrap diagnostics and the perfect-hindsight upper bound are
   reported as labelled diagnostics. Nominal 95% coverage and nominal 5% error
   control are not claimed.
4. **Multiplicity.** The original four-comparison Holm family is kept. H4 enters
   with the non-rejecting placeholder `p = 1` (not an estimated p-value); any
   H1 to H3 comparison failing its requirements gets the same placeholder. The
   burden is never reduced after seeing results.
5. **Other.** PSU-grouped CV sensitivity approved; weighted B/C and
   secondary-payer inference remain descriptive; post hoc synthetic scenarios keep
   their deviation labels; no further synthetic inference method search in Phase 3.

## Predefined inferential conditions (`healthcare_cost.inference.conditions`)

| Code | Condition |
| --- | --- |
| C1 | denominator total positive and finite |
| C2 | statistic finite |
| C3 | variance finite and strictly positive |
| C4 | design df at least 100 |
| C5 | single-PSU strata at most 15% of strata |
| C6 | lonely-PSU variance scale at most 1.25 |
| C7 | largest leave-one-PSU-out shift in the estimate at most 0.5 standard errors |
| C8 | largest single-PSU share of the variance estimate at most 10% |
| C9 | p-value computed and in [0, 1] |

These thresholds are prespecified conservative conventions. They were **not**
calibrated against holdout data (none was inspected) and are not simulation-tuned;
C7 was set at 0.5 after a synthetic unit test showed that a well-behaved normal
design with 160 PSUs reaches about 0.3 by chance. Passing them does not prove the
inference valid for the real population.

## Superseded proposal provisions

The proposal's conditional formal H4 inference, per-procedure Holm inputs and
df-only fallback are replaced by items 2 to 4 above. All other proposal content is
unchanged.
