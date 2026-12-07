# Phase 7A reconciliation of frozen research decisions

Generated mechanically from committed records; no holdout data was used.

* Selected procedures match the locked roles: **True**
* Hypothesis definitions agree with the model-development protocol: **True**
* Unresolved items: **none**
* Amendment required: **False**

| ID | Topic | Resolution | Amendment |
|---|---|---|---|
| R1 | development percentile threshold convention | lower empirical quantile (Hyndman-Fan type 1), x_(ceil(0.95 n)), on the full development set in constant 2024 dollars; events are y >= threshold; the interpolated value is recorded as a diagnostic only | no |
| R2 | scale of the confidence interval | the effect is the RMSE difference (point estimate); the formal interval is on the squared-loss scale and is never called a dollar-RMSE interval; the descriptive household bootstrap gives an RMSE interval, labelled descriptive | no |
| R3 | H1 feature policies and procedures | H1 compares the two accepted full-development OLS fits (35-variable baseline, 54-variable candidate); this is the fixed translation of the nested procedure to its full-development selection and is not a new hypothesis | no |
| R4 | multiplicity | no replacement was approved; the amendment-001 four-slot Holm is retained unchanged | no |
| R5 | event inclusivity | observed events are y >= t (frozen); predicted exceedance probabilities are those of the frozen distribution objects; expected-excess uses max(y - t, 0), which is unaffected by inclusivity | no |
| R6 | population (estimand A) and the B/C cohort | primary inference on estimand A; B/C primary and R7 sensitivity are descriptive weighted summaries | no |
| R7 | mean anchoring | excluded from Phase 7; documented as a rejected sensitivity | no |
| R8 | weights for a single confirmation panel | HC-257 is a single panel: LONGWT as written, the two-panel pooling factor is not applied, weighted summaries are descriptive | no |
| R9 | bootstrap procedures | household bootstrap and Rao-Wu are descriptive only with the frozen replicate count; the formal method is never switched | no |
| R10 | nonnegative prediction rule | frozen floor retained; raw predictions kept for diagnostics | no |
| R11 | aggregate-excess scenarios and VaR/ES levels | only observed-versus-expected aggregate and individual-excess accounting is reported on the holdout; no simulation scenario, aggregate VaR or ES is computed on a single realization | no |
| R12 | secondary private-payment estimand | no private-payment model exists; only observed descriptive quantities for the frozen secondary cohort are reported | no |
| R13 | H3 confirmatory status after development evidence | the development evidence made no claim; the holdout is the first confirmatory evaluation; no direction was chosen from development results | no |
