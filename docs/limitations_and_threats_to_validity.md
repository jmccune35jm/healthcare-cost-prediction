# Limitations and threats to validity

Status: **Phase 8A supplemental register** (2026-12-07). One consolidated list. Each
entry names its evidence class: *development* (panels 26 and 27, out-of-fold),
*holdout* (panel 28, single descriptive evaluation), *synthetic* (validation of
code on simulated data) or *hypothetical* (simulated scenarios on development
persons). Negative results are listed alongside the others, not set aside.

## A. Study design

1. **Retrospective MEPS cohort.** Two-year panels of the Medical Expenditure Panel
   Survey are analysed after the fact. Nothing was collected for this study, and the
   frozen protocol (not the data) fixes the analysis. *(all)*
2. **Overlapping calendar years across panels.** Panels 26 and 27 share the
   calendar year 2022, and the holdout predictors (2023) coincide with the Panel 27
   outcome year. The development pool and the holdout are different persons but not
   different calendar periods, so the holdout is not a test of forecasting into a
   fully unseen period. *(development, holdout)*
3. **Individual expenditure is not insurer liability.** The outcome is total
   health-care expenditure by a person in constant 2024 dollars, from all payment
   sources. It is not the amount an insurer pays, it does not model benefit design,
   cost-sharing, risk adjustment, network or contract effects, and the aggregate
   results are not claims forecasts. *(all)*
4. **Household and survey-design dependence.** Persons in a household are
   correlated (estimated household latent correlation 0.069, interval 0.044–0.092 in
   the development simulation), and MEPS is a complex, stratified, clustered survey.
   Design-based variance uses PSUs and strata; a household bootstrap is used in
   places where a design-based method was not defined. *(development, holdout)*
5. **No external replication.** All data are one survey system and one analyst's
   pipeline. No independent group, data source or later cohort has reproduced the
   results. *(all)*
6. **Single analyst and approver.** The protocols were authored and approved by the
   same person; there was no independent scientific review. *(all)*

## B. The final holdout

7. **The holdout is not untouched.** Predictors were accessed in earlier attempts
   (one mechanical failure, one process interruption); one scientific evaluation was
   completed. See `execution_governance_and_recovery.md`. *(holdout)*
8. **H1–H3 are descriptive only.** Validity conditions C7 (leave-one-PSU-out shift
   at most 0.5 SE) and C8 (single-PSU share of variance at most 0.10) failed:
   C7 = 0.814 / 0.842 / 0.888 SE and C8 = 0.339 / 0.356 / 0.395 for H1/H2/H3
   (design: 105 strata, 259 PSUs, 154 degrees of freedom). In plain terms, removing a
   single sampling cluster moves the estimate by more than three-quarters of a
   standard error, and a single cluster contributes about a third of the variance, so
   the usual precision statements are not stable. *(holdout)*
9. **Influential PSUs.** The holdout survey-design checks flag influential PSUs
   (item 8). The leave-one-PSU-out and variance-share diagnostics were part of the
   frozen holdout validity conditions; this register makes no claim about how sensitive
   the development-panel contrasts are to individual PSUs beyond what the development
   reports state. *(holdout)*
10. **Placeholders and marginal quantities.** The four Holm slots are placeholders;
    marginal p-values and bootstrap intervals are unadjusted and descriptive.
    *(holdout)*
11. **H2 direction.** The actuarial candidate was worse than its comparator on the
    holdout (RMSE difference −\$766) and the development difference was also negative
    (−\$3,162). The negative result is part of the findings. *(development, holdout)*
12. **Selection instability.** The full-development procedure chose
    hist-gradient-boosting for the nonlinear role although random forest was selected
    in all five outer folds; the manifest preserved the full-development choice.
    *(development)*
13. **Reproducibility of one-time evaluation.** A holdout can be evaluated once in a
    controlled way; it cannot be re-run without invalidating its role. The evaluation
    result therefore cannot be re-derived in a clean checkout without access to the
    data archive and the git-ignored receipts. *(holdout)*

## C. Outcome distribution and models

14. **Heavy-tailed outcome.** Mean \$8,717 against median \$1,893, Gini 0.771, 13.9%
    zeros; the top 1/5/10% of persons account for 20.2/46.7/63.2% of year-2
    expenditure. RMSE is dominated by a few very expensive people and is unstable
    to them. *(development)*
15. **OLS collinearity and coefficient instability.** The primary OLS is correct but
    numerically sensitive: ill-conditioned design, median coefficient of variation of coefficients across folds
    0.58 (ridge 0.49), while predictions from OLS and ridge
    rank persons almost identically (Spearman 0.994). OLS remained the primary
    model because that was the frozen specification; ridge gave modest improvements
    and better stability, was reported descriptively and was **not** substituted.
    OLS also produces negative predictions (floored in deviance scoring, 662 on the
    holdout) and its lowest predicted-mean decile has observed/predicted 28.08.
    *(development, holdout)*
16. **Mean metrics are pooled.** Out-of-fold RMSE pooled across folds, and holdout
    RMSE, are in dollars; relative improvement depends on the baseline. *(all)*
17. **Development-versus-holdout error levels differ** (see
    `phase8a_supplemental_clarifications.md` item 9) and are not directly
    comparable. *(development, holdout)*

## D. Predictive distributions

18. **Mean and tail miscalibration.** The distributional models (D1 two-part Gamma,
    D2 two-part lognormal) do not match both the mean and the tail. On the holdout,
    D2 predicts 1.261 times the observed aggregate and D1 0.865; the development
    aggregate for D2 was far above the observed (\$167.4M vs \$128.0M). *(development,
    holdout)*
19. **Failed mean anchoring.** Variants that rescale a distribution to match a
    mean prediction failed the pre-specified acceptance criterion AC4 (zero-target
    share 7.7%) and are excluded. The holdout reports no anchored result. *(development)*
20. **D3 zero-mass misspecification.** The Tweedie-compound-Poisson-gamma
    distribution (D3) puts mean P(Y=0) at 0.790 against an observed 0.139 and is
    kept as diagnostic only; its log score is not comparable with D1/D2. *(development,
    holdout)*
21. **D4 is incomplete.** The quantile-only distribution has no CDF, CRPS, log
    score or 95% interval, so it cannot be compared on the same metrics. *(development)*

## E. Aggregate risk simulation

22. **Hypothetical scenarios.** The aggregate financial-risk scenarios apply fitted
    development models to hypothetical populations of development persons. They
    are not forecasts, prices or observed outcomes. *(hypothetical)*
23. **Parameter and composition uncertainty.** Parameter uncertainty is captured by
    household-bootstrap refits (40 of 40 completed); composition uncertainty by 300
    household-preserving random compositions per size drawn from the development pool
    (size 10,000 was not evaluated because the pool has about 14.7 thousand persons,
    so replicates would overlap heavily). The sources are reported separately and not
    added together. None of them captures model misspecification, benefit design, or
    population drift. *(hypothetical)*
24. **Dependence.** A single latent household correlation is assumed; no regional,
    epidemic or policy shocks are estimated from data (shocks are specified
    scenarios). *(hypothetical)*
25. **Monte Carlo precision.** 37 of 37 units met the convergence rule; this
    addresses simulation error only. *(hypothetical)*
26. **Holdout aggregate.** H5 (predicted \$78.73M vs observed \$84.36M, O/E 1.0715,
    relative error −6.68%) is a single population realization with one model. It is
    not a test of the Phase 6 scenarios. *(holdout)*

## F. Engineering and governance

27. **Receipt chain, advisory lock, missing HGB parameter fingerprint and recovery
    mechanism limitations** are listed in `execution_governance_and_recovery.md`
    section 8. *(governance)*
28. **Hosted CI is Linux, data-free engineering validation only.** The workflow has run
    on GitHub-hosted `ubuntu-24.04` since Phase 8B. Its first runs exposed platform
    differences in test infrastructure (PNG byte streams; a last-bit difference in a
    matrix-vector product in the synthetic manifests; a random test identifier), remediated
    in Phase 8B-R1 without altering any frozen code (see `reproducibility.md`). The empirical
    models were never refit on Linux, so cross-platform empirical reproducibility is **not**
    demonstrated; the scientific environment is macOS arm64. Tests that need git tags
    require the tags to be pushed. *(engineering)*
29. **Local empirical artifacts cannot be verified in a clean checkout.** Sixteen
    historical tests re-hash git-ignored development run outputs or the HC-257 archive, and
    twelve more guard on the local receipts or run outputs; they are skipped there with an explicit reason
    (`tests/conftest.py`). The tracked identities are verified instead by the acceptance
    manifest. *(engineering)*
30. **Numerical-warning record.** See `phase8a_supplemental_clarifications.md`
    item 1. *(holdout)*

## What these limitations do not justify

None of the entries above has been used to alter a result. They are reasons not to
treat the results as confirmatory or as evidence of fitness for any business or
regulatory use.
