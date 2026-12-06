# Aggregate financial risk modeling (Phase 6)

> Development-panel (HC-244, HC-252) simulations of hypothetical populations; HC-257 is sealed and no holdout evaluation was performed. Total expenditure is not insurer-paid claims or employer liability. Stress scenarios are hypothetical, not probabilities. No claim of pricing, savings or guarantee is made, and no interval here is a confidence interval.

## 1. Provenance and integrity

| Item | Value |
|---|---|
| Protocol digest (sha256) | `724a3996dad739b1d5645158b33e643f66f2b709d5b9221eb8abe9632a8ac37e` |
| Protocol tag (annotated, unsigned, local) | `financial-risk-protocol-v1` at `26a74c577800` |
| Authorization digest | `6a88eb60209cdd79dd5b5c9e760d1f3a2c42d779958dd2b3b4c3447b6360f64e` |
| Procedure code digest | `89131ad47bea51cad3e6ced9a2969d38ec35bc00dc000ac1f6d36533d2725ce0` |
| Development dataset digest | `3bfe243858028f1bf4939e3512aa63d630447d6f260e11b3eecc1bb65356fa9e` |
| Phase 5 run / manifest head | `phase5_run1` / `e05307015cfbda49...` |
| Run | `phase6_run1` |

**Freeze placement (disclosed deviation).** The Phase 6 prompt places the freeze in 6A and the synthetic validation in 6B. The procedure modules were drafted before the freeze and the freeze digest binds their final bytes, so the freeze follows the synthetic validation of those exact modules. No empirical aggregate simulation, anchoring evaluation, dependence estimation or refit on development data had been run at the freeze; the Phase 5 reconciliation (a reading of accepted Phase 5 results) preceded it and is bound by hash.

## 2. Model roles

| Construction | Role |
|---|---|
| B0 | additional baseline: unconditional empirical distribution |
| B1 | mandatory baseline: prior-year grouped empirical distribution |
| D1 | alternative distributional candidate (two-part Gamma, native) |
| D2 | primary complete distributional candidate (two-part log-normal, native) |
| D1_ols | mean-anchored sensitivity: D1 rescaled to original OLS predictions |
| D1_ridge | mean-anchored sensitivity: D1 rescaled to original ridge predictions |
| D2_ols | mean-anchored sensitivity: D2 rescaled to original OLS predictions |
| D2_ridge | mean-anchored sensitivity: D2 rescaled to original ridge predictions |
| D3_tweedie_cpg | EXCLUDED: severe zero-mass misspecification (the implied P(Y=0) is far above the observed zero share; see reports/phase5_reconciliation.md); an empirical misspecification, not an implementation defect; historical results retained; power grid not widened; not refitted |
| D4_hgb_quantile | EXCLUDED: quantile-only comparator: no complete distribution is constructed from its finite quantile set |

## 3. Execution, precision and resources

Core simulation units: 30/30; optional extensions: 7/7; composition units: 3; parameter refits: 40/40; failed units: 0. Workers 2, one thread each. Compute time summed over units 5.6 minutes of a 90-minute budget; the planning target of 60-90 minutes was not needed because the frozen replication counts were met quickly, and no replication count or scenario was reduced.

Replications per unit ranged over [20000, 40000, 60000, 100000]; 37/37 units met the frozen convergence rule (ES99 relative SE at most 2%, VaR99 relative SE at most 1.5%); worst ES99 relative SE 1.93%, worst VaR99 relative SE 1.17%. The largest absolute z of the simulated mean against its analytic value over all units was 2.85 (rule: below 5).

| Invocation | Started | Finished | Units computed | Units reused | Wall s |
|---|---|---|---|---|---|
| e23593ae | yes | NO (interrupted) | - | - | - |
| 4a8b4700 | yes | yes | 66 | 7 | 137.5 |
| 25257ac6 | yes | yes | 7 | 73 | 16.3 |

Manifest chain intact: True; interrupted invocations: ['e23593ae']. The first invocation was launched as a background process of a shell call that ended and terminated it; units it had finished carry verified receipts and were reused, nothing it left partially written was used, and the interruption is recorded here rather than hidden.

## 4. Native versus mean-anchored distributions (out-of-fold)

Household-grouped nested out-of-fold evaluation (Phase 5 run), pooled development persons. Criteria AC1-AC5 were frozen before the evaluation; passing all five would only make a construction eligible for human promotion review.

| Construction | Predicted total | Observed total | Mean CRPS | RMSE of mean | Mean P(positive) | Frozen criteria |
|---|---|---|---|---|---|---|
| D2 native | $167.4M | $128.0M | 5350 | 26300 | 0.861 | - |
| D2 anchored to ols | $130.0M | $128.0M | 5108 | 18917 | 0.814 | AC1=pass AC2=pass AC3=pass AC4=FAIL AC5=pass |
| D2 anchored to ridge | $129.8M | $128.0M | 5097 | 18745 | 0.817 | AC1=pass AC2=pass AC3=pass AC4=FAIL AC5=pass |

| Construction | Predicted total | Observed total | Mean CRPS | RMSE of mean | Mean P(positive) | Frozen criteria |
|---|---|---|---|---|---|---|
| D1 native | $119.7M | $128.0M | 5870 | 23090 | 0.861 | - |
| D1 anchored to ols | $130.0M | $128.0M | 5702 | 18917 | 0.814 | AC1=pass AC2=pass AC3=pass AC4=FAIL AC5=FAIL |
| D1 anchored to ridge | $129.8M | $128.0M | 5689 | 18745 | 0.817 | AC1=pass AC2=pass AC3=pass AC4=FAIL AC5=FAIL |

The zero-target share (persons whose OLS or ridge target is nonpositive, so the anchored distribution is a point mass at zero) is 7.7%, which is why AC4 (zero-mass agreement) fails; the criterion was not changed after seeing this. **No anchored construction is promoted; D2 native remains the primary distribution.**

## 5. Household dependence

Latent Gaussian copula with one household factor, estimated on development out-of-fold residuals by a randomized probability integral transform and a one-way ANOVA intraclass correlation, with a household-cluster bootstrap. Randomization inside the zero atom loses pair information, so the estimate is attenuated (a synthetic check found an attenuation ratio near 0.95 at a 14% zero share).

| Model | Latent correlation | 95% household-bootstrap interval | Spread over randomizations | Supported |
|---|---|---|---|---|
| D1 | 0.0657 | 0.0356 to 0.0948 | 0.056 to 0.077 | yes |
| D2 | 0.0689 | 0.0438 to 0.0921 | 0.062 to 0.078 | yes |

Simulations use 0.0689 (D2 estimate) for `hh_hat` and the hypothetical 0.3 for `hh_hyp`. Equicorrelation blocks are positive semidefinite for all household sizes: True.

## 6. Aggregate results and diversification

**D2 two-part log-normal (primary), indep**

| Size | Reps | Mean | SD | SD MC SE | CV | VaR99 / mean | ES99 / mean | Share from top 1% of persons |
|---|---|---|---|---|---|---|---|---|
| 100 | 60000 | $0.91M | $0.40M | $0.01M | 0.4447 | 2.617 | 3.622 | 22.9% |
| 500 | 40000 | $5.81M | $1.47M | $0.03M | 0.2527 | 1.867 | 2.345 | 33.0% |
| 1000 | 20000 | $9.73M | $1.53M | $0.02M | 0.1569 | 1.520 | 1.734 | 32.0% |
| 5000 | 20000 | $57.23M | $4.00M | $0.05M | 0.0698 | 1.207 | 1.291 | 31.8% |
| 10000 | 20000 | $112.54M | $5.55M | $0.09M | 0.0493 | 1.141 | 1.187 | 31.8% |

**D2 two-part log-normal (primary), hh_hat**

| Size | Reps | Mean | SD | SD MC SE | CV | VaR99 / mean | ES99 / mean | Share from top 1% of persons |
|---|---|---|---|---|---|---|---|---|
| 100 | 100000 | $0.91M | $0.41M | $0.01M | 0.4557 | 2.547 | 3.669 | 22.9% |
| 500 | 40000 | $5.82M | $1.49M | $0.03M | 0.2557 | 1.892 | 2.400 | 33.0% |
| 1000 | 20000 | $9.73M | $1.53M | $0.02M | 0.1571 | 1.521 | 1.724 | 32.1% |
| 5000 | 20000 | $57.28M | $4.17M | $0.10M | 0.0727 | 1.214 | 1.311 | 31.8% |
| 10000 | 20000 | $112.56M | $5.54M | $0.08M | 0.0493 | 1.141 | 1.193 | 31.8% |

**D1 two-part Gamma, indep**

| Size | Reps | Mean | SD | SD MC SE | CV | VaR99 / mean | ES99 / mean | Share from top 1% of persons |
|---|---|---|---|---|---|---|---|---|
| 500 | 20000 | $3.99M | $0.65M | $0.00M | 0.1641 | 1.452 | 1.558 | 27.6% |
| 1000 | 20000 | $7.10M | $0.83M | $0.01M | 0.1163 | 1.318 | 1.390 | 27.9% |
| 5000 | 20000 | $40.41M | $2.05M | $0.01M | 0.0506 | 1.124 | 1.145 | 27.7% |

**B1 prior-year groups, indep**

| Size | Reps | Mean | SD | SD MC SE | CV | VaR99 / mean | ES99 / mean | Share from top 1% of persons |
|---|---|---|---|---|---|---|---|---|
| 500 | 20000 | $4.62M | $0.56M | $0.00M | 0.1211 | 1.368 | 1.443 | 18.9% |
| 1000 | 20000 | $7.77M | $0.69M | $0.01M | 0.0891 | 1.257 | 1.311 | 20.4% |
| 5000 | 20000 | $43.73M | $1.69M | $0.01M | 0.0387 | 1.100 | 1.116 | 20.0% |

## 7. Construction comparison (independent)

**1,000 persons (independent)**; observed total of the same persons $7.91M

| Construction | Expected | CV | VaR95 | VaR99 | ES99 | ES99 MC SE | ES99 / D2 |
|---|---|---|---|---|---|---|---|
| D2 two-part log-normal (primary) | $9.73M | 0.1569 | $12.42M | $14.78M | $16.87M | $0.21M | 1.000 |
| D1 two-part Gamma | $7.10M | 0.1163 | $8.53M | $9.35M | $9.86M | $0.05M | 0.585 |
| B1 prior-year groups | $7.79M | 0.0891 | $9.02M | $9.77M | $10.19M | $0.04M | 0.604 |
| B0 marginal | $8.72M | 0.0911 | $10.10M | $10.89M | $11.36M | $0.05M | 0.674 |
| D2 anchored to OLS | $7.53M | 0.1229 | $9.15M | $10.31M | $11.33M | $0.12M | 0.672 |
| D2 anchored to ridge | $7.52M | 0.1235 | $9.15M | $10.42M | $11.46M | $0.12M | 0.679 |
| D1 anchored to OLS | $7.53M | 0.1281 | $9.21M | $10.17M | $10.79M | $0.06M | 0.640 |
| D1 anchored to ridge | $7.52M | 0.1247 | $9.16M | $10.05M | $10.56M | $0.05M | 0.626 |

**5,000 persons (independent)**; observed total of the same persons $46.89M

| Construction | Expected | CV | VaR95 | VaR99 | ES99 | ES99 MC SE | ES99 / D2 |
|---|---|---|---|---|---|---|---|
| D2 two-part log-normal (primary) | $57.27M | 0.0698 | $64.11M | $69.05M | $73.88M | $0.56M | 1.000 |
| D1 two-part Gamma | $40.41M | 0.0506 | $43.93M | $45.43M | $46.27M | $0.09M | 0.626 |
| B1 prior-year groups | $43.74M | 0.0387 | $46.64M | $48.09M | $48.82M | $0.07M | 0.661 |
| B0 marginal | $43.59M | 0.0410 | $46.67M | $48.10M | $48.88M | $0.08M | 0.662 |
| D2 anchored to OLS | $45.43M | 0.0981 | $51.85M | $59.85M | $70.59M | $1.01M | 0.955 |
| D2 anchored to ridge | $45.33M | 0.0905 | $51.47M | $58.61M | $68.33M | $1.14M | 0.925 |
| D1 anchored to OLS | $45.43M | 0.0971 | $53.33M | $62.09M | $67.57M | $0.54M | 0.915 |
| D1 anchored to ridge | $45.33M | 0.0937 | $52.83M | $60.55M | $66.38M | $0.56M | 0.899 |

Anchored variants rescale each person's distribution by a factor that varies from about 0.1 to 10 (above 10 for at most 1.2% of persons in any outer fold), which concentrates variance in few persons; at 5,000 persons their relative dispersion can therefore exceed that of native D2 even though their mean is lower.

## 8. Budget exceedance

Model-implied budgets equal the analytic expected aggregate times (1 + margin); budgets built on the observed total expenditure of the same persons are shown separately and are an external benchmark, not a forecast.

**D2|indep|N1000**

| Margin | P(S > budget), model-implied | MC SE | Mean excess given exceedance | Expected excess | P(S > observed-total budget) |
|---|---|---|---|---|---|
| +0% | 42.4% | 0.35% | $1,305,554 | $553,685 | 94.0% |
| +5% | 29.5% | 0.32% | $1,289,009 | $380,129 | 86.6% |
| +10% | 19.8% | 0.28% | $1,319,069 | $261,505 | 75.8% |
| +15% | 13.2% | 0.24% | $1,379,224 | $182,058 | 62.6% |
| +20% | 8.9% | 0.20% | $1,459,640 | $129,470 | 49.6% |

**D2|hh_hat|N1000**

| Margin | P(S > budget), model-implied | MC SE | Mean excess given exceedance | Expected excess | P(S > observed-total budget) |
|---|---|---|---|---|---|
| +0% | 42.7% | 0.35% | $1,300,919 | $555,818 | 93.9% |
| +5% | 30.0% | 0.32% | $1,263,318 | $379,438 | 86.1% |
| +10% | 20.3% | 0.28% | $1,272,407 | $258,235 | 75.6% |
| +15% | 13.4% | 0.24% | $1,325,100 | $177,696 | 62.7% |
| +20% | 8.9% | 0.20% | $1,401,120 | $124,419 | 50.1% |

**D2|indep|N5000**

| Margin | P(S > budget), model-implied | MC SE | Mean excess given exceedance | Expected excess | P(S > observed-total budget) |
|---|---|---|---|---|---|
| +0% | 45.0% | 0.35% | $3,282,980 | $1,478,490 | 100.0% |
| +5% | 19.3% | 0.28% | $3,054,420 | $589,350 | 99.6% |
| +10% | 7.4% | 0.19% | $3,138,797 | $233,683 | 95.5% |
| +15% | 2.6% | 0.11% | $3,918,997 | $100,718 | 81.0% |
| +20% | 1.1% | 0.07% | $4,724,257 | $51,731 | 56.3% |

**D1|indep|N1000**

| Margin | P(S > budget), model-implied | MC SE | Mean excess given exceedance | Expected excess | P(S > observed-total budget) |
|---|---|---|---|---|---|
| +0% | 47.1% | 0.35% | $688,848 | $324,757 | 15.4% |
| +5% | 30.9% | 0.33% | $606,709 | $187,321 | 7.8% |
| +10% | 18.2% | 0.27% | $559,821 | $101,859 | 3.6% |
| +15% | 10.2% | 0.21% | $516,876 | $52,489 | 1.8% |
| +20% | 5.1% | 0.16% | $520,814 | $26,431 | 0.8% |

**B1|indep|N1000**

| Margin | P(S > budget), model-implied | MC SE | Mean excess given exceedance | Expected excess | P(S > observed-total budget) |
|---|---|---|---|---|---|
| +0% | 44.9% | 0.35% | $583,405 | $262,211 | 37.9% |
| +5% | 24.6% | 0.30% | $525,421 | $129,070 | 19.8% |
| +10% | 12.2% | 0.23% | $488,163 | $59,776 | 9.3% |
| +15% | 5.7% | 0.16% | $464,378 | $26,516 | 4.2% |
| +20% | 2.5% | 0.11% | $446,609 | $11,344 | 1.8% |

## 9. Aggregate VaR and ES

Aggregate VaR is the lower quantile of the simulated aggregate; ES is the integrated-quantile tail mean. Neither is obtained by summing individual quantities.

| Size | Dependence | VaR95 | VaR99 | VaR99 rel. SE | ES95 | ES99 | ES99 rel. SE | Reps |
|---|---|---|---|---|---|---|---|---|
| 100 | indep | $1.53M | $2.37M | 1.24% | $2.10M | $3.29M | 2.09% | 60000 |
| 100 | hh_hat | $1.54M | $2.31M | 0.94% | $2.10M | $3.33M | 1.86% | 100000 |
| 500 | indep | $8.25M | $10.85M | 1.00% | $10.01M | $13.63M | 1.75% | 40000 |
| 500 | hh_hat | $8.24M | $11.01M | 1.10% | $10.12M | $13.98M | 1.80% | 40000 |
| 1000 | indep | $12.42M | $14.78M | 0.76% | $14.00M | $16.87M | 1.25% | 20000 |
| 1000 | hh_hat | $12.35M | $14.80M | 0.60% | $13.93M | $16.76M | 1.39% | 20000 |
| 5000 | indep | $64.11M | $69.05M | 0.37% | $67.42M | $73.88M | 0.76% | 20000 |
| 5000 | hh_hat | $64.22M | $69.51M | 0.39% | $67.81M | $75.07M | 1.10% | 20000 |
| 10000 | indep | $121.91M | $128.44M | 0.22% | $126.13M | $133.58M | 0.54% | 20000 |
| 10000 | hh_hat | $121.94M | $128.48M | 0.25% | $126.28M | $134.24M | 0.56% | 20000 |

## 10. Individual excess

**1,000 persons**: expected excess per person above the attachment (independent); the last column is simulated over analytic expected excess at $50,000

| Construction | $25,000 | $50,000 | $100,000 | $250,000 (exploratory) | MC / analytic at $50k |
|---|---|---|---|---|---|
| D2 two-part log-normal (primary) | $4,785 | $3,492 | $2,332 | $1,172 | 0.9987 |
| D1 two-part Gamma | $3,190 | $2,003 | $1,035 | $306 | 0.9996 |
| B1 prior-year groups | $2,608 | $1,424 | $638 | $181 | 0.9946 |
| B0 marginal | $3,030 | $1,669 | $754 | $222 | 0.9965 |
| D2 anchored to OLS | $2,962 | $1,941 | $1,128 | $445 | 0.9987 |
| D1 anchored to OLS | $3,811 | $2,571 | $1,464 | $492 | 0.9994 |

**5,000 persons**: expected excess per person above the attachment (independent); the last column is simulated over analytic expected excess at $50,000

| Construction | $25,000 | $50,000 | $100,000 | $250,000 (exploratory) | MC / analytic at $50k |
|---|---|---|---|---|---|
| D2 two-part log-normal (primary) | $5,856 | $4,294 | $2,876 | $1,451 | 0.9979 |
| D1 two-part Gamma | $3,822 | $2,447 | $1,291 | $393 | 0.9998 |
| B1 prior-year groups | $3,042 | $1,674 | $756 | $222 | 0.9987 |
| B0 marginal | $3,038 | $1,674 | $757 | $222 | 0.9996 |
| D2 anchored to OLS | $3,978 | $2,783 | $1,808 | $942 | 1.0008 |
| D1 anchored to OLS | $4,981 | $3,541 | $2,229 | $1,048 | 1.0016 |

Share of D2 expected total expenditure that lies above each attachment (1,000 persons): 25000: 49.2%, 50000: 35.9%, 100000: 24.0%, 250000: 12.0%. Attachments are not chosen from the results; $250,000 is exploratory under the frozen protocol and rests on very few expenditures.

## 11. Aggregate attachments

**D2|indep|N1000**

| Attachment (x expected) | Level | P(S > level) | MC SE | Expected excess | Mean excess given exceedance |
|---|---|---|---|---|---|
| 110% | $10.70M | 19.82% | 0.28% | $261,505 | $1,319,069 |
| 120% | $11.67M | 8.87% | 0.20% | $129,470 | $1,459,640 |
| 125% | $12.16M | 6.08% | 0.17% | $93,594 | $1,540,639 |
| 150% | $14.59M | 1.17% | 0.08% | $22,911 | $1,958,199 |

**D2|hh_hat|N1000**

| Attachment (x expected) | Level | P(S > level) | MC SE | Expected excess | Mean excess given exceedance |
|---|---|---|---|---|---|
| 110% | $10.70M | 20.29% | 0.28% | $258,235 | $1,272,407 |
| 120% | $11.67M | 8.88% | 0.20% | $124,419 | $1,401,120 |
| 125% | $12.16M | 5.85% | 0.17% | $89,124 | $1,524,798 |
| 150% | $14.59M | 1.17% | 0.08% | $21,918 | $1,881,363 |

**D1|indep|N1000**

| Attachment (x expected) | Level | P(S > level) | MC SE | Expected excess | Mean excess given exceedance |
|---|---|---|---|---|---|
| 110% | $7.81M | 18.20% | 0.27% | $101,859 | $559,821 |
| 120% | $8.52M | 5.08% | 0.16% | $26,431 | $520,814 |
| 125% | $8.87M | 2.60% | 0.11% | $13,357 | $514,716 |
| 150% | $10.64M | 0.07% | 0.02% | $326 | $502,053 |

**B1|indep|N1000**

| Attachment (x expected) | Level | P(S > level) | MC SE | Expected excess | Mean excess given exceedance |
|---|---|---|---|---|---|
| 110% | $8.56M | 12.25% | 0.23% | $59,776 | $488,163 |
| 120% | $9.34M | 2.54% | 0.11% | $11,344 | $446,609 |
| 125% | $9.73M | 1.12% | 0.07% | $4,615 | $410,255 |
| 150% | $11.68M | 0.01% | 0.01% | $29 | $193,856 |

**D2|indep|N5000**

| Attachment (x expected) | Level | P(S > level) | MC SE | Expected excess | Mean excess given exceedance |
|---|---|---|---|---|---|
| 110% | $63.00M | 7.45% | 0.19% | $233,683 | $3,138,797 |
| 120% | $68.73M | 1.09% | 0.07% | $51,731 | $4,724,257 |
| 125% | $71.59M | 0.51% | 0.05% | $30,035 | $5,947,440 |
| 150% | $85.91M | 0.05% | 0.02% | $6,279 | $12,558,924 |

## 12. Systematic shocks and tail stress

Level shifts rescale every expenditure; the mean-preserving lognormal common factor adds correlation without moving the mean; the tail stress multiplies the part of each expenditure above $50,000 and changes the mean. All are **hypothetical stress scenarios, not forecasts and not probabilities**; budgets remain at the base-scenario expectation so the exceedance column shows the stress.

**D2|indep|N1000**

| Scenario | Kind | Expected | CV | VaR99 | ES99 | ES99 / base | P(S > base expected x 1.10) |
|---|---|---|---|---|---|---|---|
| base | level shift | $9.73M | 0.1569 | $14.78M | $16.87M | 1.000 | 19.8% |
| factor_0.05 | common factor (mean-preserving) | $9.73M | 0.1653 | $15.03M | $17.13M | 1.015 | 21.1% |
| factor_0.10 | common factor (mean-preserving) | $9.73M | 0.1875 | $15.52M | $17.65M | 1.046 | 24.2% |
| level_10 | level shift | $10.70M | 0.1569 | $16.26M | $18.55M | 1.100 | 42.4% |
| level_20 | level shift | $11.67M | 0.1569 | $17.74M | $20.24M | 1.200 | 68.4% |
| level_5 | level shift | $10.21M | 0.1569 | $15.52M | $17.71M | 1.050 | 30.1% |
| tail_1.25 | tail stress above $50,000 | $10.60M | 0.1776 | $16.87M | $19.50M | 1.156 | 39.5% |
| tail_1.50 | tail stress above $50,000 | $11.48M | 0.1953 | $18.99M | $22.13M | 1.312 | 58.7% |

**D2|indep|N5000**

| Scenario | Kind | Expected | CV | VaR99 | ES99 | ES99 / base | P(S > base expected x 1.10) |
|---|---|---|---|---|---|---|---|
| base | level shift | $57.27M | 0.0698 | $69.05M | $73.88M | 1.000 | 7.4% |
| factor_0.05 | common factor (mean-preserving) | $57.27M | 0.0860 | $70.85M | $75.62M | 1.024 | 11.4% |
| factor_0.10 | common factor (mean-preserving) | $57.27M | 0.1223 | $76.34M | $80.72M | 1.093 | 19.1% |
| level_10 | level shift | $63.00M | 0.0698 | $75.96M | $81.27M | 1.100 | 45.0% |
| level_20 | level shift | $68.73M | 0.0698 | $82.86M | $88.66M | 1.200 | 91.3% |
| level_5 | level shift | $60.13M | 0.0698 | $72.50M | $77.57M | 1.050 | 20.2% |
| tail_1.25 | tail stress above $50,000 | $62.65M | 0.0788 | $77.34M | $83.35M | 1.128 | 41.6% |
| tail_1.50 | tail stress above $50,000 | $68.03M | 0.0865 | $85.63M | $92.82M | 1.256 | 81.7% |

## 13. Tail and model risk

**1,000 persons**, ratio to D2 on identical persons

| Construction | Mean | CV | VaR99 | ES99 | Excess $50k | Excess $100k |
|---|---|---|---|---|---|---|
| B0 marginal | 0.895 | 0.581 | 0.737 | 0.674 | 0.478 | 0.323 |
| B1 prior-year groups | 0.799 | 0.568 | 0.661 | 0.604 | 0.408 | 0.274 |
| D1 two-part Gamma | 0.730 | 0.742 | 0.633 | 0.585 | 0.574 | 0.444 |
| D1 anchored to OLS | 0.774 | 0.817 | 0.688 | 0.640 | 0.736 | 0.628 |
| D1 anchored to ridge | 0.774 | 0.795 | 0.680 | 0.626 | 0.727 | 0.612 |
| D2 anchored to OLS | 0.774 | 0.784 | 0.698 | 0.672 | 0.556 | 0.484 |
| D2 anchored to ridge | 0.774 | 0.787 | 0.705 | 0.679 | 0.548 | 0.473 |

**5,000 persons**, ratio to D2 on identical persons

| Construction | Mean | CV | VaR99 | ES99 | Excess $50k | Excess $100k |
|---|---|---|---|---|---|---|
| B0 marginal | 0.762 | 0.587 | 0.697 | 0.662 | 0.390 | 0.263 |
| B1 prior-year groups | 0.764 | 0.554 | 0.696 | 0.661 | 0.390 | 0.263 |
| D1 two-part Gamma | 0.706 | 0.725 | 0.658 | 0.626 | 0.570 | 0.449 |
| D1 anchored to OLS | 0.794 | 1.390 | 0.899 | 0.915 | 0.825 | 0.775 |
| D1 anchored to ridge | 0.792 | 1.342 | 0.877 | 0.899 | 0.808 | 0.747 |
| D2 anchored to OLS | 0.794 | 1.405 | 0.867 | 0.955 | 0.648 | 0.629 |
| D2 anchored to ridge | 0.792 | 1.295 | 0.849 | 0.925 | 0.632 | 0.606 |

A model-risk range, not a confidence interval; no model is selected by the risk it produces.

## 14. Parameter and composition uncertainty

**Parameter uncertainty** (40 household-bootstrap refits of D2, hyperparameters held at the Phase 5 selections; refits failed: 0). conditional on the bootstrap refit; not a design-based variance, hyperparameters held fixed.

| Size | Functional | Full-development reference | Refit mean | Refit CV | Refit 2.5-97.5 percentile range |
|---|---|---|---|---|---|
| 1000 | mean_total | $9.73M | $9.73M | 2.2% | $9.38M to $10.17M |
| 1000 | sd_total_independent | $1.59M | $1.60M | 5.8% | $1.46M to $1.78M |
| 1000 | expected_excess_50000 | $3.50M | $3.51M | 4.7% | $3.25M to $3.90M |
| 1000 | expected_excess_100000 | $2.34M | $2.35M | 6.0% | $2.13M to $2.69M |
| 5000 | mean_total | $57.27M | $57.41M | 2.3% | $55.46M to $60.60M |
| 5000 | sd_total_independent | $4.05M | $4.12M | 7.1% | $3.82M to $4.93M |
| 5000 | expected_excess_50000 | $21.51M | $21.71M | 5.1% | $20.19M to $24.67M |
| 5000 | expected_excess_100000 | $14.42M | $14.63M | 6.5% | $13.41M to $17.22M |

**Composition uncertainty** (300 household-preserving random compositions per size drawn from the development pool; separate from predictive uncertainty and not combined with it).

| Size | Model | Mean per person | CV across compositions | Excess $50k per person | CV across compositions |
|---|---|---|---|---|---|
| 500 | D1 | $8,105 | 6.2% | $2,486 | 12.3% |
| 500 | D2 | $11,490 | 8.9% | $4,349 | 16.7% |
| 1000 | D1 | $8,060 | 4.4% | $2,463 | 8.8% |
| 1000 | D2 | $11,381 | 6.8% | $4,285 | 12.4% |
| 5000 | D1 | $8,056 | 1.6% | $2,464 | 3.3% |
| 5000 | D2 | $11,372 | 2.5% | $4,286 | 4.6% |

Position of the fixed core populations among random compositions (D2): 500 persons: core population D2 expected per person $11,650 versus composition mean $11,490 (+0.2 composition SD); 1,000 persons: core population D2 expected per person $9,727 versus composition mean $11,381 (-2.1 composition SD); 5,000 persons: core population D2 expected per person $11,454 versus composition mean $11,372 (+0.3 composition SD). The core populations (deterministic greedy fill) are not typical draws, so absolute aggregate levels by size are specific to those populations and should not be compared across sizes as a trend.

Size 10,000 was not evaluated: the development pool has about 14.7 thousand persons: populations of 5,000 draw about a third of it and of 10,000 about two thirds, so composition replicates overlap heavily and composition spread understates what an independent population source would show; N = 10,000 is therefore not evaluated; composition spread is a lower bound for heterogeneity of populations of that size.

## 15. Synthetic validation and reproducibility

Synthetic validation: 50 checks, passed = True. synthetic validation checks the mechanics of the aggregate simulation against known answers; it does not prove validity for the MEPS population

Independent bounded rerun (recomputed from the frozen inputs, distinct from regenerating reports): 12 predeclared units, relative tolerance 1e-12 (same machine and software; 1e-06 would apply across platforms), passed = True.

| Unit | Max relative difference (summary values) | Max relative difference (series) | Result |
|---|---|---|---|
| analysis\|anchoring | 0.0e+00 | 0.0e+00 | pass |
| analysis\|dependence | 0.0e+00 | 0.0e+00 | pass |
| analysis\|reference | 0.0e+00 | 0.0e+00 | pass |
| composition\|500 | 0.0e+00 | 0.0e+00 | pass |
| refit\|00 | 0.0e+00 | 0.0e+00 | pass |
| refit\|17 | 0.0e+00 | 0.0e+00 | pass |
| sim\|B1\|hh_hat\|N1000 | 0.0e+00 | 0.0e+00 | pass |
| sim\|D1\|indep\|N1000 | 0.0e+00 | 0.0e+00 | pass |
| sim\|D2_ols\|indep\|N1000 | 0.0e+00 | 0.0e+00 | pass |
| sim\|D2\|hh_hat\|N1000 | 0.0e+00 | 0.0e+00 | pass |
| sim\|D2\|indep\|N1000 | 0.0e+00 | 0.0e+00 | pass |
| sim\|D2\|indep\|N500 | 0.0e+00 | 0.0e+00 | pass |

## 16. Interpretation

### What was simulated

- Each unit draws aggregate expenditure for a fixed hypothetical population of development persons from a fitted predictive distribution (the full-development refit of the Phase 5 construction). It describes the fitted models under stated assumptions, not what a real employer group would incur.
- The predictive distributions are in-sample for the persons simulated; the out-of-fold behaviour of the same constructions is the Phase 5 evidence and is what limits how far the simulated tails should be trusted.

### Mean level and model roles

- For the 1,000-person population the expected aggregate is $9.73M under D2, $7.10M under D1 and $7.79M under B1, while the observed total expenditure of the same persons is $7.91M. D2 is 23% above the observed total, D1 -10% and B1 -2%.
- On the full development set D2 predicts a total of $167.4M against an observed $128.0M; D2 native keeps its protocol role as the primary complete distribution, its mean overstatement is a documented limitation, and the mean-anchored sensitivities are reported alongside it to bracket that limitation.
- No construction was promoted. Anchoring removes the mean bias by construction but fails the frozen zero-mass criterion, so mean-anchored results are a model-risk range.

### Diversification

- The D2 coefficient of variation of the aggregate falls from 0.445 (100 persons) to 0.157 (1,000) and 0.049 (10,000). It does not fall exactly like 1/sqrt(N) because the realised populations differ in composition (a few high-expected-cost persons dominate the variance) and the pool is small; composition spread is reported separately.
- Relative tail loading shrinks with size but is never negligible: D2 VaR99 is 1.21 times the expected aggregate at 5,000 persons and 2.62 times at 100 persons.

### Household dependence

- The estimated latent household correlation is 0.069 (household-cluster bootstrap interval 0.044 to 0.092); the latent correlation is not the Pearson correlation and the estimate is attenuated by the zero atom.
- With the estimated dependence the aggregate SD at 1,000 persons is 1.002 times that of the independent unit (Monte Carlo SE of the SD about 1.5% each, distinct seeds); at the hypothetical latent correlation 0.30 the ratio is 1.054. Within-unit tracked household pairs confirm the dependence was applied, but its aggregate effect is small relative to Monte Carlo noise and heavy-tail sampling variability.
- Household dependence is the only dependence estimated from data. It says nothing about employer-wide, geographic or temporal common shocks, which appear only in the hypothetical stress scenarios.

### Budgets

- Exceedance probabilities against model-implied budgets describe the model's own aggregate uncertainty. Against the observed total of the same persons D2 exceeds a budget set at that total with probability 94% and one set 20% higher with probability 50%, which restates the mean overstatement and is not a risk estimate for a real group.

### Attachments

- Expected excess above fixed individual attachments is an exposure measure under the fitted distribution, not a stop-loss premium. Out of fold, observed excess over D2 expected excess was 0.39 at $50,000 and 0.26 at $100,000 (below one means the model overstates excess), so D2 excess totals here lean to the high side.
- Aggregate attachments (a multiple of the expected aggregate) measure how far the simulated total may exceed its own expectation; the fixed-dollar and the relative attachments answer different questions and are not interchangeable.

### Tail and model risk

- The D2/D1/B1 range at identical persons is a model-risk range, not an interval. For 1,000 persons D1 has 0.73 times the D2 mean, 0.58 times the D2 ES99 and 0.57 times the D2 expected excess at $50,000: part of the gap is the mean difference and the rest is distributional shape.
- No construction is selected because of the risk it produces.

### Uncertainty sources

- Four distinct sources are kept separate: within-population predictive randomness (the Monte Carlo distribution), parameter uncertainty (household-bootstrap refits), population composition and the dependence assumption. They are not added together.
- Monte Carlo standard errors measure simulation noise only.

### Not concluded

- These results do not give a price, a premium, a savings estimate, a reserve or a probability of employer loss. They do not validate the models for MEPS, the sealed holdout or any real population.
- Synthetic validation checks the code against known truth; it does not prove the models are valid for MEPS.

### Implications for Phase 7

- Phase 7 should treat the Phase 6 results as development evidence only and use the proposed checklist (docs/phase7_proposed_holdout_checklist.md) as a draft requiring separate human approval before any holdout access.

## 17. Limitations

- Populations are drawn from development persons; they are not employer groups, and survey weights, strata and PSUs are not used in the simulation (estimand F is not estimated).
- MEPS total expenditure is not insurer-paid or employer-paid claims; no benefit design, deductible, coinsurance, trend, taxes, loads or reinsurance is modelled; amounts are constant 2024 dollars.
- The predictive distributions are in-sample model-implied distributions of the full-development refit evaluated on development persons; the simulation describes the fitted models under the stated assumptions and is not observed out-of-sample performance.
- Household dependence is one latent Gaussian-copula factor per household estimated from two panels; it says nothing about employer-plan correlation, geographic or temporal common shocks, which are represented only by hypothetical stress scenarios.
- Shock scenarios are hypothetical stress levels, not forecasts or probabilities; no common-shock distribution is estimated from two years of data.
- Expected excess above fixed attachments is a mathematical exposure measure, not a stop-loss premium.
- Phase 5 showed that D1 and D2 overstate expected excess above fixed attachments out of fold; D2 additionally overstates the aggregate mean (retransformation); the mean-anchored sensitivities remove the mean bias but fail the frozen AC4 criterion, so no construction was promoted.
- Monte Carlo standard errors measure simulation noise only; they are not predictive uncertainty and no interval in this report is a confidence interval.
- The parameter refit sensitivity is a household bootstrap conditional on hyperparameters; it is not a design-based variance and ordinary household resampling ignores strata, PSUs and weights.
- The development pool holds fewer than 15 thousand persons, so large populations reuse most of the pool and composition spread is a lower bound.
- Synthetic validation does not prove validity for the MEPS population.

## 18. Figures

1. `fig14_01_aggregate_distributions.png` - Aggregate predictive expenditure distributions
2. `fig14_02_population_diversification.png` - Population-size diversification
3. `fig14_03_independent_vs_household.png` - Independent versus household-dependent uncertainty
4. `fig14_04_budget_exceedance.png` - Budget exceedance curves
5. `fig14_05_aggregate_var_es.png` - Aggregate VaR and ES
6. `fig14_06_individual_attachment_exposure.png` - Individual attachment-point exposure
7. `fig14_07_retained_vs_excess.png` - Retained versus excess expenditure
8. `fig14_08_aggregate_attachment_sensitivity.png` - Aggregate attachment-point sensitivity
9. `fig14_09_systematic_shocks.png` - Systematic expenditure shocks
10. `fig14_10_gamma_vs_lognormal.png` - Gamma versus log-normal model risk
11. `fig14_11_native_vs_anchored.png` - Native versus mean-anchored distributions
12. `fig14_12_mc_convergence.png` - Monte Carlo convergence


Regenerate (no simulation): `python -m healthcare_cost.financial_risk.run render --write`.
