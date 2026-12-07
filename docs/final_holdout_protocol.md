# Final holdout protocol (final-holdout-protocol-v1)

**Status: FROZEN.** Phase 7A, 2026-12-06. This protocol defines the single final evaluation on the sealed holdout HC-257. **It authorizes nothing**: HC-257 has not been extracted, parsed, inspected, summarized or evaluated, and access remains default-deny until a separate explicit human authorization naming this protocol's digest exists.

Protocol digest (sha256): `0a9da030537c1df9d2748b49d6429fbccfc563bb9923230728117f1d327af3c0`

No cryptographic signature is claimed; a freeze is a canonical digest plus an ordinary annotated unsigned local tag.

## authorized scope

- **holdout**: HC-257 remains sealed; this protocol grants no access
- **phase_7a**: preparation, validation and freeze of this protocol with synthetic data only
- **phase_7b**: requires a separate explicit human authorization naming this protocol's digest (template: configs/final_holdout_authorization_template.json, inactive)

## calibration and subgroups

- **audit_groups**: valid levels of evaluation-only variables with at most 12 levels, plus missing; evaluation-only
- **claims**: no causal discrimination or regulatory-compliance claim is made
- **decile_calibration**: bins formed from the holdout predictions of the evaluated model alone (ties by ascending index); no outcome is used to choose a boundary
- **predicted_quintiles**: from the holdout predictions of primary_ols alone
- **prior_year_groups**: fixed dollar edges (Phase 5)
- **suppression**: groups below 100 persons are suppressed with complementary suppression of the smallest remaining group when exactly one group is hidden

## code reference

- **dependency_files_sha256**:

  ```json
  {
   "src/healthcare_cost/analysis/__init__.py": "9b0982713fa036dba3c7c83f322390f8090d41aec6a5e5acd17dae1a45facbef",
   "src/healthcare_cost/analysis/associations.py": "cd20a5925982c0d2244e48b71fca7dd6eff584faf4634e6ce9128a82d7865837",
   "src/healthcare_cost/analysis/composition.py": "b99faa3a9bf2e72cd97957e6e4f80c9f55b4952754eb5aa55a9ab28a20ac786f",
   "src/healthcare_cost/analysis/diagnostics.py": "1a4a7aeb42121379372e4418288c3969025dbe1ed334e9550d9f19989ffea664",
   "src/healthcare_cost/analysis/disclosure.py": "9bb179740a959e333e7390b472a6ee43f6477941cdc13be3cc89031b003d7269",
   "src/healthcare_cost/analysis/dynamics.py": "5d46e26a1a05f326e1c7c6aa90eeb90ceb3ce480d8861d5473e49c82af56cad8",
   "src/healthcare_cost/analysis/figures.py": "146b421e09f70d43d436b4aae828e2bfe8006a181313cd155456d3d6beca2994",
   "src/healthcare_cost/analysis/markdown.py": "b5fc2321d69d449a7880954dd0a9744b848946996a1949d74d9931f67a8d99f5",
   "src/healthcare_cost/analysis/protocol.py": "927eac6f299bdd241c08430f943915d8dd0be5be884b50a62e3fb0e00fe2f40b",
   "src/healthcare_cost/analysis/report.py": "1a252514a0104a80a70b99383840716ef1d37e8afa8d7fd96c7c5ef4b8eb24b1",
   "src/healthcare_cost/analysis/run.py": "9c17bc2f5b1b11f8154df73a1dfa338ab13e3172656bd44598d9106b29a4ad27",
   "src/healthcare_cost/analysis/summaries.py": "ec84721e81b6b69c1d8a433ec3e6b70afe63b851c763104959ac495826d44ede",
   "src/healthcare_cost/analysis/weighted.py": "32dc10cc0b4398f09e709ef1d82a378a2072d41c8b6577e671c63036f7823b93",
   "src/healthcare_cost/data/__init__.py": "6a916e0540c86206fd09f854d13b431426f38c1d8c8b81488ac59cd6e95e1873",
   "src/healthcare_cost/data/access.py": "020ac6fa1391008582e0b5aa82c3f3f93a86cf8f4d44e85ef64e70d5fd296b57",
   "src/healthcare_cost/data/acquisition.py": "77f6a5309b6cf87132248dce22fc8f4e5c0842ed99d5cf278b9c55f37ef59a5a",
   "src/healthcare_cost/data/amendment_001.py": "9a2bbb4fcccf2b40c57f1234ec4355842014a02916bd5bc6f20b2af1da8ebb83",
   "src/healthcare_cost/data/cohort_counts.py": "64e828e28ecc565748820505304354f180227a8eceb35a0172d2ca6f1c249472",
   "src/healthcare_cost/data/cohort_counts_amendment.py": "c1f70f67c64ca309f647066f65e975eec2b99d0a0827d044baa852418567241c",
   "src/healthcare_cost/data/cohorts.py": "c30501fc451b51482b764234ebb879de28af6fe76b7dbdf35ec4fcbc44a47999",
   "src/healthcare_cost/data/cohorts_amendment.py": "a68af6256b4ea88e14cdb98a49accfe189870f95cd43d85b18d53ca7c03b327c",
   "src/healthcare_cost/data/dev_frame.py": "89bc0b5ab2d9dc6cb1a5c8686589e21514fbdd2c4e1d23475fbab9261ebb2e29",
   "src/healthcare_cost/data/eligibility.py": "aa55395f0223249c23c714d96e17d9ad1d8f0f6b12f67118d1c68487df30774e",
   "src/healthcare_cost/data/households.py": "45a59d14728e31d421ad89eddb2e7885b1dc661a4ff677cc5ffa2d4ee00f6b38",
   "src/healthcare_cost/data/ingest.py": "882ad027c49ebef51987c8c37511f59b492d9db44cc95c24349e3e6be67fdbc3",
   "src/healthcare_cost/data/layout.py": "69f73c63fb287643b04ab26ff2b58fec2a16f2de1ed4c97922601bfaa7804021",
   "src/healthcare_cost/data/price_index.py": "b981f0205abdb490234534c3d36668962153baa0208b2bf9fdaf92b2d08c74a6",
   "src/healthcare_cost/data/psu_folds.py": "0f8e577fd8fba2d49f413a85db1c19d170b182b8f63d8da49bf28dceb7a8131a",
   "src/healthcare_cost/data/registry.py": "939a5755c2bc8674a920613bf10bd1a76d5f3c07503ffc17703d8008c2f25e04",
   "src/healthcare_cost/data/registry_spec.py": "dfcff0846c1123d7de564efc9a76dcdf68e0d12044c91e5601bce3130f413248",
   "src/healthcare_cost/data/specification.py": "73e3b6186d95118a831847df9398b7ecfc848d53c2d82f0b36bb7371ac487e0e",
   "src/healthcare_cost/data/specification_v1.py": "c34e4cda5c009a9c95bd45f584d9502735214f5b1f5425a9765ca700eb974c76",
   "src/healthcare_cost/data/structural.py": "73d392b20e6b2e5247f9f4824f0ab00ab25bb779aca58b761cccbcef6b98caba",
   "src/healthcare_cost/data/structural_markdown.py": "3ddb5e1ee32a4c209c7197bcc053276602c93b4755cf7fbf09dd20d741a4a2b6",
   "src/healthcare_cost/data/structural_report.py": "a05df4849854e0b832d625826c1e7b4b86037c94ecc80256c0dfcb387b3e0a37",
   "src/healthcare_cost/evaluation/__init__.py": "17524e1da4cec8c00f28895b625c10df3e368eeef3fd386e74e586b42658f71f",
   "src/healthcare_cost/evaluation/high_cost.py": "933aa24d315a40d0e7307d37ac3d2ca2a6ff1d267ad9491ba9f39da501101dab",
   "src/healthcare_cost/evaluation/intervals.py": "956ddbdffaf90d4320736f9116757b86d09078cf17089083b8407b77f1fe6cb5",
   "src/healthcare_cost/evaluation/metrics.py": "cf4186799f2fc8456c2eb9384d837128f0823d385131429719c9b87ce82b9c52",
   "src/healthcare_cost/evaluation/pooling.py": "3fdad2d0a0a3ff0066641d5946344ec2adb67ba46adc92d67a80e4fcc8cddc72",
   "src/healthcare_cost/inference/__init__.py": "dd8dc6db57f26855b5ebbeafa6eb94490efe0fe63ac064e2351a8d032211a701",
   "src/healthcare_cost/inference/amendment_diagnostics.py": "a6c265c0b55ea2c01dc95c231279d3a3121af97a9ab5f638ccdf0dfda7cfbf10",
   "src/healthcare_cost/inference/amendment_methods.py": "00c4ce88cb4ff8c90e8cc89614394e4544c2893a610a6ab14ecd432f1b52040a",
   "src/healthcare_cost/inference/amendment_sim.py": "3375582e2d383841f657401254a215ae7a49877f2eba0d2c0e7f2fc0e3126909",
   "src/healthcare_cost/inference/amendment_validation.py": "fac07187147e50545c499fdc48d1a47432718e17bf90d1e3315f329f093c113c",
   "src/healthcare_cost/inference/bootstrap.py": "246d6c93a08638732a828776961c85387ed733b021f10d19b740d4f599d180a9",
   "src/healthcare_cost/inference/conditions.py": "5b7776c84b0fc3f44df8f20b6e376324d2f8247e5ad3f55a9f657e5fc6add8af",
   "src/healthcare_cost/inference/confirmatory.py": "31e170f8d703cce7e7e10aa792fd637fd3fe99e95f7bb8f161d2f6269ae9aa95",
   "src/healthcare_cost/inference/lonely_psu.py": "2f2ced20a14a32067d2c233b6984d43f9dd0b70f09e1d29532674d4c970116a4",
   "src/healthcare_cost/inference/multiplicity.py": "0c06059d229943b81cba83481f563aaae5371142d3e9a98330890a140810a3a4",
   "src/healthcare_cost/inference/synthetic.py": "cbb47d04686daf12b274823f82c0954cce6b9aeccca2c92808cd2980a9984e73",
   "src/healthcare_cost/inference/validation.py": "a552a52d33ba41ec5062cebc8d1f6a220dcbbfdb3e1f17fe225863729f3e0191",
   "src/healthcare_cost/modeling/__init__.py": "22093f2fa0d5f4054065ecfe3f637d4139b68bdffe469e17c478eedaa64f7023",
   "src/healthcare_cost/modeling/artifacts.py": "2b7f6bbe138e709b92a113caf4371387847fac878a5aeedd5fd45acbee591fec",
   "src/healthcare_cost/modeling/assemble.py": "b3f31c3adc52fd65f396815681bbda610ec2aeeb0a3fab4042d615685b1ac7ad",
   "src/healthcare_cost/modeling/budget.py": "8531ede3d80804d7a04d2b1a8bb2f2f8f46e8f10987cd5cb3500662c2236df93",
   "src/healthcare_cost/modeling/cv.py": "8d463c58f74a6fa3d5957ca1a6c48d57e04f1ab8ed2e0a0d7d9c4ff01a26ac1b",
   "src/healthcare_cost/modeling/data.py": "1604b669fed062540aec26301a73e845b0ee5b9db0fddad47095eb19b1132612",
   "src/healthcare_cost/modeling/develop.py": "959db132d81be5a8043655fb87ce895bd3d19b48a02e454d1e27291de3bd037e",
   "src/healthcare_cost/modeling/estimators.py": "96997246c6c5631593941de3de7959c6e32db6d55daf2fedff4287df618970c3",
   "src/healthcare_cost/modeling/evaluation.py": "3715f7821e7509f206e55929f483dcf2c2e96b9df62c66368b10ba9c0d202173",
   "src/healthcare_cost/modeling/execute.py": "1543ce97be95618bf447c449699e7aec1be73a5434873b4f74deb172d1cc4251",
   "src/healthcare_cost/modeling/guard.py": "9a16eb8cd8fb266fef7873529f97c68f57ad072a5f57fbc86ba374625936b06f",
   "src/healthcare_cost/modeling/hypotheses.py": "ef2b202b5aa9e95115bb3d834485cf604c3a4f4bfc9d7d3162d00cdfd96a7eb3",
   "src/healthcare_cost/modeling/loader.py": "e9c16a2dab8f41e2f945ce2871bdf98fd1c1d3723bbc187eac5cf632b61e9ef4",
   "src/healthcare_cost/modeling/metrics.py": "64122b4f595ef6ed00e1e14722af614a7f8e92b1ec2216bbbcb41977e807fdab",
   "src/healthcare_cost/modeling/preflight.py": "7545540e482e9bdfa579f11ec86f9ae090af5654bd7298977f23f016788b2727",
   "src/healthcare_cost/modeling/preprocess.py": "e5d9caf26fcd84a1961ac24cde0f90e401fb4ba3f428a6dc6c9a936fba3517bd",
   "src/healthcare_cost/modeling/protocol.py": "6b77fbb7e9f51eb3d83771a0c5145d9434c3a62338c0abcdbbf02696b80ccb1e",
   "src/healthcare_cost/modeling/reconcile.py": "b2fdf4f06c99ce8b42d546dcea7a7836326fd34c48a265325998dc80908738b1",
   "src/healthcare_cost/modeling/reportgen.py": "edf85699f1ea28d3c0003fa24724e9ef49fbb3e7fbab6d3ef2960521b7faede7",
   "src/healthcare_cost/modeling/run.py": "0bd13ff17e946ae019ad959f791c56defa74ffa96981930d8f42ca8843b1d970",
   "src/healthcare_cost/modeling/runner.py": "61c81afb87345042eb5efa7f878eda9042b362b419d5bb64ba44252b6685ebfb",
   "src/healthcare_cost/modeling/selection.py": "59c36e0b742a3f304fba82fec5fe34e5431ec9dd33cfe3704098e39313b09780",
   "src/healthcare_cost/modeling/spec.py": "4b8000f5cec38c8f3354048392cf92992498099cda6eeac0984ec5e441ca1105",
   "src/healthcare_cost/modeling/synthetic.py": "142fd3a0e43224653fa0a9f1bebf9892105a4e189b9aa4ae29503f8f8025e51b",
   "src/healthcare_cost/modeling/synthetic_validation.py": "a8fa7c8bf34e721e2bb95cdc528f96ad463d71cac27d5c465093ebdcb9a5eea4",
   "src/healthcare_cost/statistics/__init__.py": "b58912ea95d8fd38b7aa3960513c912dd8788c5e399de54802afbbaec7a3afef",
   "src/healthcare_cost/statistics/concentration.py": "6fc53d66a1a4de973a5e226d9b9e8a9a5ee9df97d665380b1780916c8ab6961e",
   "src/healthcare_cost/uncertainty/__init__.py": "4b48916e8356405a2dbeebb116bf4c0d5882f09c71f8b5d0d4f33f9ba761f9a9",
   "src/healthcare_cost/uncertainty/calibration.py": "5245bae117bd72165e9f1f016e96906cd6c6b278ddc2e3b01637ed1c986f13f4",
   "src/healthcare_cost/uncertainty/dists.py": "575d9bade89cc65d520afdd0fa0eff5facfb5f5aefd7bb95fb80fb5d24beb6a2",
   "src/healthcare_cost/uncertainty/evaluate.py": "3b727d9a5e369a06c7711b4299206871f45796829e48def943911a1b5a4a85cf",
   "src/healthcare_cost/uncertainty/executor.py": "581f3e55bc910c7324b9a786040d84b9f46e4e295da3140def37a4fc8940fb13",
   "src/healthcare_cost/uncertainty/fitters.py": "b3e6d0b83562df9cd502f57cf250c3a8022a43436965c1f2853cb97d966742c5",
   "src/healthcare_cost/uncertainty/guard.py": "f0b6a339f724516be1b100246d00502b597141fc2fc5f909b9c67a820d1fcd72",
   "src/healthcare_cost/uncertainty/manifest.py": "ecb1344826d4ed95d3053f98614a3db5a5415410203c42cb1422abe57515735d",
   "src/healthcare_cost/uncertainty/nested.py": "4aaa3632383c218921446353770e5a6e7795af75aa8d1a3c799e721a3e3f4123",
   "src/healthcare_cost/uncertainty/ols_stability.py": "4daba72f99e616db5e20089ef836601e497b0bc416ad591f9bad6b91d090960c",
   "src/healthcare_cost/uncertainty/preflight.py": "392ed67ed797e9d5bd710fffc47ca8968474f9f25fc82f0bc28494d448ec57ac",
   "src/healthcare_cost/uncertainty/protocol.py": "f3d80ac5b5d2fb408886213f6bb74416fb337a954edf5152e9a059c1d4ae542e",
   "src/healthcare_cost/uncertainty/reconcile4b.py": "111310da7a1c43ef4202c567c536293d2ecb60144e1d034c5aabc1264bdf00f8",
   "src/healthcare_cost/uncertainty/render.py": "56fd60cf8614e59935c0cf04516aa6182f03ea12f306a35c9966fc78b0b1ab48",
   "src/healthcare_cost/uncertainty/report.py": "a47f0e1a77512013ca86292cea538bbb9325a76b0d9a029a134fb3e811fa3142",
   "src/healthcare_cost/uncertainty/rerun_check.py": "feb75d1fb179e42490b224e3a507180294eae932071f5874d510e4515404089a",
   "src/healthcare_cost/uncertainty/run.py": "6db2bf9c5ceddfa7901911826ac2c9170874bc1a9baa71a423107b9a03049d90",
   "src/healthcare_cost/uncertainty/run_report.py": "c090fa2e52abd8713ccc0807b5f85f47d43b36b9d701dfb4bc9352568898ac1e",
   "src/healthcare_cost/uncertainty/scoring.py": "d4e4a852626324bd9095cf988e2329e830ea368548cd886ee2b790eed76c8769",
   "src/healthcare_cost/uncertainty/spec.py": "bb90a9e7d9478b5f858cbd9da5e9d446e234adee1d542963d6aface53a7bcec3",
   "src/healthcare_cost/uncertainty/store.py": "4236a89fd68fef99dc26270a1ca7e95dac1c593f2f1260c94aaef905f44b4662",
   "src/healthcare_cost/uncertainty/synthetic_validation.py": "900e07ae82fc9202588162363d22f3485f7e11782bee9e3dd58a2d97189f04d2"
  }
  ```
- **executor_modules_digest_sha256**: 1c3a3b8dd7b744914d05409dcbfad2f3c1fa5ac87a301458053eefba074274ce
- **files**:

  ```json
  {
   "artifacts.py": "bc1be754a925baf2a611cd0e8ffcd414feee9b1c7538d42857b91856bc9971ae",
   "evaluate.py": "78fe0c422055c153488c2eb9f0ef1e01785fc2f74dbe51a47d420db75758b1db",
   "executor.py": "c9f6fc263ca91c2ebfd7a586fa9692039329d76d513aadeed4bb5cb5188dd5bd",
   "fit.py": "49f77785eff7f00cfc3f3e00c27969442396b5630b0b2b2632876ec190624835",
   "frame.py": "ada5e99e51856a292c24b97261669ca647ca11eae7f8cc7aa3f9aae77ab3841e",
   "guard.py": "8557cc86ea3304d7cb98801b8a9bf2134f5aa2e9f3c9175bbfc02636c0c51b2c",
   "receipts.py": "9b3fc3c3fb9574af5adf412cc779ccf880466782992866a356d1d9e50f0ec19a",
   "run.py": "008d77015e3ee4fa0f7394b14c4a8a7b11419fd4291d8699023a48e1c5919508",
   "spec.py": "b1984675cc8bf6e8da48d92928a941da23b25143608bfea8b499f0cf2175a647"
  }
  ```

## disclosure

- **min_cell**: 11
- **min_group**: 100
- **rules**: cells below 11 suppressed; no person-level values; the executor refuses to write a report that fails the frozen disclosure audit

## distribution evaluation

- **alternative**: D1_two_part_gamma
- **anchoring**:

  ```json
  {
   "reason": "the frozen AC4 criterion failed in Phase 6; anchored distributions are not evaluated and stay a documented rejected sensitivity; OLS means are never combined with D2 variances or quantiles",
   "status": "excluded"
  }
  ```
- **baseline**: B0_training_marginal
- **diagnostic_only**: D3_tweedie_cpg (no distribution scores)
- **fitted_parameters**: exact full-development fitted parameters (manifest); no recalibration, no refit
- **implementation**: the unchanged Phase 5 scoring and summary functions (uncertainty.evaluate and uncertainty.scoring) applied to the holdout predictions; numerical safeguards are preserved; undefined or infinite scores are reported transparently
- **mandatory_baseline**: B1_prior_year_group_empirical
- **primary**: D2_two_part_lognormal
- **quantile_only**: D4_hgb_quantile (no full-distribution scores; no invented 95 percent interval)
- **scores**:

  ```json
  [
   "CRPS",
   "mixed log score",
   "common-level pinball loss",
   "implied mean RMSE",
   "aggregate bias",
   "zero-probability calibration",
   "positive-expenditure Brier score",
   "high-cost probability calibration",
   "interval coverage and width",
   "tail exceedance rates",
   "expected-excess calibration"
  ]
  ```

## eligibility and weights

- **candidate_rule**: persons are admitted to the prediction stage by the outcome-independent part of estimand A (first-year fields and design fields only); the second-year applicability guard is applied after predictions are sealed and cannot change a prediction
- **estimand_a**: YEARIND = 1, LONGWT > 0, applicable first-year and second-year total expenditure (nonnegative as written)
- **no_holdout_counts_in_7a**: no holdout cohort count has been or will be computed in Phase 7A; official documented counts supplied in the authorization are used only as structural expectations at execution
- **post_authorization_checks**: record counts, layout contiguity, feature columns, the documented ALL5RDS case count and the documented weighted population, stop on mismatch
- **primary_b_c**: estimand A intersected with ALL5RDS = 1
- **secondary_exploratory_status**: exploratory
- **secondary_private_payment**: exploratory and descriptive only (no private-payment model exists, no test, no hypothesis): estimand A restricted to PRVEVY1 = 1 with an applicable TOTPRVY2; observed mean, observed share of total expenditure and the LONGWT-weighted mean are reported; second-year coverage is never conditioned on; counts below 11 are suppressed
- **sensitivity**: expanded R7 B/C cohort (second-year decedents retained) is reported as a sensitivity only
- **weights**: single confirmation panel: LONGWT is used as written; the two-panel equal-weight pooling factor is NOT applied; weighted summaries are descriptive and no complex-survey variance is claimed

## feature policies

- **annual_condition_flags**: not promoted; the condition-flag sensitivity policy is not evaluated
- **audit_only_variables**: evaluation-only: never enter any model, threshold or boundary; used only for subgroup descriptions
- **invalid_or_unavailable_predictors**: a predictor that cannot be parsed is coded PARSE_FAILURE and handled as missing; a predictor outside the frozen registry stops execution
- **learned_preprocessing**: none on holdout: imputation indicators, scaling, encoding and every other learned object are fitted on the development training rows only and applied to holdout rows
- **missingness_and_codes**: documented reserved codes of the holdout layout make the cell missing with its code retained; a column absent from the layout is structurally unavailable (code -2); an undocumented negative value is retained as written and counted (never reinterpreted)
- **monetary**:

  ```json
  {
   "conversion": "each monetary value is converted with the factor of its own calendar year (first year for first-year amounts, second year for outcomes); realized future inflation is never a predictor",
   "currency": "constant 2024 dollars",
   "price_index_file_sha256": "af1548205e20409e2257978360567d871d0e7598989ea0163bf1f06b9b871f8c"
  }
  ```
- **negative_predictions**: frozen Phase 4 convention: predictions are floored at zero (nonnegative rule); raw predictions are retained for diagnostics
- **nonfinite_predictions**: any nonfinite holdout prediction stops execution (no contrast is computed on an incomplete prediction set)
- **ordering**: registry order of the policy; the executor verifies the predictor stage columns against the development columns
- **policies**:

  ```json
  {
   "no_prior_year_expenditure": {
    "columns_digest_sha256": "8e2d47fd0562d8b7888ba8b82aab32fa1da1b734994ab95cad32e56e64b6ba6e",
    "n_predictors": 35
   },
   "primary": {
    "columns_digest_sha256": "0028750948c8e74ac11f2b6b5f0d9acf395366bd62561ec1d37b991b449031d3",
    "n_predictors": 54
   }
  }
  ```
- **registry_sha256**: 30d8291d71533e5af0afc6fbd32b63427e5add5201ca8b43fd915a1c2fb258fb
- **unknown_categorical_levels**: a categorical level unseen in development is passed through the frozen encoder unchanged (all-zero indicators for unseen levels); no level is created or merged after access
- **unseen_valid_values**: valid numeric values outside the development range are kept; monotone transformations and scaling are the frozen ones; predictions above the frozen explosion ceiling stop execution

## final procedures

- **baselines**:

  ```json
  {
   "historical_mean": "constant: mean of full-development TOTEXPY2 (constant 2024 dollars)",
   "prior_year_persistence": "prediction = first-year total expenditure in constant 2024 dollars"
  }
  ```
- **calibrated_ols**: descriptive only: the Phase 5 calibration of the OLS prediction (cross-fitted on the three inner folds of the development rows), never selected or substituted after holdout access
- **construction**: Final procedures are reconstructed deterministically as the frozen Phase 4 and Phase 5 development-only procedures with training set = all 14,688 development persons (cohort A of HC-244 and HC-252), frozen seeds (cv.model_seed(5, 3) for the mean families, the Phase 5 seeds for the distributions), preprocessing learned on training rows only, and the accepted selected hyperparameters.  Nothing is retrained on or tuned with holdout records; the evaluation set at execution is development rows plus holdout predictor rows whose outcome is poisoned (NaN), so any use of a holdout outcome is impossible and visible.
- **development_dataset_digest_sha256**: 3bfe243858028f1bf4939e3512aa63d630447d6f260e11b3eecc1bb65356fa9e
- **distribution_candidates**:

  ```json
  {
   "alternative": "D1_two_part_gamma",
   "baseline": "B0_training_marginal",
   "carried_forward_two_part_configuration": "two_part|C=0.1,alpha=1.0",
   "diagnostic_only": "D3_tweedie_cpg",
   "mandatory_baseline": "B1_prior_year_group_empirical",
   "primary": "D2_two_part_lognormal",
   "quantile_only": "D4_hgb_quantile"
  }
  ```
- **hgb_selection_instability**: the full-development procedure selected hist-gradient-boosting (not random forest) although random forest was selected in all five outer folds; the instability is disclosed and the full-development selection is preserved; random forest is not substituted
- **hyperparameters_not_inferred_from_outer_folds**: True
- **manifest_digest_sha256**: e09e8bbcfad3fefe35e4ee9ef50a4a10fba34c1cd6810842c090a40dd40bd3fe
- **manifest_file_sha256**: c1b4e2f6dc95667e87abece8d6556aa110c6d11a317f551d9b9826ed750a1f4a
- **manifest_path**: configs/final_model_artifact_manifest.json
- **missing_artifact_rule**: an artifact missing at execution is reconstructed with the exact frozen development-only procedure and verified against the manifest before any holdout access
- **no_retraining**: no model is retrained, tuned or recalibrated on holdout records; the refit at execution trains on development rows only and must reproduce every development-part digest of the manifest before any holdout prediction is released
- **roles**:

  ```json
  {
   "actuarial": {
    "config": "tweedie|alpha=1.0,power=1.1",
    "family": "tweedie",
    "policy": "primary",
    "stage": "actuarial (H2 candidate, H3 comparator)"
   },
   "nonlinear": {
    "config": "hgb|loss=poisson,max_leaf_nodes=8,learning_rate=0.03,max_iter=300",
    "family": "hgb",
    "policy": "primary",
    "stage": "nonlinear (H3 candidate)"
   },
   "primary_ols": {
    "config": "ols|",
    "family": "ols",
    "policy": "primary",
    "stage": "overall (H4 candidate, traditional full-feature)"
   },
   "ridge": {
    "config": "ridge|alpha=1000.0",
    "family": "ridge",
    "policy": "primary",
    "stage": "stabilized descriptive mean candidate (never confirmatory)"
   },
   "traditional_reduced": {
    "config": "ols|",
    "family": "ols",
    "policy": "no_prior_year_expenditure",
    "stage": "H1 comparator (traditional, 35 predictors)"
   }
  }
  ```

## financial risk

- **attachments**: [25000.0, 50000.0, 100000.0, 250000.0]
- **exploratory_attachment**: 250000.0
- **interpretation**: observed/expected below 1 means the model overpredicts; undefined denominators are reported as undefined
- **limits**: one aggregate realization does not validate a 95 or 99 percent portfolio quantile; no dependence or shock parameter is refit on the holdout; no new scenario matrix is run; total expenditure is not insurer-paid claims
- **quantities**:

  ```json
  [
   "aggregate bias",
   "individual high-cost event frequency",
   "expected excess",
   "observed versus expected aggregate excess",
   "retained and excess identities",
   "conditional-quantile calibration",
   "upper-tail exceedance"
  ]
  ```

## freeze

- **frozen_on**: 2026-12-06
- **proposed_protocol_digest_sha256**: 21a27502291804a90a239c9d941e6c5a90913e78c1eacb013800a79fec6989da
- **signature**: none (no signing key configured; the tag is an ordinary annotated local tag)
- **tag**: final-holdout-protocol-v1

## holdout identity

- **archive_sha256**: 07727bb87e8400cbf735ee539b738e5eee668ebe010668f3eb3031561b526cb8
- **archive_size_bytes**: 4593805
- **documented_layout_file_sha256**: b5ad465bec26b94fe3df9b1f25923208a4f2a85afedb1695997193ffa5f15c74
- **member**: h257.dat
- **member_crc32**: 6e3d8b39
- **member_size_bytes**: 72244696
- **panel**: 28
- **source_id**: HC-257
- **years**: [2023, 2024]

## inference

- **condition_policy**:

  ```json
  {
   "alpha": 0.05,
   "condition_codes": [
    "C1_denominator_positive_and_finite",
    "C2_statistic_finite",
    "C3_variance_finite_and_positive",
    "C4_design_df_at_least_minimum",
    "C5_single_psu_strata_fraction_within_range",
    "C6_lonely_psu_scale_within_range",
    "C7_max_leave_one_psu_out_shift_within_range",
    "C8_max_psu_variance_share_within_range",
    "C9_p_value_computed_in_unit_interval"
   ],
   "max_leave_one_psu_out_shift_in_standard_errors": 0.5,
   "max_lonely_scale": 1.25,
   "max_psu_share_of_variance": 0.1,
   "max_single_psu_stratum_fraction": 0.15,
   "min_design_df": 100,
   "p_value_placeholder": 1.0
  }
  ```
- **conditions**:

  ```json
  [
   "C1_denominator_positive_and_finite",
   "C2_statistic_finite",
   "C3_variance_finite_and_positive",
   "C4_design_df_at_least_minimum",
   "C5_single_psu_strata_fraction_within_range",
   "C6_lonely_psu_scale_within_range",
   "C7_max_leave_one_psu_out_shift_within_range",
   "C8_max_psu_variance_share_within_range",
   "C9_p_value_computed_in_unit_interval"
  ]
  ```
- **degenerate_variance**: a zero or nonfinite variance fails condition C3 and the comparison is descriptive
- **descriptive_diagnostics**:

  ```json
  {
   "household_bootstrap": {
    "label": "descriptive only; ignores stratification and PSU clustering",
    "replicates": 20000
   },
   "rao_wu": {
    "label": "descriptive only; no nominal error control is claimed",
    "replicates": 20000
   }
  }
  ```
- **design_df**: number of PSUs minus number of strata
- **design_not_inspected**: the holdout design is not inspected before authorization; any design property is first observed during the authorized evaluation
- **failure**: a comparison failing any condition is reported descriptively (p-value shown as a diagnostic only) and enters the Holm family with the non-rejecting placeholder p = 1; the method is never switched
- **h4**: descriptive: fixed top-k capture does not account for uncertainty in the ranking cutoff; never a formal claim
- **interval**:

  ```json
  {
   "descriptive_rmse_interval": "household-cluster percentile bootstrap interval of the RMSE difference (descriptive only)",
   "formal": "two-sided 95 percent linearized t interval on the squared-loss difference theta = MSE_baseline - MSE_candidate (the construction of amendment 001); it is marginal and unadjusted for multiplicity",
   "not_dollar_rmse": "the interval is NOT a dollar-RMSE interval and is never described as one; the dollar RMSE difference is a point estimate"
  }
  ```
- **no_independent_sample_tests**: independent-sample t-tests and rank tests are never applied to paired predictions
- **null**: theta <= 0 (the candidate is not better); alternative theta > 0
- **source**: research specification v1 as amended by amendment 001 (approved) and amendment 002; frozen inference modules
- **statistic**: theta = MSE_baseline - MSE_candidate = sum_c N_c / sum_c D_c, N_c = sum over persons in PSU c of (e_baseline^2 - e_candidate^2), D_c = persons in PSU c
- **strata_and_psu_identifiers**: VARSTR and VARPSU as written
- **t_reference**: Student t with the design df; one-sided p-value for theta > 0
- **variance**: stratified PSU-clustered linearized (ratio) variance of the PSU totals with the frozen lonely-PSU scaling; unweighted

## interpretation

- **expenditure**: MEPS total expenditure is not insurer-paid or employer-paid claims
- **holdout_result**: a single evaluation: it is evidence about generalization to a later panel under the frozen procedures, not proof of causal or regulatory claims
- **population**: one survey panel is not an employer portfolio; no pricing, underwriting or savings claim is made

## libraries

- **numpy**: 2.5.5
- **pandas**: 3.1.2
- **scikit-learn**: 1.9.1
- **scipy**: 1.18.1
- **statsmodels**: 0.15.0

## lock files

- **requirements-phase3.lock**: 5ef48f6735a2dfd463b5c5eb47ffd401713e5bff6eed8832cf95e760e51f03a2
- **requirements-phase4.lock**: 82766de07db3c44cd5f4461b643f07f3b298f74a1e0fd42c35f01008f5c352ad
- **requirements.lock**: 829237ec3d726dad66191cb6c8db26f1a1d412c5c78fad809a6d2aec49790424

## metrics

- **descriptive_mean_models**: ["ridge", "calibrated_ols", "traditional_reduced", "actuarial", "nonlinear"]
- **h4_capture**:

  ```json
  {
   "capacities": {
    "top_10pct": 0.1,
    "top_1pct": 0.01,
    "top_5pct": 0.05
   },
   "k": "k = ceil(capacity fraction x n) in exact arithmetic",
   "no_capacity_optimization": true,
   "not_savings": "capture of realized expenditure is not a savings estimate",
   "principal": "top_5pct",
   "reported": [
    "exact capacity",
    "captured expenditure",
    "share",
    "absolute percentage-point and relative improvement over prior-year ranking",
    "uniform-random expectation using the actual k/n",
    "perfect hindsight",
    "fraction of hindsight"
   ],
   "ties": "ascending original index (frozen)"
  }
  ```
- **high_cost_discrimination**:

  ```json
  {
   "event": "y >= threshold (inclusive)",
   "metrics": [
    "prevalence",
    "ROC-AUC",
    "average precision",
    "precision and recall at the capacities"
   ],
   "scores": "mean predictions are ranking scores, not probabilities; no dedicated classifier is fitted",
   "sparse_rule": "fewer than 11 events or non-events: metrics suppressed; undefined metrics reported as None",
   "thresholds": [
    "fixed 25,000",
    "fixed 50,000",
    "fixed 100,000",
    "full-development lower-empirical 95th percentile"
   ]
  }
  ```
- **mean_table**:

  ```json
  [
   "RMSE",
   "MSE",
   "MAE",
   "signed error",
   "aggregate relative error",
   "observed/expected",
   "common-power Tweedie deviance (evaluation-only floor)",
   "Spearman rank correlation",
   "expenditure capture",
   "observed and predicted aggregates",
   "absolute and relative RMSE reduction against both mandatory baselines"
  ]
  ```
- **no_post_holdout_selection**: True
- **primary_mean_model**: primary_ols (uncalibrated)
- **thresholds**:

  ```json
  {
   "development_percentile": "lower empirical 95th percentile of full-development TOTEXPY2 in constant 2024 dollars (see the manifest); never estimated on the holdout",
   "exploratory_attachment": 250000.0,
   "fixed_dollars": [
    25000.0,
    50000.0,
    100000.0
   ]
  }
  ```

## multiplicity

- **alpha**: 0.05
- **amendment_note**: no change to the frozen multiplicity design is made or needed
- **amendment_required**: False
- **display**: every slot is displayed with its slot status; adjusted p-values are shown only for tested slots
- **family**: four-slot Holm over H1, H2, H3 and H4 at alpha = 0.05 (amendment 001)
- **h4_placeholder**: H4 holds the inactive placeholder p = 1 and is never described as tested
- **unavailable_comparison**: a comparison that cannot be tested keeps its slot with the placeholder p = 1 (the family is never shrunk)

## objectives

- **descriptive**: ["H4", "H5"]
- **direction**: a positive effect or statistic favors the candidate (the named hypothesis); the linearized statistic and the RMSE effect always carry the same sign and the executor stops if they disagree
- **directional_confirmatory**: ["H1", "H2", "H3"]
- **effect_definition**: RMSE_baseline - RMSE_candidate (positive favors the candidate)
- **hypotheses**:

  ```json
  {
   "H1": {
    "baseline": "traditional_reduced",
    "candidate": "primary_ols",
    "question": "incremental predictive value of access to prior-year expenditure information under the approved traditional model-selection procedure",
    "status": "confirmatory (formal inference conditional on C1-C9)"
   },
   "H2": {
    "baseline": "primary_ols",
    "candidate": "actuarial",
    "question": "selected actuarial procedure against the predefined OLS comparator",
    "status": "confirmatory (formal inference conditional on C1-C9)"
   },
   "H3": {
    "baseline": "actuarial",
    "candidate": "nonlinear",
    "question": "selected nonlinear procedure against the selected actuarial procedure",
    "status": "confirmatory (formal inference conditional on C1-C9)"
   },
   "H4": {
    "baseline": "prior_year_ranking",
    "candidate": "primary_ols",
    "question": "predictive ranking of the frozen overall conditional-mean procedure against ranking by historical (prior-year) expenditure",
    "status": "descriptive (placeholder p = 1 in the Holm family; never tested)"
   },
   "H5": {
    "baseline": null,
    "candidate": "primary_ols",
    "question": "aggregate expenditure forecasting accuracy (aggregate relative error and observed/expected)",
    "status": "descriptive"
   }
  }
  ```
- **interpretation**: failure to demonstrate superiority is not proof of equivalence or inferiority; formal claims exist only for H1-H3 and only when every condition C1-C9 holds
- **no_new_confirmatory_hypothesis**: True
- **population**: estimand A (unweighted): YEARIND = 1, LONGWT > 0 and applicable first- and second-year total expenditure, one confirmation panel
- **test_statistic**: theta = MSE_baseline - MSE_candidate = sum_c N_c / sum_c D_c, N_c = sum over persons in PSU c of (e_baseline^2 - e_candidate^2), D_c = persons in PSU c

## parent

- **amendment_001_digest_sha256**: d47fe154ec96d8183c930a66d6a163d1751785b063f170ac47fb6b8fd1d8d74f
- **amendment_002_digest_sha256**: c5edc7fb6bcf71009a84f496eee7c27691b1cb66894399a188a3753f90365f2a
- **financial_risk_protocol_digest_sha256**: 724a3996dad739b1d5645158b33e643f66f2b709d5b9221eb8abe9632a8ac37e
- **financial_risk_protocol_tag**: financial-risk-protocol-v1
- **model_development_protocol_digest_sha256**: fe5f63cdd1f806501cd3edbffc92066608a0eed0bbc015f003cef6028db30f2e
- **model_development_protocol_tag**: model-development-protocol-v1
- **phase6_checkpoint**: 3930552
- **phase6_results_sha256**: 9c4efaf1c7eb9edfd8d582fb1613b98e92397cbe19290a5655c3509c255b238c
- **phase6_tree**: 8df21b1
- **phase7a_preflight_sha256**: 7f00bf8ba93691b3b31f20f0b60b9db41c401e7194baecf4a344a43039def96e
- **phase7a_reconciliation_sha256**: 932c9506703eec01668086b3e8cdd4b802251c111da8d82ca7d339da9010fd33
- **predictive_uncertainty_protocol_digest_sha256**: 30f86187d6189d785392cb93e3de6f91162095e0a124f3b1793fb275ae15686e
- **predictive_uncertainty_protocol_tag**: predictive-uncertainty-protocol-v1
- **proposed_checklist_sha256**: 943296476c1d49a5d7139e60359805a56ba5c2594bb476c09a61e9eb85fe510b
- **research_specification_digest_sha256**: 114f2a421ac0683a26de3322962b7c5978ca82485ec3d811aaa673cccc380846
- **research_specification_tag**: research-spec-v1

## prohibited

- extract, parse, summarize, inspect record contents of, construct features from or evaluate HC-257 during Phase 7A
- issue or activate a holdout access authorization in Phase 7A
- call authorize_holdout, grant_extract or grant_parse for HC-257 except in denial tests
- use actual holdout records as test fixtures
- refit, retune, recalibrate or reselect any model, preprocessing object, threshold, capacity or calibrator using holdout records or outcomes
- estimate any threshold, bin boundary or percentile from holdout outcomes
- evaluate any metric not listed in this protocol as confirmatory
- substitute random forest for the selected hist-gradient-boosting procedure
- combine OLS means with D2 variances or quantiles (mean anchoring was rejected, AC4 failed)
- publish the repository, add a remote or push
- move an existing tag or claim cryptographic signing that was not performed
- open any holdout member other than the single authorized member

## reconciliation

- **amendment_001_historical_assertion**:

  ```json
  {
   "assertion": "no_additional_freeze_tag",
   "current_state_check": "governance.current_state verifies the registry of authorized subsequent tags",
   "status": "historical: written when only the specification tag existed; it fails by design after later registered tags and is preserved unchanged"
  }
  ```
- **amendment_note**: no substantive contradiction was found; no amendment 003 is proposed
- **amendment_required**: False
- **decisions**:

  ```json
  {
   "R1": "lower empirical quantile (Hyndman-Fan type 1), x_(ceil(0.95 n)), on the full development set in constant 2024 dollars; events are y >= threshold; the interpolated value is recorded as a diagnostic only",
   "R10": "frozen floor retained; raw predictions kept for diagnostics",
   "R11": "only observed-versus-expected aggregate and individual-excess accounting is reported on the holdout; no simulation scenario, aggregate VaR or ES is computed on a single realization",
   "R12": "no private-payment model exists; only observed descriptive quantities for the frozen secondary cohort are reported",
   "R13": "the development evidence made no claim; the holdout is the first confirmatory evaluation; no direction was chosen from development results",
   "R2": "the effect is the RMSE difference (point estimate); the formal interval is on the squared-loss scale and is never called a dollar-RMSE interval; the descriptive household bootstrap gives an RMSE interval, labelled descriptive",
   "R3": "H1 compares the two accepted full-development OLS fits (35-variable baseline, 54-variable candidate); this is the fixed translation of the nested procedure to its full-development selection and is not a new hypothesis",
   "R4": "no replacement was approved; the amendment-001 four-slot Holm is retained unchanged",
   "R5": "observed events are y >= t (frozen); predicted exceedance probabilities are those of the frozen distribution objects; expected-excess uses max(y - t, 0), which is unaffected by inclusivity",
   "R6": "primary inference on estimand A; B/C primary and R7 sensitivity are descriptive weighted summaries",
   "R7": "excluded from Phase 7; documented as a rejected sensitivity",
   "R8": "HC-257 is a single panel: LONGWT as written, the two-panel pooling factor is not applied, weighted summaries are descriptive",
   "R9": "household bootstrap and Rao-Wu are descriptive only with the frozen replicate count; the formal method is never switched"
  }
  ```
- **hypothesis_definitions_agree_with_model_development_protocol**: True
- **report**: reports/phase7a_reconciliation.json
- **report_sha256**: 932c9506703eec01668086b3e8cdd4b802251c111da8d82ca7d339da9010fd33
- **selected_procedures_match_locked_roles**: True
- **unresolved_items**: []

## recovery and post access policy

- **distinctions**:

  ```json
  {
   "deterministic_verification_rerun": "recomputation from the sealed predictions; must reproduce the recorded result digest; allowed after completion",
   "first_access": "first extraction of the authorized member (recorded in the EXTRACTED receipt)",
   "outcome_evaluation": "reading outcomes and scoring (once)",
   "prediction_generation": "refit and sealed predictions (once)",
   "report_regeneration": "re-rendering reports from the recorded result; allowed after completion"
  }
  ```
- **no_new_protocol**: no new protocol may be created after results are described as independent confirmation
- **post_access_defects**:

  ```json
  [
   "preserve all receipts",
   "stop for human review",
   "document the exposure",
   "distinguish mechanical corrections from methodological changes",
   "never silently reset the holdout state",
   "never retrain automatically"
  ]
  ```
- **resume**: an interrupted execution may resume only under the same protocol digest, the same artifacts and the same authorization; a second start is refused
- **untouched**: the holdout is no longer untouched after the first authorized access; this is recorded and never reset

## reproducibility

- **execution_environment**: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
- **threads**: 2
- **workers**: 2

## synthetic validation

- **n_checks**: 90
- **passed**: True
- **report**: reports/final_holdout_synthetic_validation.json
- **report_sha256**: cc3bd3acff5581bb18282a806d8ad794facfd8bd7bc2d9e5ed022a515a3fb281
- **statement**: synthetic validation checks mechanics against known answers on synthetic data only; no holdout record was used

## workflow

- **isolation**:

  ```json
  {
   "limitation": "the one fixed-width file contains predictors and outcomes together; the isolation is by projection and code boundary and is not physical separation",
   "outcome_stage": "reads only the outcome fields after the predictions are sealed",
   "prediction_stage": "receives only the predictor table; the holdout outcome is NaN in the modeling table so any use is visible",
   "predictor_stage": "field-level allowlist projection: the second-year outcome fields cannot be read; an attempt raises"
  }
  ```
- **operations**:

  ```json
  [
   "verify_protocol_and_artifact_digests",
   "verify_explicit_human_authorization",
   "verify_hc257_archive_checksum",
   "extract_authorized_member_only",
   "structural_validation",
   "apply_frozen_eligibility_and_feature_transforms",
   "generate_and_seal_predictions_before_outcome_scoring",
   "evaluate_frozen_metrics_and_hypotheses",
   "disclosure_reviewed_aggregate_reports",
   "immutable_execution_receipts"
  ]
  ```
- **outputs**: aggregate reports only; person-level values never leave memory; cells below 11 are suppressed
- **receipts**: append-only, read-only files, each naming the SHA-256 of the previous receipt
- **states**: ["SEALED", "AUTHORIZED", "ARCHIVE_VERIFIED", "EXTRACTED", "PREDICTORS_READ", "PREDICTIONS_SEALED", "OUTCOMES_READ", "EVALUATED", "REPORTED"]
- **steps**:

  ```json
  [
   "verify protocol, executor and manifest digests",
   "verify the explicit human authorization naming the exact digests",
   "verify the HC-257 archive checksum, size, member name, size and CRC-32 (metadata only)",
   "extract only the authorized member",
   "structural validation of the predictor stage",
   "apply the frozen eligibility and feature transforms",
   "generate and hash-seal predictions before any outcome is read",
   "read outcomes and evaluate the frozen metrics and hypotheses",
   "disclosure-reviewed aggregate reports",
   "immutable hash-chained receipts at every step"
  ]
  ```
