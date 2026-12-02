# Mathematical Foundations

Status: **implemented and unit-tested on synthetic inputs only** (Phase 1;
clarified in Phase 2A). Nothing in this document is a FROZEN research
specification; the frozen/unfrozen status of the research design is tracked in
`research_protocol.md`.

Phase 2A added two additive helpers (`concentration_is_defined`,
`aggregate_ratio_status`) and the clarifications in sections A, C and G. **No
existing function's numerical behavior was changed**; the regression and
convention tests are in `tests/test_conventions.py`.

Everything here is a *mathematical utility*: a deterministic function of a vector
the caller supplies. None of it is an *empirical estimator* (nothing is fit,
simulated or calibrated to data), and none of it is an underwriting, pricing or
reserving procedure. Which utility answers which research question, and under
which estimand (weighted or unweighted), is decided by the research protocol, not
by these functions.

Total healthcare expenditure is **not** insurer-paid claims, an employer's
financial liability or a premium. The risk functions below act on whatever
non-negative amounts they are given; mapping expenditure to a payer's liability
requires benefit-design and payer-source information that Phase 1 does not model.

## 0. Conventions common to all functions

| Topic | Convention |
|---|---|
| Inputs | Real numeric 1-D array-likes, non-empty, finite. NaN/inf raise `ValueError`; non-numeric (including `bool`, complex, strings, `object`) raises `TypeError`. |
| Copies | Inputs are copied to `float64` and never mutated. |
| Weights | Optional `sample_weight`: finite, non-negative, same length, strictly positive sum. Individual zeros are allowed and remove the observation. Weighted mean $=\sum w_i v_i/\sum w_i$; weighted total $=\sum w_i v_i$. |
| Summation | Sums use `math.fsum` (correctly rounded, order-independent). |
| Exactness | Quantile levels and fractions are read as shortest decimals and compared with exact rational arithmetic (see §D). |
| Return types | Python `float` (scalars) or `float64` arrays. |
| Error sign | $e_i=\hat y_i-y_i$. Positive = **over**-prediction. |

Module map and dependency direction: `evaluation` and `models` import
`financial_risk.aggregate_expenditure`; `statistics` and `financial_risk` are
otherwise independent. `data` holds the Phase 2A acquisition, layout-parsing and
registry-validation utilities (metadata only, no mathematics); `features` is
intentionally empty.

## A. Expenditure prediction metrics (`healthcare_cost.evaluation.metrics`)

For observations $i=1..n$, weights $w_i$ ($w_i\equiv1$ if omitted),
$W=\sum w_i$:

$$\mathrm{MAE}=\frac1W\sum w_i|e_i|,\quad
\mathrm{MSE}=\frac1W\sum w_i e_i^2,\quad
\mathrm{RMSE}=\sqrt{\mathrm{MSE}},\quad
\mathrm{Bias}=\frac1W\sum w_i e_i .$$

Aggregate forecast error (a *total*, not a mean) and its relative form:

$$\mathrm{AE}=\sum w_i\hat y_i-\sum w_i y_i=W\cdot\mathrm{Bias},\qquad
\mathrm{RAE}=\frac{\mathrm{AE}}{\sum w_i y_i}.$$

Identities exercised by the tests: $\mathrm{RMSE}^2=\mathrm{MSE}$;
$|\mathrm{Bias}|\le\mathrm{MAE}\le\mathrm{RMSE}$; $\mathrm{AE}=W\,\mathrm{Bias}$;
integer weights equal row replication; means are invariant to weight rescaling,
totals scale linearly, RAE is scale-free.

**RAE zero denominator** ($\sum w_iy_i=0$; $y$ must be non-negative). The relative
aggregate error is **mathematically undefined whenever the observed aggregate is
zero, including $0/0$**. The implementation returns values for these cases only
so that code stays total:

| Predicted aggregate | Result | Status (`aggregate_ratio_status`) | Nature of the value |
|---|---|---|---|
| exactly 0 | `0.0` | `zero_over_zero` | **convention** (zero absolute error); not a measured relative error |
| non-zero | `nan` | `undefined` | relative error undefined; no infinity or sentinel is invented |
| (observed total non-zero) | the ratio | `defined` | a genuine relative error, which may itself be a meaningful `0.0` |

Empirical reports must not mix the three: a `0.0` with status `zero_over_zero` is
different from a `0.0` with status `defined`. `aggregate_ratio_status` (added in
Phase 2A) is additive; it leaves `relative_aggregate_error` unchanged.

## B. Two-part models (`healthcare_cost.models.two_part`)

Let $Y\ge0$, $D=\mathbf 1\{Y>0\}$. By the law of total expectation,

$$E[Y\mid x]=P(D=1\mid x)\,E[Y\mid D=1,x]+P(D=0\mid x)\cdot0=p(x)\,\mu(x),$$

with $p\in[0,1]$ and $\mu\ge0$ the **dollar-scale** conditional mean of positive
spending. (A log-scale part-two model needs a retransformation step that belongs
to the estimator, not here.) `expected_expenditure` returns $p_i\mu_i$;
`expected_total_expenditure` returns $\sum w_ip_i\mu_i$. By linearity of
expectation the latter is the expected aggregate regardless of dependence between
persons; it carries no information on aggregate *variance*. Both $p$ and $\mu$ are
validated even when $p_i=0$.

## C. Expenditure concentration (`healthcare_cost.statistics.concentration`)

Unweighted, for non-negative $x_i$ with order statistics
$x_{(1)}\le\dots\le x_{(n)}$ and total $T=\sum x_i$. Survey-weighted
concentration remains deferred (a weighted definition has not been approved).

**Top-$k$ share.** $S_k=\sum_{j=n-k+1}^{n}x_{(j)}/T$ for integer $0\le k\le n$.
Ties at the cut cannot change $S_k$ because tied values are equal.
`top_k_indices` gives identities, ranked by value descending, **ties by ascending
original index** (stable sort), so rankings are deterministic.

**Fraction rounding.** `top_fraction_count(n, f, rule)` gives
$k=\mathrm{round}(f\,n)$ with $0\le f\le1$, evaluated exactly with $f$ read as its
shortest decimal. Rules: `ceil` (default; any positive $f$ selects $\ge1$ unit),
`floor`, `nearest` (half **up**, not banker's). Example: $n=100$, $f=0.07$ gives 7,
whereas `ceil(100*0.07)` in binary floating point gives 8 because
$100\times0.07=7.000000000000001$.

**Lorenz curve.** Vertices $(p_i,L_i)$, $p_i=i/n$, $L_i=\sum_{j\le i}x_{(j)}/T$,
$i=0..n$, piecewise-linear; exactly $(0,0)\to(1,1)$.

**Gini coefficient.**

$$G=\frac{\sum_i\sum_j|x_i-x_j|}{2n^2\bar x}
=\frac{\sum_{i=1}^{n}(2i-n-1)\,x_{(i)}}{n\,T}=1-2\cdot\mathrm{Area}(L).$$

*Derivation of the middle form.* $\sum_i\sum_j|x_i-x_j|=2\sum_{i<j}(x_{(j)}-x_{(i)})$.
In the ordered list, $x_{(i)}$ is the larger member of $i-1$ pairs and the smaller
member of $n-i$ pairs, so its net coefficient is $(i-1)-(n-i)=2i-n-1$. Hence the
double sum is $2\sum_i(2i-n-1)x_{(i)}$, and $2n^2\bar x=2nT$. The trapezoid area
under $L$ is $\frac1{2n}\sum_i(L_{i-1}+L_i)$, giving the last equality. This is the
plain sample version: its maximum is $(n-1)/n$, not 1; no $n/(n-1)$ correction.
Numerator and denominator are exact rationals, rounded once.

**Zero total (equal-share convention).** If $T=0$ the share of the total held by
any group is mathematically undefined ($0/0$). To keep the functions total the
project **assigns** each unit $1/n$ of the empty total: $S_k=k/n$, Lorenz =
diagonal, $G=0$. No NaN is produced. A single unit has $G=0$. These are
computational *conventions*, not observed shares: $k/n$ is what an equal split
would give, not something measured. A zero Gini from genuinely equal positive
expenditures is a meaningful zero; a zero Gini from an all-zero population is
this convention. `concentration_is_defined` (added in Phase 2A; additive) returns
`True` iff $T>0$, and empirical reporting must report an undefined/not-applicable
status when it is `False`.

## D. Financial risk (`healthcare_cost.financial_risk.measures`)

**Aggregate expenditure.** $\sum w_ix_i$. Finite values only; non-negativity is
*not* enforced because the same function aggregates signed errors and unconstrained
model outputs.

**Empirical distribution and quantile convention.** For weights $w_i$, total $W$,

$$F(t)=\frac1W\sum_iw_i\mathbf 1\{x_i\le t\},\qquad
Q(u)=\inf\{t:F(t)\ge u\},\ 0<u<1,$$

the lower (left-continuous) generalized inverse; larger values are worse.

**Value at Risk.** $\mathrm{VaR}_\alpha=Q(\alpha)$, $0<\alpha<1$. With unit weights
this is $x_{(\lceil n\alpha\rceil)}$ (Hyndman-Fan type 1; equal to NumPy
`method="inverted_cdf"`, used as an independent check). It is always an observed
value and never one carrying zero weight. Example, $n=10$: $\alpha=0.9\Rightarrow
x_{(9)}$ (the maximum is excluded when $n\alpha$ is an integer),
$\alpha=0.91\Rightarrow x_{(10)}$. $\alpha=0$ and $\alpha=1$ are rejected
($Q(0)=-\infty$; $\mathrm{ES}_1$ is a 0/0 limit).

**Expected Shortfall (integrated quantile).**

$$\mathrm{ES}_\alpha=\frac1{1-\alpha}\int_\alpha^1Q(u)\,du .$$

$Q$ is a step function: with cumulative weights $C_j=\sum_{i\le j}w_{(i)}$ it equals
$x_{(j)}$ for $u\in(C_{j-1}/W,\,C_j/W]$. The part of observation $j$'s mass above
the boundary is $m_j=\max\{0,\;C_j-\max(C_{j-1},\alpha W)\}$, so

$$\mathrm{ES}_\alpha=\frac{\sum_jx_{(j)}\,m_j}{\sum_jm_j},\qquad\sum_jm_j=(1-\alpha)W .$$

Worked example ($n=10$, $x=1..10$, $\alpha=0.85$): tail mass $=0.15$ with $0.05$ on
$x_{(9)}$ and $0.10$ on $x_{(10)}$, so $\mathrm{ES}=(0.05\cdot9+0.10\cdot10)/0.15
=9.\overline{6}$. The naive "mean of observations $\ge\mathrm{VaR}$" is *not* used:
with atoms it can be far from $\mathrm{ES}$ (the test with
$x=(0^{\times8},100,1000)$, $\alpha=0.75$ gives $\mathrm{ES}=440$ versus a naive
110). Properties tested: $\mathrm{ES}_\alpha\ge\mathrm{VaR}_\alpha$;
non-decreasing in $\alpha$; bounded by the maximum; translation and positive-scale
equivariance; weighted equals replicated sample; invariance to weight rescaling.

**Exactness.** $\alpha$ enters through its shortest decimal (`0.07` is $7/100$),
weights through their exact binary values, all in `fractions.Fraction`. Only the
final ES is rounded (once). This removes the `ceil(n*alpha)` drift above and makes
results independent of summation order.

**Excess of loss.** $\max(x_i-a,0)$ for finite non-negative $x_i$ and attachment
$a\ge0$. A pure single-layer function: no limit, coinsurance, annual-versus-claim
aggregation or benefit design. Illustrative tail exposure only, not a payer's
payment.

## E. Predictive-interval metrics (`healthcare_cost.evaluation.intervals`)

* **Coverage.** $\frac1W\sum w_i\mathbf 1\{l_i\le y_i\le u_i\}$. Intervals are
  **closed**; zero-width intervals are allowed; $l_i>u_i$ raises `ValueError`.
* **Mean width.** $\frac1W\sum w_i(u_i-l_i)$.
* **Pinball loss** at level $\tau\in(0,1)$, with $d_i=y_i-\hat q_i$:

$$\rho_\tau(d)=\max\{\tau d,\,(\tau-1)d\},\qquad
\frac1W\sum w_i\rho_\tau(d_i).$$

Non-negative; $\tau=\tfrac12$ gives $\tfrac12\mathrm{MAE}$. Under-prediction
($d>0$) is weighted by $\tau$, over-prediction by $1-\tau$; the population
minimizer is the $\tau$-quantile (tested: for $y=1..10$, $\tau=0.85$ the constant
forecast with minimum loss is $x_{(9)}=9$).

## F. Runtime bounds (`healthcare_cost.governance.runtime`)

Not mathematics, but a numerical convention: thread variables
(`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`) default to 2 if unset and
`resolve_n_jobs()` returns 2 unless a positive integer is passed. They only take
effect if set before NumPy is first imported; importing `healthcare_cost` first
ensures that.

## G. Individual versus aggregate risk (Phase 2A clarification; design only)

The Phase 1 `value_at_risk` and `expected_shortfall` act on a supplied vector,
optionally with person weights, and describe **the distribution of individual
expenditure across people** (a weighted cross-section). That is *not* the
distribution of an aggregate $S_n=\sum_{i=1}^nY_i$ over a portfolio.

* Weights $w_i$ in the individual measures are *population representation*
  weights: the weighted quantile asks "what spending level is exceeded by a
  given share of the represented population".
* An aggregate predictive distribution requires a joint model for
  $(Y_1,\dots,Y_n)$. Per-person quantiles cannot be summed to get an aggregate
  quantile: with $Y\in\{0,100\}$ equally likely, $Q_{0.7}(Y)=100$, so
  $\sum_{i=1}^2Q_{0.7}(Y_i)=200$, yet for two independent draws the sum takes
  $0,100,100,200$ with equal probability and $Q_{0.7}(S_2)=100$. (Independence
  is used here only to *illustrate* non-additivity; real work does not assume
  it.) The test `tests/test_conventions.py::test_individual_var_is_not_the_aggregate_var`
  records this.
* Dependence (household clustering, common year-level shocks), parameter and
  model uncertainty, survey sampling uncertainty and systematic trend risk enter
  the aggregate risk and are **separate** components; see `evaluation_design.md`
  Sec. 5. None is estimated in Phase 2A.
* Excess-of-loss: the per-person layer $E[(Y_i-a)_+]$ and the aggregate layer
  $E[(S_n-A)_+]$ are different objects; `excess_of_loss` implements only the
  per-person pointwise $(x-a)_+$.

## H. Known limitations

* Utilities are unweighted for concentration measures; weighted versions need an
  agreed survey estimand (see `survey_methodology.md`).
* VaR/ES treat the supplied vector as the *entire* distribution. They do not
  quantify sampling uncertainty, survey design effects or household clustering.
* Exact rational arithmetic is slower than floating point; fine for survey-sized
  vectors, not tuned for very large bootstrap loops (revisit if needed).
* No claim is made that any of these quantities is policy-, pricing- or
  regulation-relevant.
