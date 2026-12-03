# 7. Correlated sources: not counting the same evidence twice

## Intuition

Two economists say "recession likely" after reading the same yield curve. That is one piece of evidence, not two.
Naive Bayes would add both log-likelihood ratios and become far too confident; averaging would treat two genuinely
independent signals as one and become too timid. The right answer weights each source by how much *new* information
it adds given the others. Under a Gaussian model that weight has a closed form.

## Derivation

### The model

Let $\boldsymbol\ell = (\ell_1, \dots, \ell_k)$ be the sources' log-likelihood ratios relative to the prior. Model them
as jointly Gaussian given the outcome:

$$\boldsymbol\ell \mid Y = 1 \sim N(\boldsymbol\mu_1, C),\qquad \boldsymbol\ell \mid Y = 0 \sim N(\boldsymbol\mu_0, C),$$

with a common covariance matrix $C$ (the same assumption as linear discriminant analysis).

### Step 1: what calibration of a single source implies

A source is calibrated if its LLR *is* the LLR of observing it: the log ratio of its own two class-conditional
densities must equal $\ell$ itself. For one source with means $\mu_1, \mu_0$ and variance $s^2$:

$$\log\frac{N(\ell; \mu_1, s^2)}{N(\ell; \mu_0, s^2)} = \frac{(\mu_1 - \mu_0)\,\ell}{s^2} - \frac{\mu_1^2 - \mu_0^2}{2s^2}.$$

For this to equal $\ell$ for every $\ell$, the slope must be 1 and the intercept 0:
$\mu_1 - \mu_0 = s^2$ and $\mu_1 = -\mu_0$. So a calibrated Gaussian LLR has means $\pm s^2/2$: **the gap between
the class means equals the variance**, $\Delta_j = C_{jj}$.

### Step 2: the exact posterior given all sources

With $\boldsymbol\Delta = \boldsymbol\mu_1 - \boldsymbol\mu_0$ and the midpoint $\boldsymbol m = (\boldsymbol\mu_1 +
\boldsymbol\mu_0)/2$, the joint log-likelihood ratio of two Gaussians with a shared covariance is linear:

$$\log\frac{N(\boldsymbol\ell; \boldsymbol\mu_1, C)}{N(\boldsymbol\ell; \boldsymbol\mu_0, C)}
= \boldsymbol\Delta^\top C^{-1}(\boldsymbol\ell - \boldsymbol m).$$

For calibrated sources $\boldsymbol m = 0$ and $\boldsymbol\Delta = \operatorname{diag}(C)$, so

$$\boxed{\operatorname{logit}P(Y = 1\mid\boldsymbol\ell) = \operatorname{logit}\pi + \boldsymbol w^\top\boldsymbol\ell,
\qquad \boldsymbol w = C^{-1}\operatorname{diag}(C).}$$

### Step 3: special cases

* **Independent sources** ($C$ diagonal): $w_j = C_{jj}/C_{jj} = 1$. Naive Bayes is the exact answer.
* **$k$ equally strong sources with pairwise correlation $\rho$**: $C = s^2[(1-\rho)I + \rho\mathbf{1}\mathbf{1}^\top]$.
  Since $C\mathbf 1 = s^2(1 + (k-1)\rho)\mathbf 1$, we get $C^{-1}\mathbf 1 = \mathbf 1/[s^2(1 + (k-1)\rho)]$ and

  $$w_j = \frac{1}{1 + (k-1)\rho},\qquad \operatorname{logit}p = \operatorname{logit}\pi + \frac{\sum_j\ell_j}{1 + (k-1)\rho}.$$

  At $\rho = 0$ the LLRs add; at $\rho = 1$ (one source copied $k$ times) the combination is their average.
* **Equivalent number of independent sources.** The total discriminating power of the combination is
  $\boldsymbol\Delta^\top C^{-1}\boldsymbol\Delta$; dividing by a single source's average power gives
  $k_{\text{eff}} = \boldsymbol\Delta^\top C^{-1}\boldsymbol\Delta / \overline{\Delta}$, which equals
  $k/(1 + (k-1)\rho)$ in the equicorrelated case - the classic result of Clemen and Winkler (1985) on the limited
  value of information from dependent experts. Ten sources with correlation 0.5 are worth fewer than two
  independent ones ($10/5.5 = 1.8$).

### Step 4: estimating $C$

$C$ is estimated on training data as the pooled within-outcome covariance of the sources' LLRs,
$\hat C = [(n_1 - 1)\hat C_1 + (n_0 - 1)\hat C_0]/(n - 2)$, then shrunk toward its diagonal,
$(1-\lambda)\hat C + \lambda\operatorname{diag}(\hat C)$, with $\lambda$ chosen by blocked cross-validation inside the
training window. $\lambda = 1$ is naive Bayes; small $\lambda$ trusts the estimated correlations.

### Practical version: evidence groups

For hand-entered evidence (the evidence tree) there is no data to estimate $C$. The engine asks the user to put
related items in the same *dependence group* with a within-group correlation $\rho_g$, treats items within a group as
equally strong and equicorrelated and groups as independent:

$$\text{LLR}_{\text{total}} = \sum_g \frac{\sum_{i\in g}\ell_i}{1 + (k_g - 1)\rho_g}.$$

The difference between the naive sum and this total is shown as the "double-counting" that was removed.

### Point forecasts with correlated errors

For unbiased point forecasts $f_j$ of a quantity with error covariance $\Sigma$ (e.g. two inflation nowcasts), the
minimum-variance combination (Bates and Granger 1969; Winkler 1981) is $\boldsymbol w = \Sigma^{-1}\mathbf 1 /
(\mathbf 1^\top\Sigma^{-1}\mathbf 1)$ with error variance $1/(\mathbf 1^\top\Sigma^{-1}\mathbf 1)$. The same
structure, $\Sigma^{-1}$ applied to the sources, appears in both problems.

## Implementation

`src/pmpe/core/aggregation.py`: `dependence_adjusted_weights`, `equicorrelated_weight`,
`effective_number_of_sources`, `pooled_within_cov`, `shrink_to_diagonal`, `DependenceAdjustedBayes` (shrinkage fixed
or chosen by blocked cross-validation), `LDAPool` (the same model without the calibration restriction),
`grouped_evidence_llr`, `gls_combine_point`.

## Checks

`tests/test_aggregation.py`: sources simulated from the model are individually calibrated (slope 1); naive Bayes
equals the exact posterior when $\rho = 0$; the weights $C^{-1}\operatorname{diag}(C)$ reproduce the exact posterior
for correlated sources to $10^{-9}$; the equicorrelated weight and $k_{\text{eff}}$ formulas; with $C$ estimated from
10,000 cases the method beats naive Bayes out of sample and comes within 0.002 nats of the exact posterior.

## What the studies found

* **Simulation S1** (50 replications per setting): naive Bayes' excess log loss rises from 0 at $\rho = 0$ to
  0.10, 0.28 and 0.53 at $\rho = 0.3, 0.6, 0.9$; dependence-adjusted Bayes stays between 0.001 and 0.006.
* **Earnings (E)**: dependence-adjusted Bayes beats naive Bayes by 0.0019 nats per announcement (Holm p 0.002) -
  small, because the four sources overlap little - and beats the linear pool by 0.023.
* **Recessions (R)**: naive Bayes is the worst forecaster (0.497); the adjustment recovers most of the loss (0.293)
  but with 14 events cannot learn the weights well enough to beat simple averaging (0.266).

## Assumptions, limitations

* Gaussian LLRs with a common covariance are an approximation. Heavy tails (a source that is occasionally very
  sure) or class-dependent correlations break the closed form; stacking or the LDA pool relax parts of it.
* The method needs individually calibrated sources; the studies calibrate each source on training data first.
* Correlation estimated from a handful of events is noise; shrinkage and cross-validation are not optional.

![Excess log loss of four aggregators as the sources' correlation rises (simulation S1)](figures/s1_regret.svg)

## In the terminal

*Evidence tree* tab: put two items in one group, raise $\rho$, and watch the adjusted posterior move toward the
single-item answer while the naive one stays put.
