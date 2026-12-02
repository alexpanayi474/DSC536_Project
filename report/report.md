---
title: "AI-Powered Bayesian Inference: LLM priors for skin lesion diagnosis and for students' academic outcomes"
subtitle: "DSC536 project report, based on O'Hagan & Ročková (2025), arXiv:2502.19231"
author: "[TODO: names]"
geometry: margin=2.3cm
fontsize: 11pt
mainfont: Cambria
colorlinks: true
header-includes:
  - \usepackage{caption}
  - \captionsetup[figure]{labelformat=empty}
---

> **Notes for the group (delete before submission).**
>
> * **Structure.** Section 2 is the common theory. Section 4 is the classification part (PAD-UFES-20,
>   full write-up in `classification/06_report.md`) and Section 5 the regression part (Campus AI
>   Pulse). The regression part keeps only what parallels the classification: the posterior bootstrap
>   with the AI prior over a grid of $\alpha$, for the models with all covariates. The power prior,
>   PPI, the choice of $\alpha$ by CV and calibration, the one-predictor models and the v2 LLM run are
>   left out; the code and outputs are still in `regression/`.
> * **Numbers and figures** come from `classification/results/`, `regression/output_v3/` and
>   `report/figures/` (made by `report/make_report_figures.R` from the saved regression results).
>   Figure paths are relative to this file.
> * Items marked **[TODO]** need input.

# 1. Introduction

Labelled data are often scarce and expensive, while a large language model (LLM) can give a
prediction for every unlabelled case at almost no cost. These predictions carry information, but they
can be biased and cannot be treated as data. O'Hagan & Ročková (2025) propose a way to use them
coherently inside a Bayesian analysis: the AI is used to build the **prior**, its strength is a single
number $\alpha$ that can be read as "how many real observations the AI is worth", and the posterior is
computed by repeatedly fitting a model on real and AI-generated data with random weights.

We apply the method to two problems that differ in the kind of outcome and therefore in the loss
function that defines what we estimate:

* **Classification.** The diagnosis of a skin lesion (six classes) from clinical information
  (PAD-UFES-20). The parameter is a multinomial logistic regression, defined through the **cross
  entropy** loss. We ask whether an LLM prior improves the prediction of diagnoses for new patients
  when only 15% of the patients are labelled, how much weight the LLM should get, and how the prior
  changes what we learn about the coefficients.
* **Regression.** Students' critical-thinking score and CGPA from their characteristics and AI use
  (Campus AI Pulse 2026). The parameter is a linear regression, defined through the **squared
  error** loss. We ask whether an LLM prior improves the estimate of the effect of weekly AI hours,
  adjusted for all other covariates, when only 100 or 300 students are labelled.

Section 2 explains the theory step by step, for a reader who has not seen the paper, and shows where
the two problems differ. Section 3 lists the assumptions. Sections 4 and 5 are the two applications,
Section 6 compares them, and Sections 7 and 8 give the limitations and the conclusion.

# 2. Theory

## 2.1 The data and the unknown distribution

We write one record as $Z = (Y, X)$: an outcome $Y$ and a vector of features $X$. We observe $n$
labelled records $D_n = \{(Y_i, X_i)\}_{i=1}^n$ and $N$ unlabelled records, for which we only see
$X^*_1, \dots, X^*_N$. The basic assumption is

> **(A1)** The labelled records are independent draws from an unknown distribution $F_0$ of $(Y, X)$,
> and the unlabelled records come from the same population.

We do **not** assume a parametric model such as "$Y \mid X$ is normal with mean $X^\top\beta$". The
unknown is the whole distribution $F_0$ of the population. This is why the method is called
**non-parametric**: the object we put a prior on is a distribution, not a finite vector of
parameters.

## 2.2 The parameter is defined by a loss function

If there is no model, what do we estimate? The paper (Sec. 3, eq. 3.1) defines the parameter as a
property of the population: choose a loss $\ell(\theta; y, x)$ that says how badly the value $\theta$
describes a record, and take the value with the smallest average loss,
$$\theta(F) = \arg\min_{\theta} \int \ell(\theta; y, x)\, dF(y, x), \qquad \theta_0 = \theta(F_0). \tag{2.1}$$
**The loss decides which property of the population we ask about.** A simple example without
features: with $\ell(\theta; y) = (y - \theta)^2$ the minimiser is the mean of $F$, and with
$\ell(\theta; y) = |y - \theta|$ it is the median (standard results). If we knew $F_0$ we would know
$\theta_0$, so our uncertainty about $\theta_0$ is uncertainty about $F_0$. Replacing $F$ by the
empirical distribution of the data gives the familiar estimates (sample mean, least squares, maximum
likelihood).

The two parts of this project use the same definition (2.1) with different losses.

**Classification: cross entropy.** With $K$ classes, the multinomial logistic model gives class
probabilities
$$\pi_k(x; \theta) = \frac{\exp(x^\top \theta_k)}{\sum_{l=1}^{K} \exp(x^\top \theta_l)}, \qquad k = 1, \dots, K,$$
and the loss is the negative log probability of the true class,
$$\ell(\theta; y, x) = -\log \pi_y(x; \theta), \qquad
\theta(F) = \arg\min_\theta \int -\log \pi_y(x; \theta)\, dF(y, x). \tag{2.2}$$
The loss is small when the model gives a high probability to the class that actually occurs. With the
empirical distribution, (2.2) is the usual maximum likelihood fit of a multinomial logistic
regression. Coefficients are interpreted as contrasts against a reference class,
$\beta_k = \theta_k - \theta_{\mathrm{BCC}}$, because the softmax does not change if the same vector is
added to every $\theta_k$.

**Regression: squared error.** With a continuous outcome,
$$\ell(\theta; y, x) = (y - x^\top \theta)^2, \qquad
\theta(F) = \arg\min_\theta \int (y - x^\top \theta)^2\, dF(y, x), \tag{2.3}$$
and $\theta(F)$ is the population least-squares coefficient vector. With the empirical distribution,
(2.3) is ordinary least squares.

| | Classification (Section 4) | Regression (Section 5) |
|:---|:---|:---|
| Outcome $Y$ | one of 6 diagnoses | critical-thinking score (0 to 100) or CGPA (0 to 4) |
| Loss $\ell(\theta; y, x)$ | $-\log \pi_y(x;\theta)$, cross entropy | $(y - x^\top\theta)^2$, squared error |
| $\theta(F)$ | best multinomial logistic classifier under $F$ | best linear predictor under $F$ |
| Fit for a weighted $F$ | weighted multinomial logistic regression | weighted least squares |
| What we look at | predictions for new patients, coefficients | the coefficient of AI hours |

In both cases **the model does not have to be correct**. $\theta_0$ is the best logistic classifier or
the best linear approximation in the population, whatever the true relationship is.

## 2.3 The Dirichlet distribution

The prior we need is built from the Dirichlet distribution. A draw $w = (w_1, \dots, w_J)$ from
$\mathrm{Dir}(a_1, \dots, a_J)$ is a vector of positive weights that add up to one, a random
"die" with $J$ faces. Its density is
$$p(w) = \frac{\Gamma(a_1 + \dots + a_J)}{\Gamma(a_1) \cdots \Gamma(a_J)}\; w_1^{a_1 - 1} \cdots w_J^{a_J - 1},$$
and for $J = 2$ it is the Beta distribution. With $a_0 = \sum_j a_j$ (standard results):
$$\mathbb{E}[w_j] = \frac{a_j}{a_0}, \qquad \mathrm{Var}[w_j] = \frac{a_j (a_0 - a_j)}{a_0^2 (a_0 + 1)}. \tag{2.4}$$
The relative sizes of the $a_j$ set the average die, and their sum $a_0$ sets how close the draws are
to it. The $a_j$ can be read as imaginary counts: $\mathrm{Dir}(5, 1, 1)$ is "as if face 1 had been
seen 5 times and the others once".

**Conjugacy with the multinomial.** If we roll the die $n$ times and see face $j$ $c_j$ times, the
likelihood is multinomial, $p(c \mid w) \propto w_1^{c_1} \cdots w_J^{c_J}$. Multiplying by the
prior density gives
$$p(w \mid c) \propto w_1^{a_1 + c_1 - 1} \cdots w_J^{a_J + c_J - 1}, \qquad
w \mid c \sim \mathrm{Dir}(a_1 + c_1, \dots, a_J + c_J). \tag{2.5}$$
Prior imaginary counts plus observed counts, exactly as Beta prior and binomial data give a Beta
posterior. With $a = (1, \dots, 1)$ on the $n$ observed points the weights are those of Rubin's
**Bayesian bootstrap**.

## 2.4 The Dirichlet process prior with an AI base measure

A distribution of $(Y, X)$ is a die with infinitely many faces, one for every possible record. The
**Dirichlet process** (Ferguson, 1973) is the Dirichlet distribution for this case. We write
$$F \sim \mathrm{DP}(\alpha, F_{AI}), \tag{2.6}$$
which means that for every partition $A_1, \dots, A_r$ of the space of records,
$(F(A_1), \dots, F(A_r)) \sim \mathrm{Dir}(\alpha F_{AI}(A_1), \dots, \alpha F_{AI}(A_r))$. By (2.4),
$\mathbb{E}[F(A)] = F_{AI}(A)$: the **base measure** $F_{AI}$ is our prior guess of the population, and
the **concentration** $\alpha$ is how sure we are of it, a prior sample size (paper, Sec. 3.2).

**The base measure is built from the AI** (paper, Sec. 3.2.1). It is a distribution of the features
times a distribution of the outcome given the features,
$$f_{AI}(y^*, x^*) = f^X_{AI}(x^*)\; f^Y_{AI}(y^* \mid x^*),$$
where $f^X_{AI}$ puts mass $1/N$ on each unlabelled record (real features), and
$f^Y_{AI}(\cdot \mid x^*_j)$ is the **LLM's predictive distribution** for record $j$. In words:
pick an unlabelled case at random, and give it an outcome drawn from what the LLM says about it. The
prior therefore contains two kinds of trust: the LLM's own certainty about each case (a probability
0.95 or 0.5 for a class) is inside $F_{AI}$, and our overall trust in the LLM is $\alpha$. The LLM
must never see the labelled outcomes, otherwise the data would be used twice.

The two applications build $f^Y_{AI}$ differently.

* **Classification.** The LLM gives a probability $p_{jk}$ for each class $k$ of patient $j$. Then
  $F_{AI}$ is a discrete distribution on $NK$ points,
  $$F_{AI} = \sum_{j=1}^{N} \sum_{k=1}^{K} \frac{p_{jk}}{N}\, \delta_{(k,\, x^*_j)}. \tag{2.7}$$
* **Regression.** The LLM gives probabilities over value ranges (10 bins of width 10 for the
  critical-thinking score, 8 bins of width 0.5 for CGPA). An outcome is drawn by choosing a bin with
  these probabilities and then a value uniformly inside it, so $F_{AI}$ is continuous in $y$.

## 2.5 The posterior: real data plus AI

By the same conjugacy as (2.5), applied to every partition, the posterior is again a Dirichlet
process (Ferguson, 1973; paper, Sec. 3.2.2):
$$F \mid D_n \sim \mathrm{DP}(\alpha + n,\, G_n), \qquad
G_n = \frac{\alpha}{\alpha + n} F_{AI} + \frac{1}{\alpha + n} \sum_{i=1}^{n} \delta_{(Y_i, X_i)}. \tag{2.8}$$
**This is Bayes' rule**, posterior $\propto$ prior $\times$ likelihood, where the unknown is $F$, the
prior is (2.6) and the likelihood is $\prod_i F(\{(Y_i, X_i)\})$, the probability that the population
produces the observed records. Each real record counts as one observation and the AI counts as
$\alpha$ observations in total. Two limits are useful: $\alpha = 0$ uses only the real data (the
Bayesian bootstrap), and $\alpha \to \infty$ uses only the AI. On average the AI receives a share
$\alpha / (\alpha + n)$ of the total weight; with $n = 120$, $\alpha = 178$ gives 60% and
$\alpha = 1000$ gives 89%.

A draw of $F$ from (2.8) is, in practice, **a set of random weights on the real and the AI records**.

* **Classification.** Since $F_{AI}$ in (2.7) has only $NK$ points, a posterior draw is exactly
  $$F = \sum_{i=1}^{n} w_i\, \delta_{(Y_i, X_i)} + \sum_{j, k} w^*_{jk}\, \delta_{(k,\, x^*_j)},
  \qquad (w, w^*) \sim \mathrm{Dir}\Big(\underbrace{1, \dots, 1}_{n},\ \frac{\alpha p_{11}}{N}, \dots, \frac{\alpha p_{NK}}{N}\Big). \tag{2.9}$$
* **Regression.** $F_{AI}$ is continuous, so the paper's Algorithm 1 approximates it with $m$ draws
  $(Y^*_j, X^*_j)$ from $F_{AI}$, new in every iteration, each with parameter $\alpha/m$:
  $(w, w^*) \sim \mathrm{Dir}(1, \dots, 1, \alpha/m, \dots, \alpha/m)$. A larger $m$ gives a better
  approximation; $m$ is not the strength of the prior, $\alpha$ is.

## 2.6 From the weights to the coefficients: the posterior bootstrap

A draw of $F$ is a weighted set of records, so the integral in (2.1) becomes a weighted sum, and the
corresponding $\theta$ is the minimiser of a **weighted loss** (paper, eq. 3.8):
$$\theta^{(t)} = \arg\min_{\theta}\ \Big\{ \sum_{i=1}^{n} w^{(t)}_i\, \ell(\theta; Y_i, X_i)
+ \sum_{j} w^{*(t)}_j\, \ell(\theta; Y^*_j, X^*_j) \Big\}. \tag{2.10}$$
With the two losses of Section 2.2:

* **Classification**, cross entropy: $\theta^{(t)}$ minimises
  $-\sum_i w_i \log \pi_{Y_i}(X_i; \theta) - \sum_{j,k} w^*_{jk} \log \pi_k(x^*_j; \theta)$, a
  **weighted multinomial logistic regression**. Each unlabelled patient enters $K$ times, once with
  each class as the outcome, with a weight that is larger when the LLM thinks the class is likely.
* **Regression**, squared error: $\theta^{(t)}$ minimises
  $\sum_i w_i (Y_i - X_i^\top\theta)^2 + \sum_j w^*_j (Y^*_j - X^{*\top}_j\theta)^2$, a **weighted
  least-squares** fit with the closed form $\theta^{(t)} = (X^\top W X)^{-1} X^\top W y$, where $W$ is
  the diagonal matrix of the weights.

**A small example** (cross entropy, two classes, no features). The model is
$P(\mathrm{MEL}) = q = 1/(1 + e^{-\beta_0})$ and (2.10) is
$-(\sum w_{\mathrm{MEL}}) \log q - (\sum w_{\mathrm{BCC}}) \log(1 - q)$. Setting the derivative to zero
gives $q = \sum w_{\mathrm{MEL}} / \sum w$ and $\beta_0 = \log(\sum w_{\mathrm{MEL}} / \sum w_{\mathrm{BCC}})$:
the coefficient is the log ratio of the weights of the two classes. With features there is no closed
form, and the fit is computed numerically (`nnet::multinom` with weights).

**The algorithm** (paper, Algorithm 1). For $t = 1, \dots, B$: draw the weights as in Section 2.5 (in
the regression, also draw the $m$ AI records), then compute (2.10). The draws
$\theta^{(1)}, \dots, \theta^{(B)}$ are independent samples from the posterior of $\theta$: there is no
Markov chain, no burn-in and no convergence check, and the $B$ fits can run in parallel. From them we
get credible intervals for any coefficient and, in the classification, posterior predictive class
probabilities for a new patient (paper, eq. 5.1),
$$\hat\pi_k(x) = \frac{1}{B} \sum_{t=1}^{B} \pi_k(x; \theta^{(t)}), \qquad \hat y(x) = \arg\max_k \hat\pi_k(x). \tag{2.11}$$

## 2.7 What $\alpha$ does

The paper's Theorem 1 shows that, with $\alpha = \gamma n$ and $n$ large, the posterior of $\theta$ is
approximately normal and centred at the minimiser of
$\frac{1}{n}\sum_i \ell(\theta; Y_i, X_i) + \frac{\gamma}{m}\sum_j \ell(\theta; Y^*_j, X^*_j)$. The
posterior is therefore a compromise between the real-data fit and the fit on the AI data. **If the AI
is biased, the posterior is biased by an amount that grows with $\alpha$**: the method does not remove
the AI's bias, it controls how much of it we accept in exchange for lower variance. This is why
$\alpha$ is tuned, and why we report results over a grid of $\alpha$ (paper, Sec. 4.1).

# 3. Assumptions

* **Independent records (A1).** In the classification this is why we keep one lesion per patient
  (Section 4.1).
* **The LLM is external information.** It only sees the features of each case and general knowledge,
  never the labelled outcomes.
* **Loss-based target.** We estimate the best logistic classifier or the best linear approximation;
  the models need not be correct.
* **The LLM's stated probabilities mean something.** The prior uses the LLM's full predictive
  distribution, so it matters whether its probabilities reflect real knowledge and uncertainty.
* **Same population.** The unlabelled cases, whose features form $f^X_{AI}$, come from the same
  population as the labelled ones.

# 4. Classification: diagnosis of skin lesions (PAD-UFES-20)

## 4.1 Data and cleaning

PAD-UFES-20 (Pacheco et al., 2020) contains skin lesions from a dermatology programme in Brazil, with
clinical information collected at the visit; we use only this metadata, not the images. The outcome
has six classes: three cancers, basal cell carcinoma (**BCC**), squamous cell carcinoma (**SCC**) and
melanoma (**MEL**), the precancerous actinic keratosis (**ACK**), and the benign nevus (**NEV**) and
seborrheic keratosis (**SEK**). The features are age, sex, Fitzpatrick skin type, body region, two
diameters, lifestyle and background variables, and symptoms reported by the patient (itch, bleeding,
pain, and whether the lesion grew, changed or is raised).

The cleaning (script `01_clean.R`) removes three sources of leakage or dependence:

1. The variable `biopsed` is dropped, because every cancer was biopsied.
2. The raw file has one row per image; we keep one row per lesion, identified by the pair
   (patient, lesion), which gives 1891 lesions.
3. The patient variables are missing together only for benign lesions that were not biopsied, so
   missingness reveals the class. We keep complete cases only (1163 lesions).
4. To satisfy (A1), we keep **one random lesion per patient**: lesions of the same patient share
   patient variables and cannot be treated as independent.

The final data have **794 patients and 50 features** (after one-hot encoding; the answer "unknown"
is kept as its own level). The classes are strongly unbalanced: BCC 449 (56.5%), ACK 137, SCC 111,
NEV 46, MEL 31 and SEK 20 (2.5%). Always predicting BCC already gives an accuracy of 0.570, so the
main metric is the **macro F1**, the F1 score averaged with equal weight over the six classes.

The exploratory analysis (`02_eda.Rmd`) shows that age (NEV patients are much younger),
body region (BCC on the nose and face, ACK on the forearm and hands, NEV and MEL on the back) and the
symptoms (itch and bleeding for BCC, ACK and SCC; change and growth for MEL) carry most of the signal,
in line with clinical expectations.

## 4.2 The LLM prior

We used `claude-haiku-5-5` through the Anthropic API, **one call per patient** (script
`03_llm_prior.R`). Following the paper's Appendix A.1, a fixed system message explains
each feature and gives a clinical profile of each diagnosis from general medical knowledge; the case is
a list of features, and the model returns a probability for each class. The prompt contains nothing
learned from our data and was fixed before the full run. All 794 answers were valid, for about 0.36 US
dollars.

Evaluated against the true labels, the LLM's most likely class is correct for 41.1% of the patients,
below the 56.5% of always predicting BCC, but the average probability it gives to the true class is
0.29, well above the 0.167 of a uniform guess. The errors are systematic: BCC is often called SCC or
MEL. The LLM is therefore **informative but biased**, towards SCC and MEL and away from BCC.

## 4.3 Experimental design

We make **10 random splits** of the 794 patients, stratified by class (script `04_posterior_bootstrap.R`):
15% labelled ($n = 120$; on average 3 SEK and 5 MEL), 65% unlabelled ($N = 516$, whose LLM
probabilities form $F_{AI}$ as in (2.7)) and 20% test (158 patients, used only for evaluation). For
every split and every $\alpha$ in a grid of 18 values from 0 to 1000 we run the posterior bootstrap
with $B = 200$ weighted multinomial logistic fits and predict the test patients with (2.11). The
splits are the same for every $\alpha$, so comparisons are paired within splits. We also report four
references on the same splits: always predicting BCC, the LLM's most likely class, a fit on the AI
probabilities only (the limit $\alpha \to \infty$), and an ordinary fit on the labelled patients only.

## 4.4 Results

**Table 1.** References, mean over the 10 splits (standard deviation over splits).

| Reference | Macro F1 | Accuracy | Log loss |
|:---|---:|---:|---:|
| Always predict BCC | 0.121 (0.000) | 0.570 (0.000) | not defined |
| LLM most likely class | 0.340 (0.038) | 0.397 (0.036) | 1.483 |
| Fit on AI probabilities only | 0.360 (0.046) | 0.420 (0.039) | 1.446 |
| Fit on labelled patients only | 0.343 (0.034) | 0.553 (0.038) | 5.109 |

**Table 2.** Posterior bootstrap with the AI prior, mean over the 10 splits (standard deviation of the
macro F1), and paired comparison with $\alpha = 0$.

| $\alpha$ | Macro F1 | Accuracy | Log loss | Macro F1 minus $\alpha = 0$ | Splits better than $\alpha = 0$ |
|:---|---:|---:|---:|---:|---:|
| 0 | 0.342 (0.039) | 0.557 | 3.205 | | |
| 1 | 0.343 (0.049) | 0.560 | 2.137 | +0.000 | 6 of 10 |
| 10 | 0.377 (0.051) | 0.572 | 1.351 | +0.034 | 8 of 10 |
| 31.6 | 0.394 (0.059) | 0.584 | 1.212 | +0.052 | 9 of 10 |
| 100 | 0.409 (0.069) | 0.594 | 1.166 | +0.067 | 10 of 10 |
| 178 | 0.418 (0.055) | 0.582 | 1.177 | +0.075 | 10 of 10 |
| 316 | 0.415 (0.058) | 0.558 | 1.215 | +0.072 | 10 of 10 |
| 1000 | 0.395 (0.058) | 0.492 | 1.315 | +0.053 | 9 of 10 |

![**Figure 1.** Test macro F1 against $\alpha$, mean and one standard deviation over 10 splits; the
horizontal lines are the references of Table 1.](../classification/results/posterior_bootstrap/fig_macro_f1_vs_alpha.png){width=85%}

* **A small $\alpha$ does nothing.** Up to $\alpha \approx 3$ the AI rows carry less than 3% of the
  weight, and the macro F1 stays at the level of $\alpha = 0$.
* **A moderate to large $\alpha$ helps clearly.** The macro F1 is highest at $\alpha = 178$, 0.418
  against 0.342 at $\alpha = 0$, and the AI prior is better than $\alpha = 0$ in all 10 splits for
  $\alpha$ between 100 and 316. This is also better than both the labelled data alone (0.343) and the
  AI alone (0.360): **the two sources of information are complementary.**
* **The gain comes from recall on the rare classes.** The F1 of MEL rises from 0.15 to 0.32 and that of
  SCC from 0.22 to 0.30 ($\alpha = 0$ against $\alpha = 178$); SEK, with 3 labelled patients per
  split, stays very low with or without the AI.
* **Too much weight hurts.** At $\alpha = 1000$ (89% of the weight on the AI) the accuracy drops to
  0.492, because the posterior inherits the LLM's tendency to under predict BCC, as Theorem 1
  predicts.
* **Probabilities improve much more than labels.** The log loss falls from 3.2 to 1.2. With 120
  patients and 50 features the labelled-only fit is close to separating the data and gives extreme
  probabilities; the AI prior acts as a regulariser.

## 4.5 Full LLM probabilities against the most likely class

In the paper's skin example the AI enters through its most likely class only (Sec. 5.1). We use the
whole probability vector (2.7). To see whether this matters, we repeated the experiment with $p_j$
replaced by a one-hot vector on the most likely class, with the same splits, grid and $B$
(scripts `04b_argmax.R` and `06_compare_argmax.R`).

**Table 3.** Full probabilities against the most likely class, mean over 10 splits. "Splits better"
counts the splits where the full probabilities win.

| $\alpha$ | Macro F1, probabilities | Macro F1, most likely class | Splits better (F1) | Log loss, probabilities | Log loss, most likely class | Splits better (log loss) |
|:---|---:|---:|---:|---:|---:|---:|
| 10 | 0.377 | 0.389 | 4 of 10 | 1.351 | 1.632 | 10 of 10 |
| 100 | 0.409 | 0.403 | 6 of 10 | 1.166 | 1.650 | 10 of 10 |
| 178 | 0.418 | 0.396 | 7 of 10 | 1.177 | 1.760 | 10 of 10 |
| 562 | 0.411 | 0.387 | 8 of 10 | 1.264 | 2.193 | 10 of 10 |
| 1000 | 0.395 | 0.384 | 8 of 10 | 1.315 | 2.523 | 10 of 10 |

![**Figure 2.** Macro F1 (left) and log loss (right) against $\alpha$ for the full LLM probabilities and
for the most likely class only; the dashed line is $\alpha = 0$.](../classification/results/compare_argmax/fig_compare_argmax.png){width=95%}

Both versions help. In macro F1 the full probabilities are slightly better for large $\alpha$ (best
0.418 against 0.403), a tendency rather than a clear result (paired p values between 0.05 and 0.25).
In log loss they are better in all 10 splits at every $\alpha$ from about 2 on. A hard label treats an
uncertain LLM answer (say 0.5 against 0.4) as certain, so the posterior becomes overconfident as the AI
receives more weight; keeping the probabilities lets uncertain answers contribute little.

## 4.6 Inference on the coefficients

For one split and $\alpha = 178$ we compare the 200 posterior draws of the coefficients with 1000 prior
draws (the same fit without the labelled patients) and with the posterior at $\alpha = 0$
(script `05_inference.R`). Coefficients are contrasts against BCC; numeric features are
standardised.

**Table 4.** Selected effects, split 1: log odds against BCC with 95% credible intervals.

| Feature and contrast | Posterior, $\alpha = 178$ | Odds ratio | Posterior, $\alpha = 0$ | Prior: mean (sd) |
|:---|---:|---:|---:|---:|
| age, NEV vs BCC | $-1.35$ ($-2.18$, $-0.61$) | 0.26 | $-3.32$ ($-3.82$, $-2.68$) | $-1.33$ (0.60) |
| not raised, ACK vs BCC | 2.25 (1.09, 3.62) | 9.49 | 6.39 (5.02, 7.80) | 2.82 (0.95) |
| did not grow, ACK vs BCC | 1.96 (0.38, 3.50) | 7.12 | 9.70 (6.90, 11.60) | 0.63 (1.04) |
| changed, MEL vs BCC | 2.19 (0.50, 4.26) | 8.94 | 5.03 (3.06, 6.36) | 1.23 (1.29) |
| back, NEV vs BCC | 3.17 (0.85, 5.97) | 23.9 | 3.60 (1.98, 4.78) | 3.42 (1.71) |

![**Figure 3.** Posterior means and 95% intervals of the contrasts against BCC for the eight most
important features, split 1: AI prior with $\alpha = 178$ (blue) against $\alpha = 0$ (orange).](../classification/results/inference/split_01_alpha_178/fig_forest_top.png){width=85%}

The posterior with the AI prior agrees with the exploratory analysis and with clinical knowledge:
older age lowers the odds of a nevus, a lesion that is not raised or did not grow points to ACK, and a
lesion that changed points to melanoma. The prior and the data interact in an interpretable way: for
age the LLM already "knew" the effect (prior mean $-1.33$, posterior $-1.35$), while for growth the
data moved the belief far from the prior (0.63 to 1.96). The labelled-only posterior has much larger
coefficients with narrow intervals (175 of 250 intervals exclude zero, against 17 with the AI prior),
which reflects the near separation of 120 patients with 50 features rather than real evidence.

# 5. Regression: AI use and students' academic outcomes

## 5.1 Data

*Campus AI Pulse 2026* (Aamir, 2026) is a **synthetic** dataset of 1200 students with demographics,
study programme, university AI policy, AI-tool use, study habits, critical-thinking score (0 to 100)
and CGPA (0 to 4). We use it to study how the method behaves, not to draw conclusions about real
students. The model uses **11 covariates**: age, gender, country, university type, programme, year of
study, university AI policy, main AI tool, AI hours per week, percentage of assignment work done with
AI, and study hours per week (36 columns after dummy coding). Variables that describe consequences of
AI use measured at the same time as the outcomes are left out.

The quantity of interest is the **coefficient of AI hours per week, adjusted for all other
covariates**. The signal is weak and the coefficient is hard to estimate: AI hours are strongly
correlated with the percentage of assignment work done with AI ($r = 0.87$), so the adjusted
coefficient has a large variance when few students are labelled. On all 1200 students the adjusted
least-squares coefficient is $-0.46$ for critical thinking and $0.008$ for CGPA.

## 5.2 The LLM prior

We used `gpt-oss-120b` through the Groq API, **one student per call**, with a prompt in the style of
the paper's Appendix A.1 (role, meaning and scale of every feature, task, output format) and
temperature 0.7 (script `llm_prior_labels_v3.R`). Unlike in the classification, the prompt gives
no expert guidance on how each feature affects the outcomes, because here that would mean writing our
own answer into the prior. The LLM returns a probability for each value range of each outcome, which
defines $f^Y_{AI}$ (Section 2.4). This is the regression counterpart of asking for class
probabilities: it keeps the LLM's uncertainty instead of a single predicted value.

**Table 5.** LLM predictions (mean of the LLM's distribution) against the hidden true outcomes, 900
unlabelled students. The last column is the AI-hours coefficient of the model with all covariates,
fitted to the LLM predictions and to the true outcomes of the same students.

| Outcome | | Mean | Correlation with truth | MSE | AI-hours coefficient, all covariates |
|:---|:---|---:|---:|---:|---:|
| Critical thinking | LLM | 62.4 | 0.09 | 158 | $-0.055$ |
| | truth | 61.8 | | 138 (variance) | $-0.381$ |
| CGPA | LLM | 2.88 | 0.05 | 0.21 | $-0.0002$ |
| | truth | 3.05 | | 0.15 (variance) | $0.0098$ |

The LLM cannot predict individual students (correlations near zero, MSE larger than the variance), and
after adjusting for the other covariates its predictions imply **almost no effect of AI hours** on
either outcome. The AI is therefore not informative about the coefficient itself; it mainly says
"the effect is close to zero".

## 5.3 Experimental design

The students are split into labelled and unlabelled sets (script `regression_power_prior.R`, v3
labels). We use $n = 100$ and $n = 300$ labelled students and the values 0, 1, 3, 10, 30, 100, 300 and
1000 for $\alpha$, plus $\alpha = m$, which treats every AI row like a real row (1:1 pooling). The posterior bootstrap
uses $B = 200$ weighted least-squares fits, the version of Algorithm 1 with $m$ AI records drawn anew
in each iteration (Section 2.5), and 90% credible intervals from the 5% and 95% quantiles, as in the
paper.

* **Saved split:** $m = 900$ unlabelled students form $F_{AI}$, and the labelled students are drawn
  from the other 300.
* **100 random splits:** in each split 600 of the 900 unlabelled students form $F_{AI}$, the labelled
  students are drawn from the remaining students, and the "truth" is the least-squares coefficient on
  all students not used as labelled data. We report bias, root mean squared error (RMSE), coverage of
  the 90% interval, its width, how often the sign is correct, and in how many splits the estimate is
  closer to the truth than at $\alpha = 0$.

## 5.4 Results

**Table 6.** AI-hours coefficient, model with all covariates, posterior bootstrap, 100 random splits
($m = 600$, so $\alpha = 600$ is 1:1 pooling).

| Outcome | $n$ | $\alpha$ | Bias | RMSE | Coverage | Width | Correct sign | Closer than $\alpha = 0$ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Critical thinking | 100 | 0 | $-0.045$ | 0.639 | 0.84 | 1.67 | 0.79 | |
| | | 10 | 0.011 | 0.542 | 0.89 | 1.72 | 0.83 | 0.76 |
| | | 30 | 0.091 | 0.435 | 0.96 | 1.75 | 0.82 | 0.79 |
| | | 100 | 0.207 | **0.350** | 0.97 | 1.63 | 0.84 | 0.73 |
| | | 300 | 0.300 | **0.349** | 0.98 | 1.42 | 0.84 | 0.65 |
| | | 600 | 0.338 | 0.361 | 0.99 | 1.29 | 0.90 | 0.62 |
| | | 1000 | 0.363 | 0.381 | 0.97 | 1.22 | 0.87 | 0.56 |
| | 300 | 0 | $-0.074$ | 0.340 | 0.84 | 0.90 | 0.98 | |
| | | 30 | $-0.022$ | 0.304 | 0.86 | 0.94 | 0.98 | 0.62 |
| | | 100 | 0.054 | **0.270** | 0.92 | 0.98 | 0.97 | 0.58 |
| | | 300 | 0.163 | 0.272 | 0.94 | 1.03 | 0.95 | 0.50 |
| | | 1000 | 0.275 | 0.317 | 0.92 | 1.04 | 0.97 | 0.37 |
| CGPA | 100 | 0 | 0.0012 | 0.0205 | 0.83 | 0.053 | 0.68 | |
| | | 10 | 0.0002 | 0.0175 | 0.94 | 0.063 | 0.69 | 0.78 |
| | | 30 | $-0.0010$ | 0.0137 | 0.99 | 0.068 | 0.72 | 0.81 |
| | | 100 | $-0.0033$ | 0.0097 | 1.00 | 0.066 | 0.73 | 0.81 |
| | | 300 | $-0.0055$ | **0.0080** | 1.00 | 0.060 | 0.74 | 0.80 |
| | | 1000 | $-0.0074$ | 0.0083 | 1.00 | 0.052 | 0.64 | 0.73 |
| | 300 | 0 | $-0.0014$ | 0.0115 | 0.78 | 0.030 | 0.76 | |
| | | 30 | $-0.0020$ | 0.0107 | 0.86 | 0.033 | 0.80 | 0.66 |
| | | 100 | $-0.0028$ | 0.0096 | 0.96 | 0.038 | 0.82 | 0.68 |
| | | 600 | $-0.0058$ | **0.0083** | 1.00 | 0.043 | 0.83 | 0.62 |
| | | 1000 | $-0.0067$ | 0.0087 | 1.00 | 0.044 | 0.73 | 0.56 |

![**Figure 4.** RMSE (top) and coverage of the 90% interval (bottom) of the AI-hours coefficient
against $\alpha$, model with all covariates, 100 random splits; dotted line: nominal 90%.](figures/reg_rmse_coverage.png){width=95%}

![**Figure 5.** Posterior mean and 90% interval of the AI-hours coefficient against $\alpha$ on the
saved split ($m = 900$), model with all covariates; dashed line: truth.](figures/reg_alpha_path.png){width=95%}

* **With few labelled students the AI prior reduces the error a lot.** For critical thinking with
  $n = 100$ the RMSE falls from 0.639 at $\alpha = 0$ to 0.35 at $\alpha = 100$ to 300 (45% lower),
  and for CGPA from 0.0205 to 0.0080 at $\alpha = 300$ (61% lower). The estimate is closer to the truth
  than at $\alpha = 0$ in 73% to 81% of the splits for $\alpha$ between 10 and 100.
* **The gain comes from variance, not from information about the effect.** The LLM implies an
  adjusted effect close to zero (Table 5), so the AI prior pulls the coefficient towards zero. With
  100 students the labelled-only estimate is so noisy (interval width 1.67) that this shrinkage
  reduces the error even though it adds bias: the bias for critical thinking grows from $-0.04$ to
  $+0.36$ as $\alpha$ grows, in line with Theorem 1. On the saved split (Figure 5) the posterior moves
  from $-0.75$ at $\alpha = 0$ towards $-0.11$ at $\alpha = 1000$, past the truth ($-0.42$).
* **With more labelled students the gain is smaller and the optimum earlier.** For critical thinking
  with $n = 300$ the RMSE falls only from 0.340 to 0.270 at $\alpha = 100$ and rises again for larger
  $\alpha$, where the bias dominates.
* **Coverage.** At $\alpha = 0$ the 90% intervals cover the truth in only 78% to 84% of the splits:
  with 36 coefficients and 100 or 300 students, the Bayesian bootstrap intervals are too narrow. A
  moderate $\alpha$ brings coverage to or above the nominal level; for CGPA with a large $\alpha$ the
  intervals become conservative (coverage 1.00).

# 6. Discussion: the two applications side by side

**One method, two losses.** In both parts the prior and the computation are identical: a Dirichlet
process centred on the LLM's view of the population, sampled by random Dirichlet weights on real and
AI records. Only the loss changes, cross entropy for the diagnosis and squared error for the scores,
and with it the fit inside the loop: weighted multinomial logistic regression or weighted least
squares. This is the main practical appeal of the paper's formulation: any model that is fitted by
minimising a loss can receive an AI prior in the same way.

**What the AI contributed.** In the classification the LLM carried real knowledge about how symptoms,
body region and age relate to each diagnosis, so a large weight ($\alpha \approx 100$ to 300, more
than the 120 labelled patients) improved the predictions and helped most for the rare classes where
the labelled data are thinnest. In the regression the LLM had no useful knowledge about the adjusted
effect of AI hours; it implied an effect near zero. The prior still reduced the error with 100
labelled students, but as a shrinkage device that trades bias for variance, not as a source of
information. The same $\alpha$ can therefore mean very different things depending on what the AI
knows.

**What $\alpha$ does.** Both parts show the pattern predicted by Theorem 1: a small $\alpha$ changes
nothing, a moderate $\alpha$ helps, and a large $\alpha$ moves the posterior towards the AI's beliefs
and their biases (the drop of accuracy to 0.49 in the classification, the growing bias in the
regression). The best $\alpha$ was of the order of the number of labelled cases or larger, and it
was smaller when more labelled data were available.

**Keeping the AI's uncertainty matters.** In the classification, keeping the full probability vector
instead of the most likely class gave a slightly better macro F1 and a clearly better log loss. In the
regression the prior is likewise built from the LLM's distribution over value ranges rather than a
single predicted value. In both cases this lets uncertain AI answers count less than confident ones.

**The AI prior as a regulariser.** With many coefficients and few labelled cases (50 features and 120
patients; 36 columns and 100 students) the labelled-only posterior was unstable: extreme
probabilities and coefficients in the classification, noisy estimates and undercovering intervals in
the regression. In both, the AI prior stabilised the fit.

# 7. Limitations

* **$\alpha$ is not chosen honestly.** We report results over a grid and point to the best values in
  hindsight, as in Figure 1 of the paper. In the classification the best $\alpha$ is chosen on the
  test sets, so the gain at the best value is optimistic. A clean evaluation would choose $\alpha$ on
  the labelled data only (cross validation, or the calibration of the paper, Sec. 4.1) and report test
  performance at that value.
* **The AI's bias is weighted, not corrected.** A large $\alpha$ pulls the posterior towards the
  LLM's beliefs whether they are right or wrong.
* **Small data and few splits.** 10 splits in the classification with 3 to 7 labelled patients in the
  three smallest classes; one split for the coefficient inference.
* **Data choices.** In the classification, complete cases and one random lesion per patient; four
  lesions recorded with a diameter of 0 mm were kept (their photographs show a lesion, so the value
  is missing rather than zero); and the many "unknown" answers for growth and change, almost absent
  for ACK, may carry information about the class. The regression data are synthetic.
* **One LLM and one prompt per part.** Results depend on the elicitation, and a different model or
  prompt could give a different prior. PAD-UFES-20 is public, so the LLM may have seen it.

# 8. Conclusion

We applied the AI-powered Bayesian inference framework of O'Hagan & Ročková to a six-class diagnosis
problem and to a linear regression, using an LLM to build a Dirichlet-process prior on the population.
The same posterior bootstrap was used in both, with the cross entropy and the squared error as losses.
In the classification, an informative but biased LLM raised the test macro F1 from 0.34 to 0.42 with
15% labelled patients, better than either the labelled data or the LLM alone, and keeping the LLM's
full probabilities gave better calibrated predictions than its most likely class. In the regression,
the LLM had no knowledge of the adjusted effect of AI use, and the prior helped only by shrinking a
very noisy estimate towards zero, at the cost of bias. The method offers a simple and explicit way to
borrow from an AI, with one interpretable tuning parameter, but how much to borrow depends on what the
AI actually knows, and this has to be learned from the labelled data.

# 9. Reproducibility

Open `DSC536_Project.Rproj` (renv active) and run from the project root, in this order.

* **Classification**, folder `classification/`: `01_clean.R` (cleaned data), `02_eda.Rmd` (knit),
  `03_llm_prior.R` (Anthropic API, answers stored in `data/llm_classification/`),
  `04_posterior_bootstrap.R`, `04b_argmax.R`, `05_inference.R` and `06_compare_argmax.R`. Results
  are written to `classification/results/`.
* **Regression**, folder `regression/`: `llm_prior_labels_v3.R` (Groq API, answers stored in
  `data/llm/`), then `Sys.setenv(LLM_TAG = "v3")` and `regression_power_prior.R`. Results are written
  to `regression/output_v3/`.
* **Report**, folder `report/`: `make_report_figures.R` (regression figures and table from the saved
  results, written to `report/figures/`), then `build_pdf.R`.

All seeds are fixed. The LLM answers are stored and should be kept, because repeating the API calls
costs money and may give different answers. The full classification write-up, with all tables, is in
`classification/06_report.md`.

# Use of AI tools

**[Agree the wording with the group.]** AI tools were used to help understand the paper and to write
and debug parts of the R code and of this report. All analysis choices, results and interpretations
were checked by the authors.

# References

* O'Hagan, S. and Ročková, V. (2025). AI-Powered Bayesian Inference. arXiv:2502.19231.
* Ferguson, T. S. (1973). A Bayesian analysis of some nonparametric problems. *Annals of Statistics*
  1(2), 209–230.
* Rubin, D. B. (1981). The Bayesian bootstrap. *Annals of Statistics* 9(1), 130–134.
* Pacheco, A. G. C. et al. (2020). PAD-UFES-20: a skin lesion dataset composed of patient data and
  clinical images collected from smartphones. *Data in Brief* 32, 106221.
* Aamir, M. (2026). *Campus AI Pulse 2026: Student AI Usage & Academic Performance* [synthetic
  dataset]. Kaggle. https://www.kaggle.com/datasets/aamir28/student-ai-usage-and-academic-performance-2026
  (CC BY-NC-SA 4.0).
