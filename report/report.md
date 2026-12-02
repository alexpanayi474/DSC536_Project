---
title: "AI-Powered Bayesian Inference: LLM priors for skin lesion diagnosis and for students' academic outcomes"
subtitle: "DSC536 project report, based on O'Hagan & Ročková (2025), arXiv:2502.19231"
author: "Thanasis Kalos, Maria Michailidou, Alexandros Panayi, Stefano Sambo"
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
>   Pulse). The regression part reports the model with all predictors (Model 2 in
>   `regression/regression_ai_prior.R`); the one-predictor model is mentioned in one sentence.
> * **Numbers and figures** come from `classification/results/` and `regression/output_final/`.
>   Figure paths are relative to this file.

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
  adjusted for the student's background and study habits, when only 100 or 300 students are
  labelled, and what happens when the LLM's belief about this effect is wrong.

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
* **Regression.** The LLM gives a probability $p_{jk}$ for each of $K$ value ranges, or bins (10
  bins of width 10 for the critical-thinking score, 8 bins of width 0.5 for CGPA), and the outcome is
  uniform inside a bin. $F_{AI}$ therefore puts mass $p_{jk}/N$ on each pair (student $j$, bin $k$),
  exactly as (2.7), except that the outcome of the pair is a value inside bin $k$ rather than a class.
  The bins play the role of the classes.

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
* **Regression.** The same weights as (2.9), with one AI row for each pair (student $j$, bin $k$)
  and parameter $\alpha p_{jk}/N$, and in every draw the outcome of each AI row is drawn uniformly
  inside its bin. This is the paper's Algorithm 1 with all $NK$ (student, bin) pairs instead of a
  sample of $m$ imaginary records (paper, Sec. 4.1: the larger $m$, the better).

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
the regression, also draw the value of each AI row inside its bin), then compute (2.10). The draws
$\theta^{(1)}, \dots, \theta^{(B)}$ are independent samples from the posterior of $\theta$: there is no
Markov chain, no burn-in and no convergence check, and the $B$ fits can run in parallel. From them we
get credible intervals for any coefficient and, in the classification, posterior predictive class
probabilities for a new patient (paper, eq. 5.1),
$$\hat\pi_k(x) = \frac{1}{B} \sum_{t=1}^{B} \pi_k(x; \theta^{(t)}), \qquad \hat y(x) = \arg\max_k \hat\pi_k(x). \tag{2.11}$$

## 2.7 What $\alpha$ does

The paper's Theorem 1 shows that, with $\alpha = \gamma n$ and $n$ large, the posterior of $\theta$ is
approximately normal and centred at the minimiser of
$\frac{1}{n}\sum_i \ell(\theta; Y_i, X_i) + \gamma \int \ell(\theta; y, x)\, dF_{AI}(y, x)$. The
posterior is therefore a compromise between the real-data fit and the fit on the AI data. **If the AI
is biased, the posterior is biased by an amount that grows with $\alpha$**: the method does not remove
the AI's bias, it controls how much of it we accept in exchange for lower variance. This is why
$\alpha$ is tuned, and why we report results over a grid of $\alpha$ (paper, Sec. 4.1).

For least squares this compromise has a simple form. If the real and the AI records have the same
distribution of features, the centre is approximately a weighted average of the coefficient in the
real data, $\theta_0$, and the coefficient implied by the AI's predictions, $\theta_{AI}$,
$$\theta_\gamma \approx \frac{n\,\theta_0 + \alpha\,\theta_{AI}}{n + \alpha}, \qquad
\text{bias} \approx \frac{\alpha}{n + \alpha}\,(\theta_{AI} - \theta_0) \tag{2.12}$$
(our derivation from Theorem 1). The AI helps when $\theta_{AI}$ is close to $\theta_0$ and hurts
when it is not, and $\alpha$ only sets how much of the difference we take.

**Choosing $\alpha$ from the labelled data: calibration** (paper, Sec. 4.1.1, after Syring and Martin).
A 90% interval should contain the true value 90% of the time. The truth is unknown, so we resample the
labelled records with replacement, treat the estimate from the original labelled data as the truth of
this bootstrap world, and check for each $\alpha$ how often the 90% interval covers it. The chosen
$\alpha$ is the largest one whose estimated coverage is at least 90%: the most weight the AI can get
while the intervals stay honest. We use it in the regression (Section 5).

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

![**Figure 1.** Test macro F1 against $\alpha$, mean over 10 splits, for the AI prior with the full LLM
probabilities (blue) and with the most likely class only (orange, Section 4.5); the horizontal lines
are $\alpha = 0$ and the references of Table 1.](../classification/results/posterior_bootstrap/fig_macro_f1.png){width=95%}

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
replaced by a one-hot vector on the most likely class, with the same splits, grid, $B$ and seeds,
so the two versions are compared split by split (both are run by `04_posterior_bootstrap.R`).

**Table 3.** Full probabilities against the most likely class, mean over 10 splits. "Splits better"
counts the splits where the full probabilities win.

| $\alpha$ | Macro F1, probabilities | Macro F1, most likely class | Splits better (F1) | Log loss, probabilities | Log loss, most likely class | Splits better (log loss) |
|:---|---:|---:|---:|---:|---:|---:|
| 10 | 0.377 | 0.389 | 4 of 10 | 1.351 | 1.632 | 10 of 10 |
| 100 | 0.409 | 0.403 | 6 of 10 | 1.166 | 1.650 | 10 of 10 |
| 178 | 0.418 | 0.396 | 7 of 10 | 1.177 | 1.760 | 10 of 10 |
| 562 | 0.411 | 0.387 | 8 of 10 | 1.264 | 2.193 | 10 of 10 |
| 1000 | 0.395 | 0.384 | 8 of 10 | 1.315 | 2.523 | 10 of 10 |

![**Figure 2.** Test log loss (log scale) against $\alpha$, mean over 10 splits, for the full LLM
probabilities (blue) and the most likely class only (orange); the horizontal lines are $\alpha = 0$
and the references of Table 1.](../classification/results/posterior_bootstrap/fig_log_loss.png){width=95%}

Both versions help (Figure 1). In macro F1 the full probabilities are slightly better for large $\alpha$ (best
0.418 against 0.403), a tendency rather than a clear result (paired p values between 0.05 and 0.25).
In log loss (Figure 2) they are better in all 10 splits at every $\alpha$ from about 2 on. A hard label treats an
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

## 5.1 Data and question

*Campus AI Pulse 2026* (Aamir, 2026) is a **synthetic** dataset of 1200 students. We use it to study
how the method behaves, not to draw conclusions about real students. Every student has two outcomes,
a critical-thinking score (0 to 100) and a CGPA (0 to 4), and we analyse each outcome separately with
the same predictors. The data are clean: no missing values, duplicates or impossible values.

**The question.** How much does the outcome change with one more hour of AI use per week, for
students with the same background and study habits? The parameter is the coefficient $\beta$ of AI
hours in the linear regression (2.3) with AI hours, age, gender, country, university type, programme,
year of study, the university's AI policy and weekly study hours (28 coefficients after coding the
categorical variables as indicators). Three other variables describe AI use itself and are left out of
the regression, although the LLM sees them: the main AI tool ("No AI tool" is exactly the 148
students with zero AI hours), the main use case (the same 148 students) and the share of assignments
done with AI ($r = 0.87$ with AI hours). Variables that describe consequences of AI use, measured at
the same time as the outcomes, are not used at all.

**The truth.** On all 1200 students the least-squares coefficient is $-0.32$ for critical thinking
(95% CI $-0.47$ to $-0.17$) and $+0.0076$ for CGPA (0.0028 to 0.0123). The signal is weak: the
model explains 5% of the variance of critical thinking and 8% of CGPA. With only one predictor (AI
hours alone) the coefficients are almost the same, $-0.30$ and $+0.0079$, so the background
variables do not explain the association.

## 5.2 The LLM prior

We used `gpt-oss-120b` (an open-weight model by OpenAI, through the Groq API), one student per
call, with a prompt in the style of the paper's Appendix A.1 and temperature 0.7. The LLM sees the
12 characteristics of a student and returns a probability for each bin of each outcome (Section 2.4).
Unlike in the classification, the prompt gives no guidance on how the features affect the outcomes,
because here that would write our own answer into the prior. Table 5 compares the LLM with the hidden
true outcomes of the 900 students for which it was asked.

**Table 5.** LLM predictions (mean of the LLM's distribution for each student) against the true
outcomes, 900 students. The last column is the coefficient of AI hours in our regression, fitted once
to the LLM predictions and once to the true outcomes of the same students.

| Outcome | | Mean | Correlation with truth | MSE | Coefficient of AI hours |
|:---|:---|---:|---:|---:|---:|
| Critical thinking | LLM | 62.4 | 0.09 | 158 | $-0.49$ |
| | truth | 61.8 | | 138 (variance) | $-0.34$ |
| CGPA | LLM | 2.88 | 0.05 | 0.21 | $-0.0088$ |
| | truth | 3.05 | | 0.15 (variance) | $+0.0075$ |

The LLM **cannot predict individual students**: the correlations are close to zero and its MSE is
larger than the variance, so it does worse than always predicting the average. But it holds a
**belief about the population**. For critical thinking it says that more AI use goes with a lower
score, which is right, about 1.4 times too strongly. For CGPA it says that more AI use goes with
lower grades, which is the **opposite** of the data. As the results show, this belief, and not the
accuracy for individual students, decides whether the AI prior helps.

## 5.3 Experimental design

We estimate $\beta$ with $n = 100$ and $n = 300$ labelled students, over the grid
$\alpha \in \{0, 1, 3, 10, 30, 100, 300, 600, 1000\}$, with $B = 200$ draws of the posterior
bootstrap and 90% credible intervals (5% and 95% quantiles), as in the paper. To evaluate, we repeat
the analysis on **100 random splits**. In each split 600 of the 900 students with LLM answers form
$F_{AI}$ ($N = 600$, so the AI part also changes between splits), the labelled students are drawn
from the remaining 600, and the truth of the split is the least-squares coefficient on all students
that are not labelled. Taking instead all 1200 students as the truth, as the paper does, changes
none of the conclusions below.

We compare three settings, as in the paper (Sec. 5.2 and 5.3):

* **real data only**, $\alpha = 0$ (the Bayesian bootstrap of the labelled students);
* **1:1 pooling**, $\alpha = N = 600$: every AI student counts as much as a real one, which is what
  one gets by treating the LLM's predictions as real data;
* **$\alpha$ by calibration** (Section 2.7), chosen in every split from the labelled students only.
  For speed, the intervals inside the calibration use the normal approximation of Theorem 1.

We report the bias, the root mean squared error (RMSE), the coverage of the 90% interval (it should
be about 0.90), its width, and how often the sign of the estimate is correct.

## 5.4 Results

**Table 6.** Coefficient of AI hours, 100 random splits (for calibration, the mean chosen $\alpha$;
sign: share of splits with the correct sign).

| Outcome | $n$ | Setting | $\alpha$ | Bias | RMSE | Coverage | Width | Sign |
|:------------|----:|:------------------|-----:|---------:|---------:|---------:|--------:|-----:|
| Critical thinking | 100 | real data only | 0 | 0.040 | 0.337 | 0.76 | 0.79 | 0.80 |
| | | 1:1 pooling | 600 | $-0.146$ | 0.161 | 0.90 | 0.46 | 1.00 |
| | | calibration | 489 | $-0.055$ | 0.240 | 0.80 | 0.60 | 0.93 |
| | 300 | real data only | 0 | 0.039 | 0.165 | 0.88 | 0.45 | 0.99 |
| | | 1:1 pooling | 600 | $-0.100$ | 0.129 | 0.85 | 0.38 | 1.00 |
| | | calibration | 558 | $-0.049$ | 0.155 | 0.68 | 0.40 | 1.00 |
| CGPA | 100 | real data only | 0 | 0.0006 | 0.0102 | 0.80 | 0.026 | 0.82 |
| | | 1:1 pooling | 600 | $-0.0139$ | 0.0141 | 0.02 | 0.019 | 0.00 |
| | | calibration | 279 | $-0.0066$ | 0.0110 | 0.71 | 0.028 | 0.42 |
| | 300 | real data only | 0 | 0.0001 | 0.0054 | 0.85 | 0.016 | 0.97 |
| | | 1:1 pooling | 600 | $-0.0107$ | 0.0111 | 0.15 | 0.016 | 0.00 |
| | | calibration | 147 | $-0.0037$ | 0.0072 | 0.76 | 0.018 | 0.79 |

![**Figure 4.** RMSE (top), coverage of the 90% interval (middle) and width (bottom) against
$\alpha$, 100 random splits, with 100 (solid) and 300 (dashed) labelled students. Orange: the bootstrap
estimate of coverage that the calibration uses; dotted line: 90%.](../regression/output_final/alpha_grid_multivariable.png){width=100%}

![**Figure 5.** The three settings on one example split: posterior mean and 90% interval of the
coefficient of AI hours. Dashed line: truth; grey line: zero. On the right of each panel: coverage and
RMSE over the 100 random splits (Table 6).](../regression/output_final/method_comparison_multivariable.png){width=100%}

1. **When the LLM's belief points the right way, the AI prior helps, most of all with few labels.**
   For critical thinking with 100 labelled students the RMSE falls from 0.337 with the real data only
   to 0.151 at $\alpha = 300$ and 0.161 with 1:1 pooling (52% lower), the sign is correct in every
   split instead of 80%, and the intervals become narrower (0.79 to 0.46) while their coverage rises
   from 0.76 to 0.90. With 300 labelled students the gain is smaller (0.165 to 0.129), as expected
   when the real data are already informative.
2. **When the LLM's belief points the wrong way, a large $\alpha$ fails.** For CGPA, 1:1 pooling
   gives the wrong sign in every split, with 100 and with 300 labelled students, and the intervals
   almost never contain the truth (coverage 0.02 and 0.15): the posterior is confident and wrong.
3. **The bias is the one predicted by Theorem 1.** By (2.12), with $n = 100$ and $\alpha = 600$ the
   LLM's coefficient gets weight $600/700 = 0.86$. The LLM's error on the AI students is $-0.153$ for
   critical thinking and $-0.0163$ for CGPA, which predicts a bias of $-0.131$ and $-0.0139$; we
   observe $-0.146$ and $-0.0139$. With $n = 300$ the weight is $0.67$, and the predicted and
   observed biases are $-0.102$ against $-0.100$ and $-0.0108$ against $-0.0107$.
4. **A small $\alpha$ helps in both cases.** At $\alpha = 30$ the RMSE with 100 labelled students
   falls from 0.337 to 0.234 for critical thinking and from 0.0102 to 0.0079 for CGPA, and the
   coverage rises to 0.94 for both. The price for CGPA is that the sign is correct in 73% of the
   splits instead of 82%. Above $\alpha \approx 100$ the CGPA estimate deteriorates quickly (Figure 4).
5. **Calibration captures part of the gain but cannot see the LLM's error.** For critical thinking
   with 100 labelled students it chooses $\alpha \approx 490$ on average and lowers the RMSE from
   0.337 to 0.240. For CGPA it chooses $\alpha \approx 280$ and lets the bias through: the sign is
   correct in only 42% of the splits. With 100 labelled students the LLM's bias (about 0.014) is as
   large as the uncertainty of the labelled data (RMSE 0.010), so the bootstrap check cannot detect
   it. The bootstrap estimate of coverage is also too optimistic at large $\alpha$ (Figure 4, orange
   against black), so the calibrated intervals cover less than 90%.
6. **The real-data intervals are too narrow with few labels.** With 28 coefficients and 100
   students, the Bayesian bootstrap at $\alpha = 0$ covers the truth in only 76% (critical thinking)
   and 80% (CGPA) of the splits. A moderate $\alpha$ corrects this, because the AI rows stabilise the
   fit.
7. **One predictor gives the same picture.** With AI hours as the only predictor the conclusions are
   unchanged: 1:1 pooling lowers the critical-thinking RMSE with 100 labelled students from 0.293 to
   0.118 and gives the wrong CGPA sign in every split.

# 6. Discussion: the two applications side by side

**One method, two losses.** In both parts the prior and the computation are the same: a Dirichlet
process centred on the LLM's view of the population, sampled by random Dirichlet weights on the real
records and on the AI records, one for each pair (case, class) or (case, bin) with parameter
$\alpha p_{jk}/N$. Only the loss changes, cross entropy for the diagnosis and squared error for the
scores, and with it the fit inside the loop: weighted multinomial logistic regression or weighted
least squares. Any model that is fitted by minimising a loss can receive an AI prior in the same way.

**What the AI knew.** In the classification the LLM had real knowledge about each patient: the
average probability it gave to the true class was 0.29, against 0.167 for a uniform guess, and a
large weight ($\alpha \approx 100$ to 300, more than the 120 labelled patients) improved the
predictions, most of all for the rare classes. In the regression the LLM knew almost nothing about
individual students (correlation below 0.1 with the truth), and what mattered was only its belief
about the relationship between AI use and the outcome. This belief was right for critical thinking,
where the prior cut the error by half with 100 labelled students, and wrong for CGPA, where a large
$\alpha$ reversed the sign of the effect in every split.

**What $\alpha$ does.** Both parts show the pattern of Theorem 1: a small $\alpha$ changes little, a
moderate $\alpha$ helps, and a large $\alpha$ moves the posterior towards the AI's beliefs and their
biases (the drop of accuracy to 0.49 in the classification, the wrong CGPA sign in the regression).
In the regression the bias follows the simple formula (2.12) closely. The gain was larger with fewer
labelled cases. Choosing $\alpha$ from the labelled data by calibration kept part of the gain when
the AI was right, but with 100 labelled students it could not tell a right belief from a wrong one.

**Keeping the AI's uncertainty.** In the classification, keeping the full probability vector instead
of the most likely class gave a slightly better macro F1 and a clearly better log loss. In the
regression the prior is likewise built from the LLM's distribution over bins rather than a single
predicted value. In both cases uncertain AI answers count less than confident ones.

**The AI prior as a regulariser.** With many coefficients and few labelled cases (50 features and 120
patients; 28 coefficients and 100 students) the labelled-only posterior was unstable: extreme
probabilities and coefficients in the classification, noisy estimates and too narrow intervals in the
regression. In both, a moderate AI weight stabilised the fit.

# 7. Limitations

* **The AI's bias is weighted, not corrected.** A large $\alpha$ pulls the posterior towards the
  LLM's beliefs whether they are right or wrong, and with few labelled cases the data cannot always
  tell which.
* **Small data and few splits.** 10 splits in the classification with 3 to 7 labelled patients in the
  three smallest classes; one split for the coefficient inference.
* **Data choices.** In the classification, complete cases and one random lesion per patient; four
  lesions recorded with a diameter of 0 mm were kept (their photographs show a lesion, so the value
  is missing rather than zero); and the many "unknown" answers for growth and change, almost absent
  for ACK, may carry information about the class. The regression data are synthetic, so its results
  describe the method, not real students.
* **One LLM and one prompt per part.** Results depend on the elicitation, and a different model or
  prompt could give a different prior. PAD-UFES-20 is public, so the LLM may have seen it. In the
  regression the LLM's distribution is approximated by probabilities over bins.

# 8. Conclusion

We applied the AI-powered Bayesian inference framework of O'Hagan & Ročková to a six-class diagnosis
problem and to a linear regression, using an LLM to build a Dirichlet-process prior on the population.
The same posterior bootstrap was used in both, with the cross entropy and the squared error as losses.
In the classification, an informative but biased LLM raised the test macro F1 from 0.34 to 0.42 with
15% labelled patients, better than either the labelled data or the LLM alone, and keeping the LLM's
full probabilities gave better calibrated predictions than its most likely class. In the regression,
the LLM could not predict individual students, but its belief about the effect of AI use decided the
result: with 100 labelled students it halved the error of the effect on critical thinking, where the
belief was right, and reversed the sign of the effect on CGPA, where it was wrong. The method offers a
simple and explicit way to borrow from an AI, with one interpretable tuning parameter, but how much to
borrow depends on what the AI actually knows.

# 9. Reproducibility

Open `DSC536_Project.Rproj` (renv active) and run from the project root, in this order.

* **Classification**, folder `classification/`: `01_clean.R` (cleaned data), `02_eda.Rmd` (knit),
  `03_llm_prior.R` (Anthropic API, answers stored in `data/llm_classification/`),
  `04_posterior_bootstrap.R` (both versions of the prior, Sections 4.4 and 4.5) and `05_inference.R`.
  Results are written to `classification/results/`.
* **Regression**, folder `regression/`: `regression_ai_prior.R` (uses the stored LLM answers in
  `data/llm/`; the API part is switched off). Results are written to `regression/output_final/`.
* **Report**, folder `report/`: `build_pdf.R`.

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
* Syring, N. and Martin, R. (2019). Calibrating general posterior credible regions. *Biometrika*
  106(2), 479–486.
* Pacheco, A. G. C. et al. (2020). PAD-UFES-20: a skin lesion dataset composed of patient data and
  clinical images collected from smartphones. *Data in Brief* 32, 106221.
* Aamir, M. (2026). *Campus AI Pulse 2026: Student AI Usage & Academic Performance* [synthetic
  dataset]. Kaggle. https://www.kaggle.com/datasets/aamir28/student-ai-usage-and-academic-performance-2026
  (CC BY-NC-SA 4.0).
