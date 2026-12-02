---
title: "AI-Powered Bayesian Inference: LLM priors for skin-lesion diagnosis and for students' academic outcomes"
subtitle: "DSC536 project report, based on O'Hagan & Ročková (2025), arXiv:2502.19231"
author: "Thanasis Kalos, Maria Michailidou, Alexandros Panayi, Stefano Sambo"
geometry: margin=2.3cm
fontsize: 11pt
mainfont: Cambria
colorlinks: true
header-includes:
  - \usepackage{caption}
  - \captionsetup[figure]{labelformat=empty}
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

# 1. Goal

We have a clinical dataset of skin lesions with six possible diagnoses, but we pretend that only a small part of the patients has a known diagnosis. For the other patients we have the features (age, body region, symptoms, and so on) and nothing else. A large language model (LLM) can read the features of a patient and give a probability for each diagnosis at almost no cost. These probabilities are informative but they are not data, and they can be biased.

The question of this project is the same as in the paper: how can we use the LLM coherently inside a Bayesian analysis, so that it helps when it is right and does not do much harm when it is wrong? We answer it first for a multiclass outcome, following the skin disease example of the paper (Sec. 5.1), and we ask two things.

-   **Prediction.** Does a classifier built with the AI prior predict diagnoses of new patients better than one built from the labelled patients alone, and how much weight should the AI get?
-   **Inference.** Which features are associated with which diagnosis, and how does the AI prior change what we conclude about the coefficients?

**A second application.** Sections 10 to 14 apply the same framework to a continuous outcome, on synthetic data about 1200 university students. We ask how weekly use of AI tools is related to the critical-thinking score (0 to 100) and the CGPA (0 to 4), alone and adjusted for the student's background, whether LLM predictions for students with hidden outcomes improve the inference on this effect when only 100 or 300 students have known outcomes, how the weight of the LLM should be chosen, and what happens when the LLM is wrong. Section 2 gives the theory, Sections 3 to 9 the classification and Section 15 compares the two applications. The appendix contains additional tables and figures.

# 2. Theory

## 2.1 The data and the unknown distribution

Let $Y$ be the outcome and $X$ the vector of features of a case, and write $Z = (Y, X)$ for one complete record. In the classification $Y \in \{1, \dots, K\}$ is the diagnosis, with $K = 6$. We observe $n$ labelled records $D_n = \{(Y_i, X_i)\}_{i=1}^n$ and $N$ unlabelled ones, for which we only see $X^*_1, \dots, X^*_N$.

> **(A1)** The labelled records $Z_1, \dots, Z_n$ are independent and identically distributed draws from an unknown distribution $F_0$ of $(Y, X)$. The unlabelled records come from the same population.

We do **not** assume a likelihood model: $F_0$ has no assumed form, and no parameter is attached to it in advance. Independence is a real requirement, and it is the reason why we keep one lesion per patient in Section 3.

## 2.2 The parameter of interest as a functional of F

If there is no model, the parameter is a **property of the population**, a function of the distribution $F$ (paper, Sec. 3, eq. 3.1). We choose a loss function $\ell(\theta; z)$ that says how badly the value $\theta$ describes a record $z$, and define $$\theta(F) = \arg\min_{\theta} \int \ell(\theta; z)\, dF(z), \qquad \theta_0 = \theta(F_0). \tag{2.1}$$ The loss defines which property we ask about: the squared error gives the mean of the population and the absolute error its median (standard results). Our uncertainty about $\theta_0$ is therefore uncertainty about $F_0$. Replacing $F$ by the empirical distribution of the data gives the classical estimate; the Bayesian version puts a prior on $F$ and looks at the induced distribution of $\theta(F)$.

**The classification parameter.** We take the multinomial logistic model for the class probabilities, $$\pi_k(x; \theta) = \frac{\exp(x^\top \theta_k)}{\sum_{l=1}^K \exp(x^\top \theta_l)}, \qquad k = 1, \dots, K,$$ and the cross entropy loss $\ell(\theta; y, x) = -\log \pi_y(x; \theta)$. If the logistic model is correct, $\theta_0$ is its usual parameter. If it is not, $\theta_0$ is still well defined: it is the logistic classifier that fits the population best in the sense of this loss, and we do not have to defend the model. The coefficients are identified only up to a common shift, so we interpret contrasts against one class, $\beta_k = \theta_k - \theta_{\mathrm{BCC}}$.

## 2.3 The Dirichlet distribution

A Dirichlet distribution $\mathrm{Dir}(a)$ is a distribution over $J$ positive weights that add up to one, like the pieces of a stick broken at random. With $a_0 = \sum_j a_j$ and $w \sim \mathrm{Dir}(a)$ (standard results), $$\mathbb{E}[w_j] = \frac{a_j}{a_0}, \qquad \mathrm{Var}[w_j] = \frac{a_j (a_0 - a_j)}{a_0^2 (a_0 + 1)}. \tag{2.2}$$ Sums of some of the weights are again Dirichlet (a single sum is Beta), the Dirichlet is conjugate to multinomial counts $c$ ($\mathrm{Dir}(a)$ becomes $\mathrm{Dir}(a + c)$), and reweighting $n$ observations with $\mathrm{Dir}(1, \dots, 1)$ weights is the Bayesian bootstrap of Rubin.

## 2.4 The Dirichlet process prior on the distribution

We need a prior on $F$, a whole distribution on the space of $(y, x)$. The Dirichlet process (Ferguson 1973; paper, Sec. 3.2) extends the Dirichlet distribution to such spaces. We write $$F \sim \mathrm{DP}(\alpha, F_{AI}) \tag{2.3}$$ where $F_{AI}$ is the **base measure**, our guess of what $F$ looks like, and $\alpha > 0$ is the **concentration parameter**. For every partition $A_1, \dots, A_r$ of the space, $$\big(F(A_1), \dots, F(A_r)\big) \sim \mathrm{Dir}\big(\alpha F_{AI}(A_1), \dots, \alpha F_{AI}(A_r)\big). \tag{2.4}$$ From (2.2), $\mathbb{E}[F(A)] = F_{AI}(A)$ and $\mathrm{Var}[F(A)] = F_{AI}(A)(1 - F_{AI}(A)) / (\alpha + 1)$. So $F_{AI}$ is the prior mean of $F$, and $\alpha$ acts as a **prior sample size**: the prior is worth about $\alpha$ observations (paper, Sec. 3.2.2). As $\alpha \to 0$ the AI is ignored, and as $\alpha \to \infty$ we get $F = F_{AI}$. The Dirichlet process needs no parametric model, it is conjugate to iid data, and its prior mean can be built from AI output.

## 2.5 The AI base measure

The AI plays the role of the expert who tells us what the data look like before we see the labels. The base measure is a distribution of the features times a distribution of the label given the features (paper, Sec. 3.2.1): $$f_{AI}(y^*, x^*) = f_{AI}^X(x^*)\; f_{AI}^Y(y^* \mid x^*).$$ The feature part $f_{AI}^X$ is uniform over the $N$ unlabelled cases, and only their features are used. For the classification, $f_{AI}^Y(\cdot \mid x_j^*)$ is the probability vector $p_j = (p_{j1}, \dots, p_{jK})$ that the LLM gives for patient $j$.

The paper uses the AI in two ways in its examples: it samples one imaginary label $Y^*$ from the AI (galaxy example), or it keeps only the most likely class (skin disease example). **Our classification keeps the whole probability vector** (our extension). Every unlabelled patient appears $K$ times, once for each class, and the pair (patient $j$, class $k$) gets mass $m_{jk}$: $$F_{AI} = \sum_{j=1}^{N} \sum_{k=1}^{K} m_{jk}\, \delta_{(x_j^*, k)}, \qquad m_{jk} = \frac{p_{jk}}{N}, \tag{2.5}$$ where $\delta_z$ is a point mass at $z$. This is the exact discrete form of the paper's construction: sampling many imaginary labels from $p_j$ and averaging gives (2.5) in the limit. Replacing $p_j$ by a one hot vector on its most likely class gives the paper's skin disease version, which Section 7 compares with ours. One condition is essential: the LLM must not use the labelled data, otherwise the data would be used twice, once in the prior and once in the likelihood.

## 2.6 The posterior of F

After observing $D_n$, the posterior is again a Dirichlet process (Ferguson 1973; paper, Sec. 3.2.2): $$F \mid D_n \sim \mathrm{DP}(\alpha + n, G_n), \qquad G_n = \frac{\alpha}{\alpha + n} F_{AI} + \frac{1}{\alpha + n} \sum_{i=1}^{n} \delta_{(Y_i, X_i)}. \tag{2.6}$$ The posterior is a mixture of what the AI believes, with weight $\alpha$, and the real cases, each with weight one. Because $F_{AI}$ in (2.5) is discrete, a posterior draw of $F$ is a set of weights on the $n$ labelled points and the $NK$ AI points: $$F = \sum_{i=1}^{n} w_i\, \delta_{(Y_i, X_i)} + \sum_{j=1}^{N}\sum_{k=1}^{K} w^*_{jk}\, \delta_{(x^*_j, k)}, \qquad
(w, w^*) \sim \mathrm{Dir}\big(\underbrace{1, \dots, 1}_{n},\ \alpha m_{11}, \dots, \alpha m_{NK}\big). \tag{2.7}$$ Together the AI rows carry parameter $\alpha$ whatever $N$ is, so by aggregation their total weight is $\mathrm{Beta}(\alpha, n)$, with mean $\alpha / (\alpha + n)$. For the labelled sets of the classification ($n = 120$), $\alpha = 178$ puts on average about 60% of the weight on the AI rows, and $\alpha = 1000$ about 89%. The prior is the same formula without the labelled part.

## 2.7 From F to θ: a weighted regression

A draw $F^{(t)}$ of the form (2.7) is discrete, so the integral in (2.1) is a sum, and a posterior draw of the parameter is its minimiser (paper, eq. 3.8): $$\theta^{(t)} = \arg\min_{\theta}\ \Big\{ -\sum_{i=1}^{n} w_i^{(t)} \log \pi_{Y_i}(X_i; \theta) - \sum_{j,k} w_{jk}^{*(t)} \log \pi_k(x^*_j; \theta) \Big\}. \tag{2.8}$$ This is a **weighted multinomial logistic regression**. The labelled patients enter with their true class and weight $w_i$; each unlabelled patient enters $K$ times, once with each class, with weight $w^*_{jk}$, which is larger when the LLM thinks class $k$ is likely. A **prior draw** is the same fit without the labelled rows: the prior of $\theta$ implied by the AI is never written in closed form, it is simulated. Since $\mathbb{E}[w^*_{jk}] = m_{jk}$, the prior is centred on the AI's beliefs for every $\alpha$, and by (2.2) its draws become less erratic as $\alpha$ grows.

## 2.8 The posterior bootstrap

We cannot write the posterior of $\theta$ in closed form, but we can sample from it. For $t = 1, \dots, B$: draw weights as in (2.7), then fit the weighted regression (2.8). The $B$ fits are independent draws from the posterior of $\theta$ (paper, Algorithm 1), so there is no Markov chain and no convergence problem. Our base measure has only $NK$ points, so the simulation is exact. The draws give credible intervals for any function of the coefficients and, for a new patient with features $x$, the posterior predictive probabilities (paper, eq. 5.1) $$\hat\pi_k(x) = \frac{1}{B}\sum_{t=1}^{B} \pi_k(x; \theta^{(t)}), \qquad \hat y(x) = \arg\max_k \hat\pi_k(x). \tag{2.9}$$ Setting $\alpha = 0$ removes the AI rows and gives the Bayesian bootstrap of the labelled data, which is our baseline.

## 2.9 What changes for the regression application

The regression part (Sections 10 to 14) uses the same method with a different loss and a different form of the AI base measure, sampled with the paper's Algorithm 1. As in the paper's additional experiments (Sec. 5.4, Figure 4), we report the results over a grid of $\alpha$, and we choose $\alpha$ by coverage calibration.

**Outcome and loss.** The outcome $Y$ is continuous: a critical-thinking score from 0 to 100, or a CGPA from 0 to 4. With the squared error loss in (2.1), $$\ell(\theta; y, x) = (y - x^\top\theta)^2, \qquad \theta(F) = \arg\min_{\theta} \int (y - x^\top\theta)^2\, dF(y, x), \tag{2.10}$$ $\theta(F)$ is the population least-squares coefficient vector, the best linear approximation of $Y$ given $X$, so the linear model does not need to be true. We report the slope of weekly AI hours in two models: AI hours alone (Model 1), and AI hours together with the student's background and study habits (Model 2, Section 12). The fit (2.8) becomes a weighted least-squares fit, which has a closed form.

**The AI base measure.** The feature part is as in Section 2.5: uniform over the $N$ unlabelled ("AI") students. For the label part, the LLM gives a probability for each of a set of value ranges (bins): 10 bins of width 10 for the score and 8 bins of width 0.5 for CGPA. Then $f_{AI}^Y(\cdot \mid x_j^*)$ draws a bin with these probabilities and a value uniformly inside it. A histogram keeps the AI's predictive distribution rather than a best guess (paper, Sec. 3.2.1 and 5.2), respects the bounds of both outcomes and allows any shape, unlike a mean and a standard deviation.

**Computation.** $F_{AI}$ puts mass $p_{jk}/N$ on each pair (features of AI student $j$, bin $k$), so, as in the classification (2.5), it has $N \times K$ atoms; only the outcome inside a bin is not a single value. We use the paper's Algorithm 1 on these atoms. For each of $B = 200$ draws, every atom gets a value drawn uniformly inside its bin, we draw $$(w, w^*) \sim \mathrm{Dir}\big(\underbrace{1, \dots, 1}_{n},\ \alpha p_{11}/N, \dots, \alpha p_{NK}/N\big), \tag{2.11}$$ and we fit weighted least squares on the $n$ real students and the $N \times K$ atoms. This is Algorithm 1 with the truncation $m$ taken to infinity at the level of the bins, as the paper recommends ("the larger $m$ is, the better", Sec. 4.1). A first version resampled only $m = N$ AI students in every draw. That counts the noise of the AI rows twice: the AI part of the variance grows by a factor of about $1 + \alpha/m$, which doubles it at $\alpha = N$, so the intervals at $\alpha = N$ were about 40% too wide (and about 60% at $\alpha = 1000$). The atoms carry total parameter $\alpha$, so their share of the weight is again $\mathrm{Beta}(\alpha, n)$ (Section 2.6). Each AI student's total weight has parameter $\alpha/N$, so at $\alpha = N$ every AI student counts like a real one ("1:1 pooling"). Drawing values inside the bins adds a little noise, but because least squares is linear in the outcome it does not shift the slope (our reasoning). We report the posterior mean and the 90% credible interval (5% and 95% quantiles), as in the paper.

**What Theorem 1 implies.** With $\alpha = \gamma n$, the posterior is approximately normal, centred at the minimiser of $\frac{1}{n}\sum_i \ell(\theta; Y_i, X_i) + \frac{\gamma}{N}\sum_j \ell(\theta; Y^*_j, X^*_j)$, with a sandwich covariance (paper, Theorem 1). For least squares, when the real and AI students come from the same population, this centre is approximately the weighted average $$\theta_\gamma \approx \frac{n\,\theta_0 + \alpha\,\theta_{AI}}{n + \alpha}, \tag{2.12}$$ where $\theta_{AI}$ is the slope implied by the LLM's predictions (our reasoning). The bias is therefore about $\frac{\alpha}{n + \alpha}(\theta_{AI} - \theta_0)$: it grows with $\alpha$, and the method controls the weight of the bias but does not remove it.

**Choosing alpha by coverage calibration** (paper, Sec. 4.1.1 and 5.3, after Syring & Martin). A 90% interval should contain the true value 90% of the time. The truth is unknown, so we bootstrap the labelled students, treat the estimate from the original labelled data as the truth of this bootstrap world, and check for each $\alpha$ how often the 90% interval covers it. We choose the largest $\alpha$ whose estimated coverage is at least 90%: the most weight the AI can get while the intervals stay honest. For speed, the interval inside this loop is the normal approximation of Theorem 1.

**Further assumptions.** The LLM sees only the features of a student, never an outcome, and, unlike the paper's disease profiles, our prompt gives no guidance on how the features affect the outcomes, because that would write our own answer into the prior. The LLM's stated probabilities should reflect real knowledge and uncertainty, since the prior uses its whole distribution. Choosing $\alpha$ by calibration assumes that the labelled data are enough to tell whether the AI agrees with them.

# 3. Data

**PAD-UFES-20** (Pacheco et al., 2020) is a set of skin lesions from a free dermatology programme in Brazil, with clinical information collected at the visit and one row per image (2298 rows, 26 columns). The outcome has six nominal classes. **BCC** (basal cell carcinoma), **SCC** (squamous cell carcinoma) and **MEL** (melanoma) are cancers, all proven by biopsy. **ACK** (actinic keratosis), **SEK** (seborrheic keratosis) and **NEV** (nevus) are benign or precancerous, and part of them were diagnosed by a dermatologist without a biopsy. The features are age, sex, Fitzpatrick skin type, body region, the two diameters of the lesion, lifestyle and background variables (smoking, drinking, pesticide exposure, family origin, cancer history, water and sewage at home), and symptoms reported by the patient (itch, bleeding, pain, and whether the lesion grew, changed or is raised).

**Cleaning.** We drop the biopsy indicator, because every cancer was biopsied, so it gives away the class. Images of the same lesion share all metadata, so we keep one row per lesion: 1891 lesions from 1373 patients. The patient level variables are missing together for 728 lesions, only for ACK, NEV and SEK lesions that were not biopsied, so missingness depends on the class. Imputing would let a model recognise imputed rows as benign, which is leakage, so we keep the 1163 lesions (794 patients) with all variables present. Origin levels with fewer than 10 patients are merged, categorical variables are one hot encoded, and the answer "not known" in the symptom variables is kept as its own level.

**One lesion per patient.** Several lesions of the same patient share the patient level variables and plausibly sun exposure, skin type and genetic background, so they cannot be treated as independent. Keeping them all would break (A1) and make the credible intervals too narrow, and a split at lesion level could put one lesion of a patient in the training data and another in the test data. We therefore keep one lesion per patient, chosen at random (seed 536), and split at patient level. The final data have **794 patients and 50 features** (Table 1). The results apply to patients with complete records, in which the benign classes are under represented.

**Table 1. Patients per class after cleaning.**

| Class | Patients | Share (%) |
|:------|---------:|----------:|
| BCC   |      449 |      56.5 |
| ACK   |      137 |      17.3 |
| SCC   |      111 |      14.0 |
| NEV   |       46 |       5.8 |
| MEL   |       31 |       3.9 |
| SEK   |       20 |       2.5 |
| Total |      794 |     100.0 |

# 4. Exploratory analysis

The exploratory analysis is descriptive and uses only the cleaned data, without the LLM. Classes are very unbalanced: BCC has 56.5% of the patients and SEK 2.5% (Table 1). The main findings are the following (Tables A1 and A2 and Figures A1 to A3 in the appendix).

-   **Age separates NEV from the others.** Patients with a nevus are much younger (mean 39.5 years) than all other classes (59 to 69 years).
-   **Body region is very informative.** NEV and MEL are mostly on the back (39.1% and 29.0%, against 8.5% for BCC), BCC is common on the nose (17.1%, while NEV, MEL and SEK never appear there), and ACK is on the forearm (29.9%) and the hand (10.9%).
-   **Symptoms separate benign from malignant lesions.** Itching is reported by 73% to 78% of ACK, BCC and SCC patients but only 11% to 25% of the others, and bleeding by 51.9% of BCC patients and none of the NEV or MEL patients.
-   **Growth and change.** ACK lesions rarely grew (73.7% answer no) or changed (94.2% answer no), while 58.1% of MEL lesions changed.
-   **Patient background variables** (cancer history, water and sewage, origin of the mother, drinking, sex) show no clear relation with the class.
-   **Diameters** are strongly correlated (Spearman 0.89), and MEL lesions are the largest (mean 16.0 and 12.2 mm).

The answers for growth and change have many "not known" values, almost none for ACK, which may reflect how the form was filled in and could carry information about the class. Age, region, the symptoms, growth, change and the diameters carry the signal in this description. These patterns are what a dermatologist would expect, and we expect the same signal in the models.

# 5. The AI prior

**Model and prompt.** We use Claude Haiku 5.5 through the Anthropic API, called **once per patient** for all 794 patients. The answers are stored, so every split reads the same probabilities. The prompt follows the structure of the paper's Appendix A.1: a fixed system message explains each feature, gives a clinical profile of each of the six diagnoses from general medical knowledge and describes how to reason, and the case is a list of feature and value pairs. The model gives a probability for each class. The prompt contains **nothing learned from the relationship between features and diagnoses in our data**, and it was fixed before the full run, so that the prior is a prior. All 794 answers were valid, at a total cost of about 0.36 US dollars.

**Quality of the prior** (true labels used only for evaluation).

-   The most likely class is correct for 41.1% of the patients, below the 56.5% of always predicting BCC. By design, the LLM was not told the class frequencies.
-   The average probability given to the true class is 0.29, well above the 0.167 of a uniform guess, so the prior is informative.
-   The errors are systematic: BCC is often called SCC (139 patients) or MEL (57), ACK is called SCC (38) or SEK (22), and NEV sometimes MEL (15). MEL is recognised well (21 of 31).

So the AI is informative but biased towards SCC and MEL and away from BCC: a moderate $\alpha$ should help, and a large one should pull predictions towards the biases of the LLM.

# 6. Experimental design

The experiment is the analogue of Figure 1 of the paper. We make 10 random splits of the 794 patients, at patient level and **stratified by class**, so that the rare classes appear in every labelled set. Stratifying uses the true classes of all patients, which would not be possible in practice, but these labels only fix the class proportions of the three sets and are not used anywhere else in the analysis. Each split has 15% **labelled** patients, $n = 120$ (BCC 67, ACK 21, SCC 17, NEV 7, MEL 5, SEK 3), 65% **unlabelled** patients, $N = 516$, whose LLM probabilities build $F_{AI}$, and 20% **test** patients, 158, used only to measure performance. The splits are the same for every $\alpha$, so differences between values of $\alpha$ are paired within each split.

For each split and each $\alpha$ we run the posterior bootstrap of Section 2.8 with $B = 200$ draws and predict the test patients with (2.9). The grid for $\alpha$ is $0$ and 17 values from $0.1$ to $1000$ on a log scale. Numeric features are standardised with the labelled and unlabelled patients of the split.

**Metrics.** Since BCC is 57% of the patients, accuracy mostly rewards predicting BCC (always saying BCC gives 0.570). The main metric is therefore the **macro F1**: the F1 score of each class, averaged with equal weight over classes. We also report macro recall, macro precision, accuracy, per class F1, and the **log loss** of the predictive probabilities (2.9). The references on the same splits are: always predicting BCC; the LLM alone (its most likely class, with no model); a fit on the AI probabilities only (the limit $\alpha \to \infty$); and an ordinary fit on the labelled patients only.

# 7. Results of the experiment

**Table 2. References, mean over the 10 splits.**

| Reference | Macro F1 (sd) | Macro recall | Macro precision | Accuracy (sd) | Log loss |
|:---|---:|---:|---:|---:|---:|
| Always predict BCC | 0.121 (0.000) | 0.167 | 0.095 | 0.570 (0.000) | not defined |
| LLM alone (no model) | 0.340 (0.038) | 0.421 | 0.374 | 0.397 (0.036) | 1.483 |
| Fit on AI probabilities only | 0.360 (0.046) | 0.440 | 0.394 | 0.420 (0.039) | 1.446 |
| Fit on labelled patients only | 0.343 (0.034) | 0.343 | 0.368 | 0.553 (0.038) | 5.109 |

The fit on labelled patients only has a macro F1 of 0.343, about the same as the LLM alone (0.340) and a little below the fit on AI probabilities only (0.360). Its log loss of 5.1 shows that it is overconfident: our reading, which we did not test, is that with 120 patients and 50 features the model nearly separates the training data and gives extreme probabilities. The LLM alone and the AI fit have good recall, because they predict the rare classes, but low accuracy, because they under predict BCC.

**Table 3. Posterior bootstrap with the AI prior, selected values of alpha, mean over the 10 splits (standard deviation over splits).**

| alpha | Macro F1 (sd) | Macro recall | Macro precision | Accuracy (sd) | Log loss |
|:------|--------------:|-------------:|----------------:|--------------:|---------:|
| 0     | 0.342 (0.039) |        0.340 |           0.369 | 0.557 (0.040) |    3.205 |
| 1     | 0.343 (0.049) |        0.341 |           0.371 | 0.560 (0.043) |    2.137 |
| 3.16  | 0.346 (0.052) |        0.344 |           0.371 | 0.565 (0.038) |    1.664 |
| 10    | 0.377 (0.051) |        0.378 |           0.415 | 0.572 (0.041) |    1.351 |
| 31.6  | 0.394 (0.059) |        0.409 |           0.400 | 0.584 (0.045) |    1.212 |
| 100   | 0.409 (0.069) |        0.431 |           0.405 | 0.594 (0.051) |    1.166 |
| 178   | 0.418 (0.055) |        0.448 |           0.414 | 0.582 (0.044) |    1.177 |
| 316   | 0.415 (0.058) |        0.457 |           0.413 | 0.558 (0.047) |    1.215 |
| 562   | 0.411 (0.067) |        0.471 |           0.412 | 0.532 (0.052) |    1.264 |
| 1000  | 0.395 (0.058) |        0.465 |           0.405 | 0.492 (0.040) |    1.315 |

![Figure 1. Test macro F1 against alpha, mean over 10 splits, for the AI prior with the full LLM probabilities and with the most likely class only. The horizontal lines are alpha = 0 and the references of Table 2.](../classification/results/posterior_bootstrap/fig_macro_f1.png){width=80%}

What we see:

-   **Small alpha does nothing.** Up to $\alpha \approx 3$ the AI rows carry less than 3% of the weight, and macro F1 stays at the level of $\alpha = 0$ (0.342 to 0.346). The log loss already falls from 3.21 to 1.66.
-   **Moderate and large alpha help.** Macro F1 is highest at $\alpha = 178$, with 0.418 against 0.342 at $\alpha = 0$, a gain of 0.075. This is higher than the fit on labelled patients only (0.343) and the fit on AI probabilities only (0.360), so combining the two is better than either alone. Macro recall rises from 0.340 to 0.448: the AI makes the classifier willing to predict the rare classes.
-   **Too much alpha hurts accuracy.** Accuracy peaks at 0.594 for $\alpha = 100$ (always predicting BCC gives 0.570) and drops to 0.492 at $\alpha = 1000$, where about 89% of the weight is on the AI rows and the classifier inherits the LLM's tendency to under predict BCC.
-   **Log loss** falls from 3.21 at $\alpha = 0$ to 1.17 at $\alpha = 100$ and then rises slowly, so the predicted probabilities are much better calibrated.

**Paired comparison and choice of alpha.** Because the splits are the same, we compare each $\alpha$ with $\alpha = 0$ within each split. For $\alpha$ from 100 to 316 the AI prior is better than $\alpha = 0$ in all 10 splits, with an average gain of 0.067 to 0.075 in macro F1, while below $\alpha = 3$ there is no difference. Paired t tests agree, but they are a rough guide only, because the splits come from the same 794 patients. The best $\alpha$ differs a lot between splits, from 5.6 to 562 with a median of 178, because each test set has only 158 patients; the mean curve (Figure 1) suggests a broad optimum between about 100 and 560.

**Per class.** BCC and ACK are handled best (F1 0.74 and 0.56 at $\alpha = 178$). MEL goes from 0.154 to 0.323 and SCC from 0.216 to 0.295: the LLM has useful knowledge about these classes, and they gain the most. NEV improves from 0.432 to 0.499. SEK stays very low (0.05 to 0.13): with 3 labelled and 4 test patients per split the class cannot be learned, and the LLM does not recognise it either.

**Full probabilities against the most likely class.** In the paper's skin disease example the AI enters only through its most likely class (Sec. 5.1). To see whether keeping the whole probability vector matters, we ran the experiment a second time with $p_j$ replaced by a one hot vector on the most likely class (ties broken at random), with the same splits, $\alpha$ grid, $B = 200$ and model. Each unlabelled patient then gives one row with Dirichlet parameter $\alpha / N$ instead of $K$ rows with parameters $\alpha\, p_{jk} / N$ (Table 4, Figure 1, and Figure A4 in the appendix).

**Table 4. Full probabilities against the most likely class, mean over the 10 splits.** "Splits better" counts the splits where the full probabilities win (higher macro F1, lower log loss).

| alpha | Macro F1, probabilities | Macro F1, most likely class | Splits better (F1) | Log loss, probabilities | Log loss, most likely class | Splits better (log loss) |
|:---|---:|---:|---:|---:|---:|---:|
| 1 | 0.343 | 0.343 | 6 of 10 | 2.137 | 2.331 | 9 of 10 |
| 10 | 0.377 | 0.389 | 4 of 10 | 1.351 | 1.632 | 10 of 10 |
| 31.6 | 0.394 | 0.396 | 7 of 10 | 1.212 | 1.544 | 10 of 10 |
| 100 | 0.409 | 0.403 | 6 of 10 | 1.166 | 1.650 | 10 of 10 |
| 178 | 0.418 | 0.396 | 7 of 10 | 1.177 | 1.760 | 10 of 10 |
| 316 | 0.415 | 0.393 | 8 of 10 | 1.215 | 1.944 | 10 of 10 |
| 562 | 0.411 | 0.387 | 8 of 10 | 1.264 | 2.193 | 10 of 10 |
| 1000 | 0.395 | 0.384 | 8 of 10 | 1.315 | 2.523 | 10 of 10 |

-   **Both versions help.** With either version the macro F1 rises above $\alpha = 0$ from about $\alpha = 5$, so the gain does not depend on keeping the whole probability vector.
-   **Macro F1: a tendency in favour of the full probabilities at large alpha.** For $\alpha$ between 3 and 30 the most likely class is slightly better (0.389 against 0.377 at $\alpha = 10$). From $\alpha = 100$ on the full probabilities are better, and the best value is 0.418 ($\alpha = 178$) against 0.403 ($\alpha = 100$). They win in 7 or 8 of the 10 splits for $\alpha \geq 178$, but the paired p values are between 0.05 and 0.25 (0.048 at $\alpha = 562$), so this is a tendency rather than a clear result.
-   **Log loss: a clear advantage for the full probabilities.** The log loss is lower with the full probabilities in all 10 splits for every $\alpha$ from 1.78 on, with a minimum of 1.17 against 1.54. With the most likely class it rises quickly for large $\alpha$ (2.52 at $\alpha = 1000$): a hard label treats an uncertain LLM answer as certain, so the posterior becomes overconfident as the AI gets more weight.
-   **Accuracy and BCC.** At $\alpha = 178$ the accuracy is 0.582 with the full probabilities and 0.505 with the most likely class, mostly because of BCC (F1 0.739 against 0.654). Both versions under represent BCC in the AI rows, but with hard labels every such row counts as certain, which pushes the predictions away from BCC more strongly at large $\alpha$.

Our reading, not tested separately, is that the most likely class throws away the LLM's own uncertainty: a patient with probabilities 0.5 and 0.4 counts as fully one class, exactly as a patient with 0.95. Keeping the vector lets uncertain answers contribute little and confident ones a lot, which matters most when the AI gets a large weight.

# 8. Inference on the coefficients

The experiment above is about prediction. We now look at what the posterior says about the coefficients, in **one split** (split 1) with $\alpha = 178$, the value with the best mean macro F1. We use the $B = 200$ posterior draws of that fit and compare them with 1000 draws from the prior (Section 2.7) and with the posterior at $\alpha = 0$. We report contrasts against BCC, $\beta_{kj} = \theta_{kj} - \theta_{\mathrm{BCC},j}$: the change in the log odds of class $k$ against BCC when feature $j$ increases by one unit (one standard deviation for the numeric features, 0 to 1 for the binary ones). These describe associations, not causes.

**Prior, posterior and the labelled data only.** Of the 250 contrasts (50 features, 5 classes against BCC), only 6 have a 95% interval that excludes 0 under the prior (median standard deviation 2.08), 17 under the posterior at $\alpha = 178$ (median standard deviation 1.56), and 175 under the posterior at $\alpha = 0$, whose coefficients are also much larger (median absolute value 2.33, against 0.78). The last number is an artefact and not evidence (our reading, not tested): with 120 labelled patients, 50 features and 6 classes the labelled data are almost perfectly separable, so the fitted coefficients become very large, and the AI prior acts as a regulariser that pulls them towards reasonable values. This matches the log loss (3.2 at $\alpha = 0$, 1.2 at $\alpha = 178$).

**Table 5. Selected effects, split 1. Log odds against BCC, with 95% credible intervals, and the odds ratio.**

| Feature and contrast | Posterior, alpha = 178: mean (95% interval) | Odds ratio (95% interval) | Posterior, alpha = 0: mean (95% interval) | Prior: mean (sd) |
|:---|---:|---:|---:|---:|
| age, NEV vs BCC | -1.35 (-2.18, -0.61) | 0.26 (0.11, 0.55) | -3.32 (-3.82, -2.68) | -1.33 (0.60) |
| not raised, ACK vs BCC | 2.25 (1.09, 3.62) | 9.49 (2.96, 37.2) | 6.39 (5.02, 7.80) | 2.82 (0.95) |
| did not grow, ACK vs BCC | 1.96 (0.38, 3.50) | 7.12 (1.47, 33.1) | 9.70 (6.90, 11.60) | 0.63 (1.04) |
| changed, MEL vs BCC | 2.19 (0.50, 4.26) | 8.94 (1.65, 70.7) | 5.03 (3.06, 6.36) | 1.23 (1.29) |
| region back, NEV vs BCC | 3.17 (0.85, 5.97) | 23.9 (2.34, 391.0) | 3.60 (1.98, 4.78) | 3.42 (1.71) |
| region hand, SCC vs BCC | 4.33 (1.44, 7.54) | 75.7 (4.20, 1876.5) | 12.99 (8.33, 17.56) | 2.99 (1.97) |
| region forearm, ACK vs BCC | 2.11 (0.42, 3.97) | 8.22 (1.52, 52.7) | 8.42 (5.12, 10.78) | 1.83 (1.33) |

The features with the strongest posterior evidence are those found in the exploratory analysis (Section 4): elevation (ACK against BCC), age (NEV against BCC), body region, and whether the lesion grew or changed. The evidence is moderate even for these (largest ratio of posterior mean to standard deviation 3.6), and at $\alpha = 0$ the same ratios are roughly 2 to 3.5 times larger, which again shows the instability of the labelled only fit.

-   **Age and NEV.** One standard deviation more in age (14.8 years) multiplies the odds of NEV against BCC by 0.26 (95% interval 0.11 to 0.55), in line with nevi occurring in young patients. The prior mean ($-1.33$) and the posterior mean ($-1.35$) are almost the same, so the LLM already knew this and the labelled data confirm it.
-   **ACK.** A lesion that is not raised has odds of ACK against BCC about 9.5 times larger, and a lesion that did not grow about 7.1 times larger. For growth the prior mean (0.63) is far from the posterior (1.96): the AI did not expect this, and the labelled data moved the belief.
-   **MEL.** A lesion that changed has odds of MEL against BCC about 8.9 times larger, in line with 58.1% of MEL lesions that changed.
-   **Region.** The back for NEV, the hand for SCC and the forearm for ACK agree with the exploratory analysis, with very wide intervals because these regions have few patients in one labelled set.
-   **Shrinkage.** For age, SCC against BCC, the labelled data alone suggest a large positive effect (mean 2.85), while the posterior with the AI prior stays near 0.25, close to the prior.

This is one split, with 120 labelled patients, 200 draws and no correction for the many coefficients examined, and the posterior at $\alpha = 178$ is a compromise with an AI that we know is biased.

# 9. Discussion and conclusion of the classification

**Main findings.**

1.  With 15% of the patients labelled, the AI prior raises the test macro F1 from 0.342 ($\alpha = 0$) to 0.418 ($\alpha = 178$), better than the labelled only fit (0.343) and the AI only fit (0.360), in all 10 splits for $\alpha$ between 100 and 316. The log loss drops from 3.2 to 1.2, so the predicted probabilities improve, not only the labels.
2.  Accuracy improves only a little (0.557 to 0.594 at the best value) and is not far from always predicting BCC (0.570), so the macro F1 tells the story better.
3.  The AI helps most for the rare classes MEL and SCC, and does not rescue SEK.
4.  Too much weight is harmful. At $\alpha = 1000$ accuracy falls to 0.492, because the posterior inherits the LLM's bias against BCC. This is what the theory of the paper predicts (Theorem 1), and it is the reason to tune $\alpha$.
5.  For the coefficients, the labelled only posterior is extreme and overconfident. The AI prior stabilises it, and the posterior at $\alpha = 178$ agrees with the exploratory analysis and with clinical expectations, with wide intervals.
6.  Keeping the whole LLM probability vector is better than keeping only its most likely class, as the paper does: the best macro F1 is a little higher (0.418 against 0.403, a tendency across splits) and the log loss is clearly lower at every alpha (Table 4).

**Limitations.**

-   **Alpha is chosen on the test sets.** Following Figure 1 of the paper, we pick the best $\alpha$ by test performance, so the reported gain at the best value is optimistic. The broad plateau between 100 and 560 and the paired results make a real gain plausible, but a clean evaluation would choose $\alpha$ on the labelled data (cross validation, or the calibration of the paper, Sec. 4.1).
-   **Small data.** Each split has 120 labelled and 158 test patients, with 3 to 7 labelled patients in the three smallest classes, and the standard deviations between splits are large (0.04 to 0.07 in macro F1).
-   **One lesion per patient, complete cases only.** The results apply to patients with complete records, and the random choice of lesion is a source of variation that we did not study. The "not known" answers for growth and change may also carry information about the class.
-   **One LLM, one prompt,** fixed in advance and not tuned, which keeps the prior honest but may leave performance on the table.
-   **Inference from one split,** with intervals that were not calibrated for coverage.

**Conclusion.** The AI prior of O'Hagan & Ročková works in this multiclass problem in the way the theory suggests. A moderately informative but biased LLM gives a clear improvement when its weight is between the number of labelled patients and a few times that number ($\alpha$ from about 100 to 500 with $n = 120$), and it does harm when its weight is too large. Using the full probability vector of the LLM through $N \times K$ weighted rows is a simple way to put the AI into the posterior bootstrap without sampling imaginary labels.

# 10. Regression application: AI use and students' outcomes

Is weekly use of AI tools related to students' critical thinking and grades? Outcomes such as grades are costly to collect, while the characteristics of students are easy to obtain, so this is a natural use case of the method, and the topic itself makes the question of trusting AI predictions particularly relevant.

We use *Campus AI Pulse 2026: Student AI Usage & Academic Performance* (Aamir, 2026), published on Kaggle under the CC BY-NC-SA 4.0 licence, with 1200 students and 24 variables. The description states that the data are **synthetic** ("They are not responses from real students"), so we use them to study how the method behaves, not to draw conclusions about real students. The outcomes are the critical-thinking score (0 to 100) and the CGPA (0 to 4), and the predictor of interest is the number of hours per week a student uses AI tools. The LLM sees 12 characteristics of each student (demographics, study programme, university AI policy, AI use and study habits; the full list is in Appendix B). Variables that describe consequences of AI use, measured at the same time as the outcomes, are not used.

**Exploratory analysis** (Figure B1 in the appendix). The data are clean: no missing values, duplicates or impossible values, and no single variable explains more than 5% of either outcome. Consistent with the data being simulated, CGPA is almost exactly normally distributed (skewness 0.00) and capped at 4.0, and 12% of students report zero AI hours. AI hours are strongly correlated with the share of assignments done with AI ($r = 0.87$), so the two effects cannot be separated well, and we do not adjust one for the other (Section 12). The signal is weak: on all 1200 students, one more hour of AI use per week goes with a critical-thinking score lower by 0.301 points (95% confidence interval $-0.441$ to $-0.160$, $R^2 = 0.015$) and a CGPA higher by 0.0079 (0.0032 to 0.0125, $R^2 = 0.009$). Adjusted for the student's background and study habits (Model 2), the slopes are almost the same: $-0.321$ ($-0.467$ to $-0.175$) and 0.0076 (0.0028 to 0.0123).

# 11. The LLM prior for the regression

With a fixed seed the students are split into 300 labelled and 900 unlabelled ("AI") students, whose outcomes are hidden from the analysis and used only for evaluation. For every AI student we send the student's features to an LLM and ask for the probabilities of the bins of Section 2.9. Following the paper's set-up, we use a reasoning model (gpt-oss-120b, an open-weight model by OpenAI, through the Groq service), one student per request, a detailed prompt in the style of the paper's Appendix A.1 and temperature 0.7. Table 6 compares the LLM's predictions with the hidden true outcomes ("LLM" is the mean of the LLM's distribution for each student).

**Table 6. LLM predictions against the true outcomes, 900 AI students.**

| outcome | | mean | correlation with truth | MSE | AI-hours slope, Model 1 | AI-hours slope, Model 2 |
|---|---|---|---|---|---|---|
| critical thinking | LLM | 62.4 | 0.09 | 158 | −0.42 | −0.49 |
| | truth | 61.8 | | 138 (variance) | −0.30 | −0.34 |
| CGPA | LLM | 2.88 | 0.05 | 0.21 | −0.006 | −0.009 |
| | truth | 3.05 | | 0.15 (variance) | +0.008 | +0.007 |

The LLM cannot predict individual students: the correlations are close to zero and the MSEs are larger than the variance, so it does worse than always predicting the average. But it holds a *belief about the population*. For critical thinking it gets the average right and implies the right direction of the effect of AI use, about 1.4 times too strong. For CGPA it implies the **opposite** direction. The same holds after adjusting for the student's background (Model 2). As the results show, it is this population-level relationship, and not the accuracy for individual students, that decides whether the AI prior helps.

# 12. Experimental design for the regression

**Two models.** Model 1 is the slope of AI hours alone, $x = (1, \text{AI hours})$. Model 2 adds the student's background and study habits: age, gender, country, university type, programme, year of study, university AI policy and study hours (28 coefficients after coding the categorical variables as indicators), so its slope is the association with AI hours holding these fixed. Model 2 leaves out the three other variables that describe AI use itself, because they are part of the exposure rather than background: the main AI tool, whose level "No AI tool" is exactly the 148 students with zero AI hours, the main use case ("No AI use", the same students), and the share of assignments done with AI ($r = 0.87$ with AI hours). The variables were fixed in advance, not selected from the data. Both models use the same LLM answers, splits and seeds.

**Design.** For each outcome and model we estimate the slope of AI hours with $n = 100$ and $n = 300$ labelled students, over the grid $\alpha \in \{0, 1, 3, 10, 30, 100, 300, N, 1000\}$, always with the posterior bootstrap. We compare three settings: **real data only** ($\alpha = 0$), **1:1 pooling** ($\alpha = N$, every AI student counts like a real one) and **$\alpha$ chosen by calibration**. To evaluate them we repeat the analysis on **100 random splits**. In each split 600 of the 900 AI students form the AI data ($N = 600$), so that the AI part changes between splits; the labelled students are drawn from the remaining 600 students, and the "truth" is the least-squares slope on all students not used as labelled data. We report bias, root mean squared error (RMSE), coverage of the 90% interval, its average width, and how often the estimate has the correct sign.

# 13. Results of the regression

**Table 7. Performance over 100 random splits, slope of AI hours, Model 1, posterior bootstrap** (90% intervals; for calibration, the mean of the chosen $\alpha$).

| outcome | n | setting | $\alpha$ | bias | RMSE | coverage | width | correct sign |
|-----------------------------------------|--------|----------------------------------|----------------------------|-------------------|-----------------|--------------------|-----------------|----------------|
| critical thinking | 300 | real data only | 0 | 0.017 | 0.147 | 0.88 | 0.45 | 0.99 |
|  |  | 1:1 pooling | 600 | −0.075 | 0.107 | 0.93 | 0.38 | 1.00 |
|  |  | calibration | about 737 | −0.056 | 0.127 | 0.84 | 0.36 | 1.00 |
| critical thinking | 100 | real data only | 0 | 0.061 | 0.293 | 0.81 | 0.79 | 0.80 |
|  |  | 1:1 pooling | 600 | −0.097 | 0.118 | 0.98 | 0.45 | 1.00 |
|  |  | calibration | about 532 | −0.013 | 0.210 | 0.92 | 0.56 | 0.92 |
| CGPA | 300 | real data only | 0 | −0.0002 | 0.0050 | 0.88 | 0.0157 | 0.99 |
|  |  | 1:1 pooling | 600 | −0.0097 | 0.0100 | 0.22 | 0.0152 | 0.16 |
|  |  | calibration | about 179 | −0.0040 | 0.0070 | 0.73 | 0.0170 | 0.76 |
| CGPA | 100 | real data only | 0 | 0.0009 | 0.0086 | 0.87 | 0.0272 | 0.85 |
|  |  | 1:1 pooling | 600 | −0.0122 | 0.0123 | 0.08 | 0.0187 | 0.00 |
|  |  | calibration | about 300 | −0.0059 | 0.0099 | 0.68 | 0.0262 | 0.54 |

![Figure 2. The three settings on one example split (the saved split: 300 or 100 labelled students and the 900 AI students): posterior mean and 90% interval of the AI-hours slope. On this split 1:1 pooling uses all 900 AI students ($\alpha = N = 900$). Dashed line: truth; grey line: zero. On the right: coverage and RMSE over the 100 random splits (Table 7), where $N = 600$.](../regression/output_final/method_comparison.png){width=100%}

![Figure 3. The alpha grid, in the style of the paper's Figure 4: RMSE (top), coverage of the 90% interval (middle) and its width (bottom) over the 100 random splits, with 100 (solid) and 300 (dashed) labelled students. Orange: the bootstrap estimate of coverage that calibration uses; dotted line: 90%.](../regression/output_final/alpha_grid.png){width=100%}

The main findings are the following.

1.  **When the LLM's belief points the right way, the AI prior helps, most of all with few labels.** For critical thinking with 100 labelled students, 1:1 pooling reduces the RMSE by 60% (0.293 to 0.118), gives the correct sign in every split (80% with the real data only), and narrows the interval (0.79 to 0.45) while it still covers the truth in 98% of the splits. With 300 labelled students the gain is smaller (0.147 to 0.107), as expected when the real data are already informative. The RMSE falls steadily as $\alpha$ grows up to about 300 (Figure 3).
2.  **When the LLM's belief points the wrong way, a large AI weight fails.** For CGPA with 100 labelled students, 1:1 pooling gives the wrong sign in every split (the real data alone give the correct sign in 85%). Because the interval is also narrow, it covers the truth in only 8% of the splits, and never at $\alpha = 1000$: a precise but wrong answer. The bias is the one predicted by (2.12): with $n = 100$ and $\alpha = 600$ the LLM's slope gets about 600/700 of the weight, which gives a bias of about $0.86 \times (-0.006 - 0.008) \approx -0.012$, and we observe $-0.0122$ (for critical thinking, $-0.10$ predicted and $-0.097$ observed). A small weight ($\alpha \le 30$) does no harm.
3.  **The weight of the AI is a trade-off** (Figure 3). As $\alpha$ grows the estimate becomes more stable but moves towards the LLM's slope, and the interval becomes narrower. For critical thinking it shrinks from 0.79 to 0.45 at $\alpha = N$ with 100 labelled students, and from 0.45 to 0.38 with 300. The narrower interval is what makes a wrong belief dangerous: for CGPA it shrinks around the LLM's slope (0.027 to 0.019 with 100 labelled students) and stops covering the truth.
4.  **Calibration captures the benefit but not the risk.** For critical thinking with 100 labelled students it chooses $\alpha \approx 532$ on average, with RMSE 0.210 instead of 0.293 and coverage 0.92. For CGPA it chooses $\alpha \approx 300$ and lets the LLM's bias through: coverage 0.68 and the correct sign in only 54% of the splits. With 100 labelled students the bias of the AI (about 0.012) is about as large as the uncertainty of the labelled data (RMSE 0.0086), so the bootstrap check cannot see it. With 300 labelled students calibration is too generous even for critical thinking: it chooses $\alpha \approx 737$, and the bias of $-0.056$ lowers the coverage to 0.84.

**Model 2: adjusting for the student's background.** Table 8 compares the two models with 100 labelled students, row by row. The full results of Model 2, also with 300 labelled students, are in Table B1 and Figures B2 and B3 in the appendix.

**Table 8. Model 1 and Model 2 with 100 labelled students, over the same 100 random splits** (column model: 1 = Model 1, AI hours alone; 2 = Model 2, adjusted for background and study habits; posterior bootstrap, 90% intervals).

| outcome | setting | model | bias | RMSE | coverage | width | correct sign |
|------------------------------------------|------------------------------------|---------------|---------------------|--------------------|----------------------|--------------------|------------------------|
| critical thinking | real data only | 1 | 0.061 | 0.293 | 0.81 | 0.79 | 0.80 |
|  |  | 2 | 0.040 | 0.337 | 0.76 | 0.79 | 0.80 |
|  | 1:1 pooling | 1 | −0.097 | 0.118 | 0.98 | 0.45 | 1.00 |
|  |  | 2 | −0.146 | 0.161 | 0.90 | 0.46 | 1.00 |
|  | calibration | 1 | −0.013 | 0.210 | 0.92 | 0.56 | 0.92 |
|  |  | 2 | −0.055 | 0.240 | 0.80 | 0.60 | 0.93 |
| CGPA | real data only | 1 | 0.0009 | 0.0086 | 0.87 | 0.0272 | 0.85 |
|  |  | 2 | 0.0006 | 0.0102 | 0.80 | 0.0264 | 0.82 |
|  | 1:1 pooling | 1 | −0.0122 | 0.0123 | 0.08 | 0.0187 | 0.00 |
|  |  | 2 | −0.0139 | 0.0141 | 0.02 | 0.0191 | 0.00 |
|  | calibration | 1 | −0.0059 | 0.0099 | 0.68 | 0.0262 | 0.54 |
|  |  | 2 | −0.0066 | 0.0110 | 0.71 | 0.0279 | 0.42 |

5.  **The adjusted association is almost the same, and so is the LLM's belief about it.** On all 1200 students, adjusting for background changes the slope only a little ($-0.30$ to $-0.32$ for critical thinking, 0.0079 to 0.0076 for CGPA, Section 10), so in these data the background variables do not explain the association with AI hours. The LLM's adjusted beliefs keep the same directions as in Model 1 but are further from the truth (Table 6): $-0.49$ against $-0.34$ for critical thinking, and $-0.009$ against $+0.007$ for CGPA.
6.  **Adjusting costs precision when labels are few.** With 28 coefficients and 100 labelled students, the estimate from the real data alone is noisier than in Model 1 (RMSE 0.337 against 0.293 for critical thinking, 0.0102 against 0.0086 for CGPA), and its 90% intervals are too narrow (coverage 0.76 and 0.80, against 0.81 and 0.87). With so few students per coefficient, the posterior bootstrap underestimates the uncertainty. With 300 labelled students the coverage is 0.88 and 0.85 (Table B1).
7.  **The AI prior behaves as in Model 1, but the bias is larger.** Because the LLM's adjusted belief is further off, 1:1 pooling has a larger bias ($-0.146$ against $-0.097$ for critical thinking, $-0.0139$ against $-0.0122$ for CGPA), again close to (2.12): 600/700 of the LLM's error gives $-0.131$ and $-0.0139$. For critical thinking the AI prior still helps a lot: 1:1 pooling lowers the RMSE by 52% (0.337 to 0.161) and gives the correct sign in every split, but the larger bias already shows in the coverage (0.90, against 0.98 in Model 1). The error is now lowest at $\alpha \approx 300$ (0.151) and rises again for larger weights (0.165 at $\alpha = 1000$, Figure B3), while in Model 1 it kept falling. For CGPA the failure is worse: 1:1 pooling gives the wrong sign in every split and covers the truth in only 2% of them (8% in Model 1). Calibration again captures part of the gain for critical thinking (RMSE 0.240), but its coverage falls to 0.80, and it lets the CGPA bias through (coverage 0.71, correct sign in 42% of the splits).
8.  **A small weight helps in both models, even when the LLM is wrong.** With $\alpha = 30$ the RMSE of Model 2 falls from 0.337 to 0.234 for critical thinking and from 0.0102 to 0.0079 for CGPA, and the slightly wider intervals bring the coverage to 0.94 for both. The price for CGPA is that the sign is correct in 73% of the splits instead of 82%. In Model 1, $\alpha = 30$ has the same effect (Figure 3).

In short, adjusting for other variables does not protect against a wrong belief of the LLM. In both models, whether the AI prior helps depends on how far the LLM's belief about the association is from the truth, compared with the noise in the labelled data.

# 14. Discussion and conclusion of the regression

**Advantages.** The method is simple (a weighted least-squares fit repeated $B$ times), needs no correct parametric model and has one interpretable tuning parameter, the number of real students the AI is worth. With a good LLM belief it reduced the error of the estimated effect by 60% when only 100 labelled students were available, and by 52% for the effect adjusted for background (Model 2).

**What the AI prior contributes.** The LLM could not predict individual students, yet it improved the inference on critical thinking. For a regression coefficient, what matters is whether the relationship implied by the LLM's predictions is close to the true one: the AI prior borrows the LLM's *belief about the relationship*, not its accuracy for individual students. It gains a lot when this belief is right (critical thinking) and fails when it is wrong (CGPA), and $\alpha$ only controls how much of this risk is taken. In the paper's words (Sec. 5.3), the method "embraces bias rather than avoiding it". A plausible reason why the LLM got the direction right for critical thinking is that the synthetic data were generated under the same common belief that heavy AI use harms critical thinking. On synthetic data an LLM can only contribute such general beliefs, not real knowledge about the students.

**Limitations and failure modes.**

-   *Bias is not corrected, only weighted.* When the AI's belief is wrong (CGPA), a large $\alpha$ moves the posterior towards the wrong answer, up to reversing the sign of the effect (Theorem 1).
-   *Adjusting does not protect against a wrong belief.* Adding the student's background (Model 2) did not remove the LLM's error; its adjusted belief was even further from the truth, so the bias was larger. With 28 coefficients and 100 labelled students, the intervals from the real data alone were also too narrow (coverage 0.76).
-   *Choosing* $\alpha$ *is hard with few labels.* Calibration captured the benefit when the LLM was right but let its bias through when it was wrong, because with 100 labelled students the bias is about as large as the uncertainty of the labelled data. Results should therefore be reported over a range of $\alpha$, as in Figure 3.
-   *Dependence on the elicitation.* The prior depends on the prompt and the model; we used one prompt and one model. A first implementation also contained errors that would have invalidated the results (the random seed was set after the split, and answers were matched by their position rather than by student ID).
-   *Approximate predictive distribution.* We approximated the LLM's distribution with probabilities over value ranges instead of prompting it repeatedly for single values. Repeated prompting, or asking for quantiles, would be natural improvements, and we did not test how sensitive the LLM's beliefs are to the format of the question.
-   *The truth is estimated.* Our truth is the least-squares slope on the students who are not labelled, while the paper takes the whole dataset as the truth (Sec. 5.2 and 5.3). Our truth has its own sampling noise. This matters little with 100 labelled students, but it makes the results with 300 look worse. With the slope on all 1200 students as the truth, the real data alone with 300 labelled students cover it in 94% (critical thinking) and 95% (CGPA) of the splits instead of 88% for both (Model 1). That truth contains the labelled students, so it errs in the other direction. The conclusions, which rest on 100 labelled students, are the same with either truth: for example, 1:1 pooling still lowers the critical-thinking RMSE by 59% and gives the wrong CGPA sign in every split.
-   *Synthetic data.* The estimated effects describe the simulated data, not real students.

**Practical recommendations.** Never treat AI labels as real data without checking them; compare the relationship implied by the AI's predictions with the labelled data, in the model that will be reported, before trusting it; report results for a range of $\alpha$, not only for one selected value; and be cautious with calibration when the labelled sample is small.

**Conclusion.** The AI prior of O'Hagan & Ročková carries over to a continuous outcome, and Theorem 1 explains its behaviour: for least squares, the posterior is centred near a weighted average of the slope in the labelled data and the slope implied by the LLM (2.12). With 100 labelled students and 1:1 pooling, an LLM whose belief about the relationship was right cut the error of the estimated effect by 60%, and one whose belief was wrong gave the wrong sign in every split, with intervals that covered the truth in only 8% of the splits. Adjusting for the student's background (Model 2) changed neither conclusion. The weight given to the AI therefore decides the result, and with few labels the paper's calibration could not reliably tell a right belief from a wrong one.

# 15. Comparing the two applications

The two applications use the same framework on two different problems, and together they show when the AI prior helps.

-   **What the LLM knew.** In the classification the LLM had some skill for individual patients: the average probability it gave to the true class was 0.29, against 0.167 for a uniform guess (Section 5). In the regression it had almost none (correlation 0.09 with the true critical-thinking score, Table 6), so only its belief about the population-level relationship mattered, and this belief was right for one outcome and wrong for the other.
-   **How the LLM entered the model.** The classification uses the whole probability vector of each patient as $N \times K$ weighted rows, an exact form of the base measure (2.5). The regression uses the same $N \times K$ form, with one atom per student and value range and a value drawn inside the range (Section 2.9). In the classification, keeping the whole vector instead of the most likely class lowered the log loss in every split for every $\alpha$ from 1.78 on (minimum 1.17 against 1.54); for the same reason the regression keeps the whole binned distribution of the LLM instead of one predicted value.
-   **How** $\alpha$ **was chosen.** Both parts report results over a grid of $\alpha$. The classification takes the best value on the test sets, with a broad optimum between about 100 and 560 for $n = 120$, which its own limitations call optimistic (Section 9). The regression also chooses $\alpha$ from the labelled data by calibration, which captured the gain for critical thinking but let the CGPA bias through. The gains at the best $\alpha$ should therefore be read as an upper bound on what can be achieved in practice.
-   **The common lesson.** A moderate weight helps when the LLM carries useful information, and too much weight imports its bias, as Theorem 1 predicts. In the classification, accuracy falls from 0.594 at $\alpha = 100$ to 0.492 at $\alpha = 1000$. In the regression, 1:1 pooling gives the wrong sign of the CGPA effect in every split with 100 labelled students, with or without adjusting for background. In both cases the AI prior is only as good as the LLM's beliefs, which should be checked against the labelled data before they are trusted.

# Use of AI tools

AI tools were used to help understand the paper and to write
and debug parts of the R code. All analysis choices, results and interpretations were checked by the
authors.

# References

-   Aamir, M. (2026). *Campus AI Pulse 2026: Student AI Usage & Academic Performance* [synthetic dataset]. Kaggle. https://www.kaggle.com/datasets/aamir28/student-ai-usage-and-academic-performance-2026 (CC BY-NC-SA 4.0).
-   Ferguson, T. S. (1973). A Bayesian analysis of some nonparametric problems. *Annals of Statistics* 1(2):209 to 230.
-   O'Hagan, S. and Ročková, V. (2025). AI-Powered Bayesian Inference. arXiv:2502.19231.
-   Pacheco, A. G. C. et al. (2020). PAD-UFES-20: a skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief* 32:106221.
-   Rubin, D. B. (1981). The Bayesian bootstrap. *Annals of Statistics* 9(1):130 to 134.
-   Syring, N. and Martin, R. (2019). Calibrating general posterior credible regions. *Biometrika* 106(2):479 to 486.

# Appendix: additional tables and figures

## A. Classification (PAD-UFES-20)

Tables A1 and A2 and Figures A1 to A3 support the exploratory analysis of Section 4 (794 cleaned patients); Figure A4 supports Section 7.

**Table A1. Numeric features by class, mean (standard deviation).**

| Variable, mean (sd) | BCC | ACK | SCC | NEV | MEL | SEK | All |
|:---|---:|---:|---:|---:|---:|---:|---:|
| age (years) | 62.3 (13.6) | 63.9 (11.6) | 69.0 (13.1) | 39.5 (17.8) | 59.3 (11.6) | 69.0 (15.1) | 62.2 (14.8) |
| Fitzpatrick type | 2.2 (0.7) | 2.4 (0.7) | 2.2 (0.7) | 2.6 (0.9) | 2.3 (0.7) | 2.7 (1.3) | 2.3 (0.8) |
| diameter_1 (mm) | 11.4 (8.2) | 10.3 (6.3) | 13.2 (10.0) | 11.0 (14.9) | 16.0 (8.5) | 9.5 (5.3) | 11.6 (8.7) |
| diameter_2 (mm) | 8.5 (6.2) | 8.0 (5.2) | 9.9 (5.5) | 6.8 (6.7) | 12.2 (7.5) | 7.0 (4.3) | 8.6 (6.0) |

**Table A2. Share of patients with selected answers, by class (%).**

| Level (share of patients, %) |  All |  BCC |  ACK |  SCC |  NEV |  MEL |  SEK |
|:-----------------------------|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| region = BACK                |  9.7 |  8.5 |  2.9 |  6.3 | 39.1 | 29.0 |  5.0 |
| region = NOSE                | 11.1 | 17.1 |  4.4 |  4.5 |  0.0 |  0.0 |  0.0 |
| region = FACE                | 26.3 | 32.5 | 18.2 | 17.1 | 17.4 |  9.7 | 40.0 |
| region = FOREARM             | 12.6 |  7.6 | 29.9 | 18.0 |  0.0 | 12.9 |  5.0 |
| region = HAND                |  3.9 |  1.1 | 10.9 |  9.0 |  2.2 |  0.0 |  0.0 |
| itch = True                  | 67.9 | 75.1 | 73.0 | 78.4 | 10.9 | 16.1 | 25.0 |
| bleed = True                 | 36.8 | 51.9 | 15.3 | 32.4 |  0.0 |  0.0 | 10.0 |
| hurt = True                  | 25.7 | 35.6 | 12.4 | 24.3 |  0.0 |  0.0 |  0.0 |
| elevation = False            | 27.0 | 13.8 | 53.3 | 22.5 | 63.0 | 67.7 | 20.0 |
| grew = True                  | 39.4 | 45.2 | 21.9 | 36.0 | 23.9 | 64.5 | 45.0 |
| grew = False                 | 24.8 | 14.0 | 73.7 | 18.9 | 17.4 |  3.2 | 15.0 |
| grew = UNK                   | 35.8 | 40.8 |  4.4 | 45.0 | 58.7 | 32.3 | 40.0 |
| changed = True               |  9.8 |  7.6 |  4.4 | 12.6 | 10.9 | 58.1 |  5.0 |
| changed = False              | 55.0 | 51.7 | 94.2 | 42.3 | 30.4 | 12.9 | 55.0 |
| changed = UNK                | 35.1 | 40.8 |  1.5 | 45.0 | 58.7 | 29.0 | 40.0 |

![Figure A1. Numeric features by class.](../classification/results/eda/numeric_by_class.png){width=85%}

![Figure A2. Lesion features by class.](../classification/results/eda/lesion_features_by_class.png){width=85%}

![Figure A3. Patient features by class.](../classification/results/eda/patient_features_by_class.png){width=85%}

![Figure A4. Test log loss against alpha (log scale) for the full LLM probabilities and for the most likely class only, mean over 10 splits (Section 7).](../classification/results/posterior_bootstrap/fig_log_loss.png){width=85%}

## B. Regression (Campus AI Pulse 2026)

**Variables.** The LLM sees 12 characteristics of each student: age, gender, country, university type, programme, year of study, university AI policy, main AI tool, main use case, AI hours per week, percentage of assignment work done with AI, and study hours per week. The other variables are the student ID, the two outcomes, two further indicators of AI use (whether the student uses AI, which is already implied by zero AI hours, and a paid AI subscription), the self-rated prompt skill, and six variables that describe consequences of AI use measured at the same time as the outcomes (AI-dependency score and level, time saved, integrity concern, AI-detector flag, would recommend AI); these are not used. The regression uses AI hours alone (Model 1) and AI hours with the eight background and study variables of Section 12 (Model 2).

**Table B1. Model 2 (AI hours, background and study habits): performance over 100 random splits, posterior bootstrap** (as Table 7; 90% intervals; for calibration, the mean of the chosen $\alpha$).

| outcome | n | setting | $\alpha$ | bias | RMSE | coverage | width | correct sign |
|-----------------------------------------|--------|----------------------------------|----------------------------|-------------------|-----------------|--------------------|-----------------|----------------|
| critical thinking | 300 | real data only | 0 | 0.039 | 0.165 | 0.88 | 0.45 | 0.99 |
|  |  | 1:1 pooling | 600 | −0.100 | 0.129 | 0.85 | 0.38 | 1.00 |
|  |  | calibration | about 558 | −0.049 | 0.155 | 0.68 | 0.40 | 1.00 |
| critical thinking | 100 | real data only | 0 | 0.040 | 0.337 | 0.76 | 0.79 | 0.80 |
|  |  | 1:1 pooling | 600 | −0.146 | 0.161 | 0.90 | 0.46 | 1.00 |
|  |  | calibration | about 489 | −0.055 | 0.240 | 0.80 | 0.60 | 0.93 |
| CGPA | 300 | real data only | 0 | 0.0001 | 0.0054 | 0.85 | 0.0155 | 0.97 |
|  |  | 1:1 pooling | 600 | −0.0107 | 0.0111 | 0.15 | 0.0156 | 0.00 |
|  |  | calibration | about 147 | −0.0037 | 0.0072 | 0.76 | 0.0176 | 0.79 |
| CGPA | 100 | real data only | 0 | 0.0006 | 0.0102 | 0.80 | 0.0264 | 0.82 |
|  |  | 1:1 pooling | 600 | −0.0139 | 0.0141 | 0.02 | 0.0191 | 0.00 |
|  |  | calibration | about 279 | −0.0066 | 0.0110 | 0.71 | 0.0279 | 0.42 |

![Figure B1. Distributions of the two outcomes and of weekly AI hours (1200 students). Red: normal density with the same mean and standard deviation, for the two outcomes. CGPA is almost exactly normal and capped at 4; 12% of students report zero AI hours.](../regression/output_final/distributions.png){width=90%}

![Figure B2. Model 2 (AI hours, background and study habits): the three settings on the saved split, as in Figure 2 (1:1 pooling with $\alpha = N = 900$ on this split). Dashed line: truth; grey line: zero. On the right: coverage and RMSE over the 100 random splits (Table B1), where $N = 600$.](../regression/output_final/method_comparison_multivariable.png){width=100%}

![Figure B3. The alpha grid for Model 2, as in Figure 3: RMSE (top), coverage of the 90% interval (middle) and its width (bottom) over the 100 random splits, with 100 (solid) and 300 (dashed) labelled students. Orange: the bootstrap estimate of coverage that calibration uses.](../regression/output_final/alpha_grid_multivariable.png){width=100%}
