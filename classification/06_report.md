---
title: "Classification with an AI prior: diagnosing skin lesions on PAD-UFES-20"
subtitle: "DSC536 project, classification part, based on O'Hagan & Ročková (2025), arXiv:2502.19231"
author: "[TODO: names]"
---

> **Notes for the group (delete before submission).**
>
> -   **Where this goes.** This is the classification part, written to replace Section 9 of `report/report.md`. Figure paths are relative to the `classification/` folder, where this file lives. If the text is moved into `report/report.md`, change `results/` to `../classification/results/`.
> -   **Source markers.** In the theory, "(paper, Sec. X)" means the statement is in O'Hagan & Ročková. "(standard result)" means textbook probability or statistics. "(our derivation)" and "(our extension)" mean our own reasoning, so check these first.
> -   **Numbers.** All tables are generated from the CSV files written by scripts `01` to `05`. The posterior bootstrap uses B = 200 draws per fit (the script is the reference; early notes said 100). The values for the LLM (Section 5) were taken from the run of script `03` and were not recomputed here.
> -   **Alpha choice.** We report alpha on a grid and mark the best value by test performance, as in the paper's Figure 1. This is optimistic. See the limitations in Section 9.
> -   **Equation numbers of the paper.** Eq. 3.8, Theorem 1 and Sections 4.1, 4.1.1, 5.1 and Appendix A.1 were checked in the project copy of the paper. The number of the prediction formula (eq. 5.1) comes from the project notes, so check it against the paper.

# 1. Goal

We have a clinical dataset of skin lesions with six possible diagnoses, but we pretend that only a small part of the patients has a known diagnosis. For the other patients we have the features (age, body region, symptoms, and so on) and nothing else. A large language model (LLM) can read the features of a patient and give a probability for each diagnosis at almost no cost. These probabilities are informative but they are not data, and they can be biased.

The question of this part of the project is the same as in the paper: how can we use the LLM coherently inside a Bayesian analysis, so that it helps when it is right and does not do much harm when it is wrong? We answer it for a multiclass outcome, following the skin disease example of the paper (Sec. 5.1), and we ask two things.

-   **Prediction.** Does a classifier built with the AI prior predict diagnoses of new patients better than one built from the labelled patients alone, and how much weight should the AI get?
-   **Inference.** Which features are associated with which diagnosis, and how does the AI prior change what we conclude about the coefficients?

The text starts with the theory, then describes the data, the experiments and the results.

# 2. Theory

## 2.1 The data and the unknown distribution

Let $Y \in \{1, \dots, K\}$ be the diagnosis, with $K = 6$, and let $X$ be the vector of features of a patient. We write $Z = (Y, X)$ for one complete record. We observe $n$ labelled patients $$D_n = \{Z_i\}_{i=1}^n = \{(Y_i, X_i)\}_{i=1}^n$$ and $N$ unlabelled patients, for whom we only see $X^*_1, \dots, X^*_N$.

The assumption that everything rests on is the following.

> **(A1)** The labelled records $Z_1, \dots, Z_n$ are independent and identically distributed draws from an unknown distribution $F_0$ of $(Y, X)$. The unlabelled patients come from the same population.

In plain words: the data are the result of an experiment in which we draw $n$ patients independently from one population, and the distribution $F_0$ of that population is unknown. The only source of randomness is which patients we happened to draw. Two consequences.

-   We do **not** assume a likelihood model. The usual approach says that $Y \mid X$ follows a given model with a parameter $\theta$ and that the model is correct. Here $F_0$ has no assumed form, and no parameter is attached to it in advance.
-   Independence is a real requirement. It is the reason for a design choice in Section 3: we keep one lesion per patient, because several lesions of the same patient cannot be treated as independent.

## 2.2 The parameter of interest as a functional of F

If there is no model, what is the parameter? The answer of the paper (Sec. 3, eq. 3.1) is that the parameter is a **property of the population**, that is, a function of the distribution $F$. We choose a loss function $\ell(\theta; z)$ that says how badly the value $\theta$ describes a record $z$, and we define $\theta$ as the value with the smallest average loss in the population: $$\theta(F) = \arg\min_{\theta} \int \ell(\theta; z)\, dF(z), \qquad \theta_0 = \theta(F_0). \tag{2.1}$$ The loss is what defines which property we are asking about. Two textbook examples (standard results), with only a variable $X$ and no $Y$:

-   With the squared error $\ell(\theta; x) = (x - \theta)^2$, the minimiser is the **mean** of the population, $\theta(F) = \mathbb{E}_F[X]$. Setting the derivative $2\int (\theta - x)\, dF(x)$ to zero gives it.
-   With the absolute error $\ell(\theta; x) = |x - \theta|$, the minimiser is the **median** of $F$. Other losses give other quantiles.

So $\theta$ is not a parameter of an assumed model. It is a feature of $F$, and if we knew $F_0$ we would know $\theta_0$. Our uncertainty about $\theta_0$ is therefore uncertainty about $F_0$. Replacing $F$ by the empirical distribution $F_n$ of the data in (2.1) gives the classical estimate: the sample mean, the sample median, the maximum likelihood estimate. The Bayesian version of the same idea is to put a prior on $F$ and to look at the induced distribution of $\theta(F)$. This is what the rest of the theory does.

**Our parameter.** For classification we take the multinomial logistic model for the class probabilities, $$\pi_k(x; \theta) = \frac{\exp(x^\top \theta_k)}{\sum_{l=1}^K \exp(x^\top \theta_l)}, \qquad k = 1, \dots, K,$$ and the cross entropy loss $\ell(\theta; y, x) = -\log \pi_y(x; \theta)$. Then (2.1) reads $$\theta(F) = \arg\min_{\theta} \int -\log \pi_y(x; \theta)\, dF(y, x).$$ If the logistic model happens to be correct, $\theta_0$ is the usual parameter of the model. If it is not correct, $\theta_0$ is still well defined: it is the logistic classifier that fits the population best in the sense of this loss, and we do not have to defend the model. The classical estimate $\theta(F_n)$ is the usual maximum likelihood fit.

A technical remark. The softmax is unchanged if the same vector is added to every $\theta_k$, so the coefficients are only identified up to such a shift, and when we interpret coefficients we use contrasts against one class, $\beta_k = \theta_k - \theta_{\mathrm{BCC}}$.

## 2.3 The Dirichlet distribution

A Dirichlet distribution is a distribution over a vector of $J$ weights that are positive and add up to one, like the pieces of a stick of length one broken at random. Its parameter vector $a = (a_1, \dots, a_J)$ sets the average length of each piece and how stable the break is: large parameters give pieces close to their average, small parameters give a few big pieces and many tiny ones. With $a_0 = \sum_j a_j$ and $w \sim \mathrm{Dir}(a)$ (standard results):

$$\mathbb{E}[w_j] = \frac{a_j}{a_0}, \qquad \mathrm{Var}[w_j] = \frac{a_j (a_0 - a_j)}{a_0^2 (a_0 + 1)}. \tag{2.2}$$

-   **Aggregation.** Sums of some of the pieces are again Dirichlet, with the corresponding parameters added. A sum of pieces has a Beta distribution.
-   **Conjugacy with counts.** If the prior is $\mathrm{Dir}(a)$ and we observe multinomial counts $c = (c_1, \dots, c_J)$ with probabilities $w$, the posterior is $\mathrm{Dir}(a + c)$.
-   **Bayesian bootstrap.** $\mathrm{Dir}(1, \dots, 1)$ with $n$ ones gives random weights for $n$ observations. Reweighting the data with such weights is the Bayesian bootstrap of Rubin.

## 2.4 The Dirichlet process prior on the distribution

We need a prior on $F$, which is a whole distribution on the space of $(y, x)$. The Dirichlet process (Ferguson 1973; paper, Sec. 3.2) is the Dirichlet distribution extended to such spaces. We write $$F \sim \mathrm{DP}(\alpha, F_{AI}) \tag{2.3}$$ where $F_{AI}$ is the **base measure**, our guess of what $F$ looks like, and $\alpha > 0$ is the **concentration parameter**. The definition is through partitions: for every partition $A_1, \dots, A_r$ of the space, $$\big(F(A_1), \dots, F(A_r)\big) \sim \mathrm{Dir}\big(\alpha F_{AI}(A_1), \dots, \alpha F_{AI}(A_r)\big). \tag{2.4}$$ From (2.2) we get $\mathbb{E}[F(A)] = F_{AI}(A)$ and $\mathrm{Var}[F(A)] = F_{AI}(A)(1 - F_{AI}(A)) / (\alpha + 1)$. So $F_{AI}$ is the prior mean of $F$, and $\alpha$ controls how tightly $F$ is concentrated around it: it acts as a **prior sample size**, the prior is worth about $\alpha$ observations (paper, Sec. 3.2.2). Two limits are useful: $\alpha \to 0$ ignores the AI, and $\alpha \to \infty$ forces $F = F_{AI}$.

We use the Dirichlet process for three reasons. It is a prior on $F$ itself, so it needs no parametric model (in line with Section 2.2). It is conjugate to iid data (Section 2.6), so the posterior is available. And it makes the prior mean $F_{AI}$ something we can build from AI output (next section).

## 2.5 The AI base measure

**Plain idea.** The AI plays the role of the expert who tells us what the data look like before we see the labels. We write the base measure as a distribution of the features times a distribution of the label given the features (paper, Sec. 3.2.1): $$f_{AI}(y^*, x^*) = f_{AI}^X(x^*)\; f_{AI}^Y(y^* \mid x^*).$$

-   **Features.** $f_{AI}^X$ is uniform over the $N$ unlabelled patients, so each has mass $1/N$. Only their features are used, never their labels.
-   **Label given features.** $f_{AI}^Y(\cdot \mid x_j^*)$ is the probability vector $p_j = (p_{j1}, \dots, p_{jK})$ that the LLM gives for patient $j$, with $\sum_k p_{jk} = 1$.

The paper uses the AI in two ways in its examples: it samples one imaginary label $Y^*$ from the AI (galaxy example), or it keeps only the most likely class (skin disease example). **Our variant keeps the whole probability vector** (our extension). Every unlabelled patient appears $K$ times, once for each class, and the pair (patient $j$, class $k$) gets mass $m_{jk}$: $$F_{AI} = \sum_{j=1}^{N} \sum_{k=1}^{K} m_{jk}\, \delta_{(x_j^*, k)}, \qquad m_{jk} = \frac{p_{jk}}{N}, \tag{2.5}$$ where $\delta_z$ is a point mass at $z$. It is a proper probability distribution because $\sum_{j,k} m_{jk} = \sum_j \frac{1}{N} \sum_k p_{jk} = 1$. This is the exact discrete form of the paper's construction: sampling many imaginary labels from $p_j$ for each patient and averaging gives (2.5) in the limit. If we replace $p_j$ by a one hot vector on its most likely class we get the paper's skin disease version. Section 7.5 runs this version on the same splits and compares the two.

One condition is essential. The LLM must not use the labelled data, otherwise the data would be used twice, once to build the prior and once in the likelihood. The prompt we used contains only the definitions of the variables and general clinical knowledge about the diagnoses (Section 5).

## 2.6 The posterior of F: conjugacy

After observing $D_n$, the posterior is again a Dirichlet process (Ferguson 1973; paper, Sec. 3.2.2): $$F \mid D_n \sim \mathrm{DP}(\alpha + n, G_n), \qquad G_n = \frac{\alpha}{\alpha + n} F_{AI} + \frac{1}{\alpha + n} \sum_{i=1}^{n} \delta_{(Y_i, X_i)}. \tag{2.6}$$ **Plain idea.** The posterior is a mixture of what the AI believes, with weight $\alpha$, and the real patients, each with weight one. Seen as pseudo observations, we have $\alpha$ AI observations and $n$ real ones.

**Why (2.6) holds** (standard result, written out here). Take any partition $A_1, \dots, A_r$ of the space. The prior (2.4) gives $\mathrm{Dir}(\alpha F_{AI}(A_1), \dots, \alpha F_{AI}(A_r))$ for the probabilities of the cells. Under (A1) the $n$ labelled records are iid draws from $F$, so the counts $c_s$ of records in the cells follow a multinomial with these probabilities. By the conjugacy of Section 2.3 the posterior of the cell probabilities is $$\mathrm{Dir}\big(\alpha F_{AI}(A_1) + c_1, \dots, \alpha F_{AI}(A_r) + c_r\big) = \mathrm{Dir}\big((\alpha + n) G_n(A_1), \dots, (\alpha + n) G_n(A_r)\big),$$ because $(\alpha + n) G_n(A_s) = \alpha F_{AI}(A_s) + c_s$. This is the definition (2.4) of $\mathrm{DP}(\alpha + n, G_n)$ for every partition, so (2.6) follows.

**The weights.** Because $F_{AI}$ in (2.5) is discrete, and the labelled patients are distinct points, take the partition made of the $NK$ AI points, the $n$ labelled points and the rest of the space. The rest has mass zero. A posterior draw of $F$ is therefore a set of weights on these points: $$F = \sum_{i=1}^{n} w_i\, \delta_{(Y_i, X_i)} + \sum_{j=1}^{N}\sum_{k=1}^{K} w^*_{jk}\, \delta_{(x^*_j, k)}, \qquad
(w, w^*) \sim \mathrm{Dir}\big(\underbrace{1, \dots, 1}_{n},\ \alpha m_{11}, \dots, \alpha m_{NK}\big). \tag{2.7}$$ A labelled point has base mass zero, so its parameter is $0 + 1 = 1$, and an AI point has parameter $\alpha m_{jk} = \alpha p_{jk} / N$. Together the AI rows carry parameter $\alpha$ whatever $N$ is. Rows with $p_{jk} = 0$ get weight zero and are dropped. By aggregation (Section 2.3), the total weight on the AI rows is $\mathrm{Beta}(\alpha, n)$, with mean $\alpha / (\alpha + n)$. For the labelled sets of our experiment ($n = 120$) this gives the following.

| alpha | Expected share of total weight on the AI rows (%) |
|:------|--------------------------------------------------:|
| 1     |                                               0.8 |
| 10    |                                               7.7 |
| 31.6  |                                              20.8 |
| 100   |                                              45.5 |
| 178   |                                              59.7 |
| 562   |                                              82.4 |
| 1000  |                                              89.3 |

So $\alpha = 178$ means that, on average, about 60% of the weight is on the AI rows, and $\alpha = 1000$ means about 89%.

The prior (2.3) is the same formula with the labelled part removed: $w^* \sim \mathrm{Dir}(\alpha m_{jk})$ on the AI rows only.

## 2.7 From F to θ: the cross entropy gives a weighted logistic regression

Now we use the definition (2.1). A draw $F^{(t)}$ of the form (2.7) is a discrete distribution, so the integral is a sum: $$\int \ell(\theta; y, x)\, dF^{(t)} = -\sum_{i=1}^{n} w_i \log \pi_{Y_i}(X_i; \theta) \;-\; \sum_{j=1}^{N}\sum_{k=1}^{K} w^*_{jk} \log \pi_k(x^*_j; \theta).$$ A posterior draw of the parameter is the minimiser of this expression (paper, eq. 3.8): $$\theta^{(t)} = \arg\min_{\theta}\ \Big\{ -\sum_{i=1}^{n} w_i^{(t)} \log \pi_{Y_i}(X_i; \theta) - \sum_{j,k} w_{jk}^{*(t)} \log \pi_k(x^*_j; \theta) \Big\}. \tag{2.8}$$ This is a **weighted multinomial logistic regression**. The labelled patients enter with their true class and weight $w_i$. Each unlabelled patient enters $K$ times, once with each class as the outcome, with weight $w^*_{jk}$, which is larger when the LLM thinks class $k$ is likely. A **prior draw** is the same fit without the labelled rows, and it is what we call the prior of $\theta$ implied by the AI: it is never written in closed form, it is simulated. Because $\theta(\cdot)$ is a function of $F$, drawing $F$ from its prior (or posterior) and applying $\theta(\cdot)$ gives an exact draw from the implied prior (or posterior) of $\theta$ (our derivation: this is the definition of an image distribution).

**Implementation details** (our choices, not in the paper).

-   Rows with a negligible weight (below $10^{-8}$ of the largest) are left out of the fit for speed.
-   Numeric features (age, Fitzpatrick type, the two diameters) are standardised with the mean and standard deviation of the labelled and unlabelled patients of the split. The test patients never enter the standardisation.

**Behaviour of the prior** (from (2.2), our reasoning). Since $\mathbb{E}[w^*_{jk}] = m_{jk}$, the prior is centred on the AI's beliefs for every $\alpha$. The variance is $m_{jk}(1 - m_{jk})/(\alpha + 1)$, so for large $\alpha$ every draw is close to the fit on the soft AI labels, and for small $\alpha$ a few rows get almost all the weight and the draws are erratic. With $\alpha = 178$ spread over about 3000 rows the prior of $\theta$ is wide, as a prior worth 178 observations should be.

## 2.8 The posterior bootstrap

**Plain idea.** We cannot write the posterior of $\theta$ in closed form, but we can sample from it. For $t = 1, \dots, B$: draw weights as in (2.7), then fit the weighted regression (2.8). The $B$ fits are draws from the posterior of $\theta$ (paper, Algorithm 1). The draws are independent, so there is no Markov chain and no convergence problem. The paper needs a truncation size $m$ because its base measure can be continuous. Ours has only $NK$ points, so the simulation is exact.

From the draws we get everything we need.

-   **Credible intervals** for any coefficient or function of coefficients, from quantiles of the draws.
-   **Posterior predictive probabilities.** For a new patient with features $x$ (paper, eq. 5.1): $$\hat\pi_k(x) = \frac{1}{B}\sum_{t=1}^{B} \pi_k(x; \theta^{(t)}), \qquad \hat y(x) = \arg\max_k \hat\pi_k(x). \tag{2.9}$$

Setting $\alpha = 0$ removes the AI rows and gives the Bayesian bootstrap of the labelled data, which is our baseline.

# 3. Data

## 3.1 PAD-UFES-20

We use PAD-UFES-20 (Pacheco et al., 2020, *Data in Brief* 32:106221), a set of skin lesions from a free dermatology programme in Brazil, with clinical information collected at the visit. The file `data/metadata.csv` has one row per **image** (2298 rows, 26 columns). The outcome `diagnostic` has six nominal classes:

-   **BCC**, basal cell carcinoma, **SCC**, squamous cell carcinoma, and **MEL**, melanoma. These are cancers and all of them are proven by biopsy.
-   **ACK**, actinic keratosis, **SEK**, seborrheic keratosis, and **NEV**, nevus. These are benign or precancerous, and part of them were diagnosed by a dermatologist without a biopsy.

The features are age, sex, Fitzpatrick skin type, body region, the two diameters of the lesion, lifestyle and background variables (smoking, drinking, pesticide exposure, family origin, cancer history, water and sewage at home), and symptoms reported by the patient (itch, bleeding, pain, and whether the lesion grew, changed or is raised).

## 3.2 Cleaning (script `01_clean.R`)

1.  We drop the image name and the variable `biopsed`, because every cancer was biopsied, so it gives away the class.
2.  Images of the same lesion share all metadata, so we keep one row per lesion. The column `lesion_id` is not unique on its own (250 ids appear under more than one patient), so the lesion key is the pair (`patient_id`, `lesion_id`). This gives 1891 lesions from 1373 patients.
3.  **Complete cases.** The patient level variables are missing together for 728 lesions, only for ACK, NEV and SEK lesions that were not biopsied, so missingness depends on the class. Imputing would let a model recognise imputed rows as benign, which is leakage, so we keep the 1163 lesions (794 patients) with all variables present.
4.  **One lesion per patient, chosen at random** (seed 536), for the reason below. This leaves 794 rows.
5.  Spelling `BRASIL` is changed to `BRAZIL`, and origin levels with fewer than 10 patients are merged into `OTHER`.
6.  Categorical variables are one hot encoded with the most frequent level as the reference. The answer `UNK` (not known) in the symptom variables is kept as its own level, neither dropped nor imputed.

The final data have **794 patients and 50 features**, with the class counts of Table 1.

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

## 3.3 Why one lesion per patient

Several lesions can belong to the same patient, and we do not know how the diagnosis of one lesion is related to the diagnosis of another. They share the patient level variables and plausibly sun exposure, skin type and genetic background, so one condition could make another more or less likely. Keeping all lesions would cause three problems.

-   The records would not be independent, which breaks (A1). The posterior would treat dependent rows as independent evidence, and the credible intervals would be too narrow.
-   A split at lesion level could put one lesion of a patient in the training data and another in the test data, and the test accuracy would be too optimistic. We therefore split at patient level.
-   Modelling the dependence would need a hierarchical version of the method, which is outside the paper.

The cost is that we use 794 of the 1163 complete lesions, chosen at random. A different seed would give a slightly different dataset, and we did not repeat the study over different choices.

Two limits of the data. The results apply to patients with complete records, in which the benign classes are under represented (SEK has 20 patients and MEL 31). And `grew` and `changed` have many `UNK` answers, almost none for ACK (Table 3), which may reflect how the form was filled in and could carry information about the class. We kept them and did not check how much of the performance they explain.

# 4. Exploratory analysis (script `02_eda.R`)

The exploratory analysis is descriptive and uses only the cleaned data, without the LLM. Classes are very unbalanced: BCC has 56.5% of the patients and SEK 2.5% (Table 1, Figure 1).

![Figure 1. Number of patients per class.](results/eda/class_counts.png)

**Table 2. Numeric features by class, mean (standard deviation).**

| Variable, mean (sd) | BCC | ACK | SCC | NEV | MEL | SEK | All |
|:---|---:|---:|---:|---:|---:|---:|---:|
| age (years) | 62.3 (13.6) | 63.9 (11.6) | 69.0 (13.1) | 39.5 (17.8) | 59.3 (11.6) | 69.0 (15.1) | 62.2 (14.8) |
| Fitzpatrick type | 2.2 (0.7) | 2.4 (0.7) | 2.2 (0.7) | 2.6 (0.9) | 2.3 (0.7) | 2.7 (1.3) | 2.3 (0.8) |
| diameter_1 (mm) | 11.4 (8.2) | 10.3 (6.3) | 13.2 (10.0) | 11.0 (14.9) | 16.0 (8.5) | 9.5 (5.3) | 11.6 (8.7) |
| diameter_2 (mm) | 8.5 (6.2) | 8.0 (5.2) | 9.9 (5.5) | 6.8 (6.7) | 12.2 (7.5) | 7.0 (4.3) | 8.6 (6.0) |

**Table 3. Share of patients with selected answers, by class (%).**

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

The main findings are the following.

-   **Age separates NEV from the others.** Patients with a nevus are much younger (mean 39.5 years) than all other classes (59 to 69 years). SCC and SEK have the oldest patients (Table 2, Figure 2).
-   **Body region is very informative.** NEV and MEL are mostly on the back (39.1% and 29.0%, against 8.5% for BCC), BCC is common on the nose (17.1%, while NEV, MEL and SEK never appear there), and ACK is on the forearm (29.9%) and the hand (10.9%).
-   **Symptoms separate benign from malignant lesions.** Itching is reported by 73% to 78% of ACK, BCC and SCC patients but only 11% to 25% of the others. Bleeding is reported by 51.9% of BCC patients and none of the NEV or MEL patients. Elevation is absent in 63.0% of NEV and 67.7% of MEL against 13.8% of BCC.
-   **Growth and change.** ACK lesions rarely grew (73.7% answer no) or changed (94.2% answer no), while 58.1% of MEL lesions changed.
-   **Diameters** are strongly correlated (Spearman 0.89), and MEL lesions are the largest (mean 16.0 and 12.2 mm).
-   **Patient background variables** (cancer history, water and sewage, origin of the mother, drinking, sex) show no clear relation with the class (Figure 4).

![Figure 2. Numeric features by class.](results/eda/numeric_by_class.png)

![Figure 3. Lesion features by class.](results/eda/lesion_features_by_class.png)

![Figure 4. Patient features by class.](results/eda/patient_features_by_class.png)

Age, region, the symptoms, `grew`, `changed` and the diameters carry the signal in this description, and we expect the same in the models below. This is also what a dermatologist would expect.

# 5. The AI prior (script `03_llm_prior.R`)

**Model and prompt.** We use `claude-haiku-5-5` through the Anthropic API, called **once per patient** for all 794 patients. The answers are stored, so every split reads the same probabilities. The prompt follows the structure of the paper's Appendix A.1: a fixed system message explains each feature, gives a clinical profile of each of the six diagnoses from general medical knowledge and describes how to reason, and the case is a list of `feature: value` pairs. The model gives a probability for each class after an `!ANSWER!` marker. The prompt contains **nothing learned from the relationship between features and diagnoses in our data**, and it was fixed before the full run, so that the prior is a prior. The true labels were used only afterwards to describe its quality. The exact prompt is in `data/llm_classification/llm_prompt.txt`.

**Result of the run** (25 November 2026). All 794 answers were valid, at a total cost of about 0.36 US dollars. They are in `data/llm_classification/llm_probs.csv`.

**Quality of the prior** (descriptive, true labels used only for evaluation).

-   The most likely class is correct for 41.1% of the patients, below the 56.5% of always predicting BCC. By design, the LLM was not told the class frequencies.
-   The average probability given to the true class is 0.29, well above the 0.167 of a uniform guess, so the prior is informative.
-   The errors are systematic: BCC is often called SCC (139 patients) or MEL (57), ACK is called SCC (38) or SEK (22), and NEV sometimes MEL (15). MEL is recognised well (21 of 31).

So the AI is informative but biased towards SCC and MEL and away from BCC. This is the situation for which the tuning of $\alpha$ was designed: a moderate $\alpha$ should help, and a large one should pull predictions towards the biases of the LLM.

# 6. Experimental design (script `04_posterior_bootstrap.R`)

The experiment is the analogue of Figure 1 of the paper.

**Splits.** We make 10 random splits of the 794 patients, at patient level and **stratified by class**, so that the rare classes appear in every labelled set. Each split has

-   15% **labelled** patients, $n = 120$ (BCC 67, ACK 21, SCC 17, NEV 7, MEL 5, SEK 3),
-   65% **unlabelled** patients, $N = 516$, whose labels are hidden and whose LLM probabilities build $F_{AI}$,
-   20% **test** patients, 158, used only to measure performance.

The splits are the same for every $\alpha$, so differences between values of $\alpha$ are paired within each split.

**Model.** For each split and each $\alpha$ we run the posterior bootstrap of Section 2.8 with $B = 200$ draws of the weighted regression (2.8) and predict the test patients with (2.9). The grid for $\alpha$ is $0$ and 17 values from $0.1$ to $1000$ on a log scale, so $10 \times 18 = 180$ fits of 200 draws.

**Metrics.** Since BCC is 57% of the patients, accuracy mostly rewards predicting BCC (always saying BCC gives 0.570). The main metric is therefore the **macro F1**: the F1 score $2PR/(P+R)$ of each class (precision $P$, recall $R$), averaged with equal weight over classes. We also report macro recall, macro precision, accuracy, per class F1, and the **log loss**, the average of $-\log \hat\pi_{y}(x)$ for the true class, from the predictive probabilities (2.9).

**References on the same splits.**

-   *Always predict BCC.*
-   *LLM most likely class*: the argmax of the LLM probabilities, with no model.
-   *Fit on AI probabilities only*: a logistic regression on the soft AI rows alone (the limit $\alpha \to \infty$).
-   *Fit on labelled patients only*: an ordinary fit with equal weights, close to $\alpha = 0$ but a single fit and not an average of bootstrap draws.

# 7. Results of the experiment

## 7.1 Comparison with the references

**Table 4. References, mean over the 10 splits.**

| Reference | Macro F1 (sd) | Macro recall | Macro precision | Accuracy (sd) | Log loss |
|:---|---:|---:|---:|---:|---:|
| Always predict BCC | 0.121 (0.000) | 0.167 | 0.095 | 0.570 (0.000) | not defined |
| LLM most likely class | 0.340 (0.038) | 0.421 | 0.374 | 0.397 (0.036) | 1.483 |
| Fit on AI probabilities only | 0.360 (0.046) | 0.440 | 0.394 | 0.420 (0.039) | 1.446 |
| Fit on labelled patients only | 0.343 (0.034) | 0.343 | 0.368 | 0.553 (0.038) | 5.109 |

The fit on labelled patients only has a macro F1 of 0.343, about the same as the LLM argmax (0.340) and a little below the fit on AI probabilities only (0.360). Its log loss of 5.1 shows that it is overconfident. Our reading, which we did not test, is that with 120 patients and 50 features the model nearly separates the training data and gives extreme probabilities. The LLM argmax and the AI fit have good recall, because they predict the rare classes, but low accuracy, because they under predict BCC.

## 7.2 Performance against alpha

**Table 5. Posterior bootstrap with the AI prior, mean over the 10 splits (standard deviation over splits).**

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

![Figure 5. Test macro F1 against alpha, mean and one standard deviation over 10 splits. The horizontal lines are the references of Table 4.](results/posterior_bootstrap/fig_macro_f1_vs_alpha.png)

![Figure 6. Macro recall, macro precision and accuracy against alpha.](results/posterior_bootstrap/fig_metrics_vs_alpha.png)

What we see:

-   **Small alpha does nothing.** Up to $\alpha \approx 3$ the AI rows carry less than 3% of the weight, and macro F1 stays at the level of $\alpha = 0$ (0.342 to 0.346). The log loss already falls from 3.21 to 1.66.
-   **Moderate and large alpha help.** Macro F1 is highest at $\alpha = 178$, with 0.418 against 0.342 at $\alpha = 0$, a gain of 0.075. This is higher than the fit on labelled patients only (0.343) and the fit on AI probabilities only (0.360), so combining the two is better than either alone.
-   **Recall drives the gain.** Macro recall rises from 0.340 to 0.448 and macro precision from 0.369 to 0.414: the AI makes the classifier willing to predict the rare classes.
-   **Too much alpha hurts accuracy.** Accuracy peaks at 0.594 for $\alpha = 100$ (always predicting BCC gives 0.570) and drops to 0.492 at $\alpha = 1000$, where about 89% of the weight is on the AI rows and the classifier inherits its tendency to under predict BCC. At $\alpha = 0$ the accuracy of 0.557 is below the majority baseline.
-   **Log loss** falls from 3.21 at $\alpha = 0$ to 1.17 at $\alpha = 100$ and then rises slowly, so the predicted probabilities are much better calibrated.

## 7.3 Paired comparison with alpha = 0

Because the splits are the same, we compare each $\alpha$ with $\alpha = 0$ within each split.

**Table 6. Difference in test macro F1 to** $\alpha = 0$, mean (standard deviation) over 10 splits.

| alpha | Macro F1 minus alpha = 0 (sd) | Splits better | Paired t test p | Log loss difference |
|:---|---:|---:|---:|---:|
| 1 | +0.000 (0.017) | 6 of 10 | 0.960 | -1.07 |
| 3.16 | +0.003 (0.030) | 5 of 10 | 0.748 | -1.54 |
| 10 | +0.034 (0.028) | 8 of 10 | 0.004 | -1.85 |
| 31.6 | +0.052 (0.038) | 9 of 10 | 0.002 | -1.99 |
| 100 | +0.067 (0.059) | 10 of 10 | 0.006 | -2.04 |
| 178 | +0.075 (0.041) | 10 of 10 | \< 0.001 | -2.03 |
| 316 | +0.072 (0.048) | 10 of 10 | \< 0.001 | -1.99 |
| 562 | +0.068 (0.060) | 9 of 10 | 0.006 | -1.94 |
| 1000 | +0.053 (0.052) | 9 of 10 | 0.011 | -1.89 |

For $\alpha$ from 100 to 316, the AI prior is better than $\alpha = 0$ in all 10 splits, with an average gain of 0.067 to 0.075 in macro F1. Below $\alpha = 3$ there is no difference. The p values are from paired t tests over 10 splits. They are a rough guide only, because the splits come from the same 794 patients and we looked at 9 values of $\alpha$. The count of splits (10 of 10) is more convincing.

**Table 7. Best alpha in each split.**

| Split | Best alpha | Macro F1 at best alpha | Macro F1 at alpha = 0 |
|:------|-----------:|-----------------------:|----------------------:|
| 1     |        316 |                  0.415 |                 0.321 |
| 2     |        562 |                  0.546 |                 0.390 |
| 3     |        178 |                  0.358 |                 0.341 |
| 4     |       5.62 |                  0.424 |                 0.351 |
| 5     |       31.6 |                  0.438 |                 0.400 |
| 6     |        100 |                  0.350 |                 0.301 |
| 7     |        178 |                  0.481 |                 0.372 |
| 8     |        100 |                  0.509 |                 0.350 |
| 9     |        562 |                  0.413 |                 0.277 |
| 10    |        562 |                  0.446 |                 0.321 |

The best $\alpha$ differs a lot between splits, from 5.6 to 562, with a median of 178. The curve of one split is noisy because the test set has only 158 patients, 4 to 9 in the smallest classes. The mean curve (Figure 5) is smoother and suggests a broad optimum between about 100 and 560.

## 7.4 Per class results

**Table 8. Test F1 per class, mean over the 10 splits.**

| alpha |   BCC |   ACK |   SCC |   NEV |   MEL |   SEK |
|:------|------:|------:|------:|------:|------:|------:|
| 0     | 0.713 | 0.487 | 0.216 | 0.432 | 0.154 | 0.054 |
| 10    | 0.729 | 0.505 | 0.206 | 0.436 | 0.269 | 0.115 |
| 100   | 0.750 | 0.546 | 0.280 | 0.498 | 0.323 | 0.058 |
| 178   | 0.739 | 0.563 | 0.295 | 0.499 | 0.323 | 0.087 |
| 1000  | 0.633 | 0.549 | 0.307 | 0.490 | 0.262 | 0.131 |

-   **BCC** and **ACK** are handled best (F1 0.74 and 0.56 at $\alpha = 178$). BCC improves up to $\alpha = 100$ and falls to 0.633 at $\alpha = 1000$.
-   **MEL** goes from 0.154 to 0.323 and **SCC** from 0.216 to 0.295. The LLM has useful knowledge about these classes, and they gain the most.
-   **NEV** improves from 0.432 to 0.499.
-   **SEK** stays very low (0.05 to 0.13): with 3 labelled and 4 test patients per split the class cannot be learned, and the LLM does not recognise it either.

## 7.5 Full LLM probabilities against the most likely class (scripts `04b_argmax.R`, `06_compare_argmax.R`)

In the paper's skin disease example the AI enters through its most likely class only (Sec. 5.1). We use the whole probability vector instead (Section 2.5). To see whether this choice matters, we ran the experiment of Section 6 a second time with $p_j$ replaced by a one hot vector on the most likely class (ties broken at random), with the same splits, $\alpha$ grid, $B = 200$ and model. Each unlabelled patient then gives one row with Dirichlet parameter $\alpha / N$ instead of $K$ rows with parameters $\alpha\, p_{jk} / N$. Everything else is unchanged, so the two versions are compared within each split.

**Table 9. Full probabilities against the most likely class, mean over the 10 splits.** "Splits better" counts the splits where the full probabilities win (higher macro F1, lower log loss). The p value is a paired t test on the difference in macro F1.

| alpha | Macro F1, probabilities | Macro F1, most likely class | Splits better (F1) | Paired t test p | Accuracy, probabilities | Accuracy, most likely class | Log loss, probabilities | Log loss, most likely class | Splits better (log loss) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.343 | 0.343 | 6 of 10 | 0.924 | 0.560 | 0.559 | 2.137 | 2.331 | 9 of 10 |
| 10 | 0.377 | 0.389 | 4 of 10 | 0.341 | 0.572 | 0.575 | 1.351 | 1.632 | 10 of 10 |
| 31.6 | 0.394 | 0.396 | 7 of 10 | 0.852 | 0.584 | 0.556 | 1.212 | 1.544 | 10 of 10 |
| 100 | 0.409 | 0.403 | 6 of 10 | 0.637 | 0.594 | 0.530 | 1.166 | 1.650 | 10 of 10 |
| 178 | 0.418 | 0.396 | 7 of 10 | 0.149 | 0.582 | 0.505 | 1.177 | 1.760 | 10 of 10 |
| 316 | 0.415 | 0.393 | 8 of 10 | 0.110 | 0.558 | 0.488 | 1.215 | 1.944 | 10 of 10 |
| 562 | 0.411 | 0.387 | 8 of 10 | 0.048 | 0.532 | 0.464 | 1.264 | 2.193 | 10 of 10 |
| 1000 | 0.395 | 0.384 | 8 of 10 | 0.239 | 0.492 | 0.449 | 1.315 | 2.523 | 10 of 10 |

![Figure 7. Test macro F1 (left) and log loss (right) against alpha for the full LLM probabilities and for the most likely class only, mean over 10 splits. The dashed line is alpha = 0.](results/compare_argmax/fig_compare_argmax.png)

What we see:

-   **Both versions help.** With either version the macro F1 rises above $\alpha = 0$ from about $\alpha = 5$, so the gain of Section 7.2 does not depend on keeping the whole probability vector.
-   **Macro F1: a small advantage for the full probabilities at large alpha.** For $\alpha$ between 3 and 30 the most likely class is slightly better (0.389 against 0.377 at $\alpha = 10$). From $\alpha = 100$ on the full probabilities are better, and the best value is 0.418 ($\alpha = 178$) against 0.403 ($\alpha = 100$). The full probabilities win in 7 or 8 of the 10 splits for $\alpha \geq 178$, but the paired p values are between 0.05 and 0.25 (0.048 at $\alpha = 562$), so in macro F1 this is a tendency rather than a clear result.
-   **Log loss: a clear advantage for the full probabilities.** The log loss is lower with the full probabilities in all 10 splits for every $\alpha$ from 1.78 on, with a minimum of 1.17 against 1.54. With the most likely class the log loss rises quickly for large $\alpha$ (2.52 at $\alpha = 1000$). A hard label treats an uncertain LLM answer as certain, so the posterior becomes overconfident as the AI gets more weight.
-   **Accuracy and BCC.** At $\alpha = 178$ the accuracy is 0.582 with the full probabilities and 0.505 with the most likely class. Most of the difference is in BCC (F1 0.739 against 0.654). In both versions the AI rows under represent BCC (21% of the probability mass, 26% of the hard labels, against 57% of the patients), but with hard labels every such row counts as certain, and at large $\alpha$ this pushes the predictions away from BCC more strongly. MEL is also better with the full probabilities (0.323 against 0.296), while NEV, SCC and SEK are about the same.

Our reading is that the most likely class throws away the LLM's own uncertainty: a patient with probabilities 0.5 and 0.4 counts as fully one class, exactly as a patient with 0.95. Keeping the vector lets uncertain answers contribute little and confident ones a lot, which matters most when the AI gets a large weight. This interpretation is ours and was not tested separately.

# 8. Inference on the coefficients (script `05_inference.R`)

The experiment above is about prediction. We now look at what the posterior says about the coefficients. Because every split has its own posterior, we study **one split** (split 1) with $\alpha = 178$, the value with the best mean macro F1. We use the $B = 200$ posterior draws of that fit and compare them with $1000$ draws from the prior (Section 2.7) and with the posterior at $\alpha = 0$ (labelled patients only).

**What is estimated.** Each draw is a multinomial logistic regression. We report contrasts against BCC, the most common class, $\beta_{kj} = \theta_{kj} - \theta_{\mathrm{BCC},j}$, the change in the log odds of class $k$ against BCC when feature $j$ increases by one unit (one standard deviation for the standardised numeric features, 0 to 1 for the binary ones). The odds ratio is $\exp(\beta_{kj})$. These are summaries of $\theta(F)$, the best logistic approximation in this population, and they describe associations, not causes.

## 8.1 Prior, posterior and the labelled data only

**Table 10. Distribution of the 250 contrasts (50 features, 5 classes against BCC), split 1.**

| Distribution | Coefficients with 95% interval excluding 0 (of 250) | Median sd | Median abs(mean) |
|:---|---:|---:|---:|
| Prior, alpha = 178 | 6 | 2.08 | 0.29 |
| Posterior, alpha = 178 | 17 | 1.56 | 0.78 |
| Posterior, alpha = 0 | 175 | 0.82 | 2.33 |

These numbers need a careful reading.

-   The **prior** is wide: the median standard deviation of a coefficient is 2.08 and only 6 of 250 intervals exclude 0.
-   The **posterior at** $\alpha = 178$ is narrower (median standard deviation 1.56) and 17 intervals exclude 0: the labelled patients moved the AI's beliefs, but not far.
-   The **posterior at** $\alpha = 0$ has much larger coefficients (median absolute value 2.33, against 0.78) and narrow intervals, so 175 of 250 intervals exclude 0.

The last point is an artefact and not evidence. This is our reading and we did not test it. With 120 labelled patients, 50 features and 6 classes (the split has only 3 SEK and 5 MEL patients), the labelled data are almost perfectly separable, so the fitted coefficients become very large, and the Bayesian bootstrap weights do not change this much. The AI prior acts as a regulariser that pulls the coefficients towards reasonable values. This matches the log loss of Tables 4 and 5 (3.2 at $\alpha = 0$, 1.2 at $\alpha = 178$). We did not check the frequentist coverage of these intervals, and we did not apply the calibration method of the paper (Sec. 4.1.1).

## 8.2 Which features matter

We rank each feature by the largest value of $|{\rm posterior\ mean} / {\rm posterior\ sd}|$ over the five contrasts.

**Table 11. The ten features with the strongest posterior evidence at** $\alpha = 178$, split 1.

| Feature | Strongest contrast | Posterior mean | Largest abs(mean/sd) | Contrasts with 95% interval excluding 0 | Same at alpha = 0 |
|:---|:---|---:|---:|---:|---:|
| elevation_False | ACK vs BCC | 2.25 | 3.64 | 2 | 9.61 |
| age | NEV vs BCC | -1.35 | 3.09 | 1 | 10.94 |
| region_HAND | SCC vs BCC | 4.33 | 2.80 | 2 | 5.83 |
| region_ABDOMEN | NEV vs BCC | 6.51 | 2.79 | 1 | 5.28 |
| region_BACK | NEV vs BCC | 3.17 | 2.52 | 3 | 4.56 |
| grew_False | ACK vs BCC | 1.96 | 2.51 | 1 | 7.93 |
| region_FOOT | SCC vs BCC | 4.74 | 2.42 | 3 | 4.27 |
| changed_True | MEL vs BCC | 2.19 | 2.38 | 1 | 6.18 |
| region_FOREARM | ACK vs BCC | 2.11 | 2.33 | 1 | 5.54 |
| region_CHEST | SCC vs BCC | -1.91 | 1.88 | 0 | 5.25 |

The evidence is moderate even for the top features (largest ratio 3.6). The strongest are the variables found in the exploratory analysis: elevation (ACK against BCC), age (NEV against BCC), body region (hand and foot for SCC, abdomen and back for NEV, forearm for ACK), and whether the lesion grew or changed. At $\alpha = 0$ the same ratios are roughly 2 to 3.5 times larger (last column), which again shows the instability of the labelled only fit.

**Table 12. Selected effects, split 1. Log odds against BCC, with 95% credible intervals, and the odds ratio.**

| Feature and contrast | Posterior, alpha = 178: mean (95% interval) | Odds ratio (95% interval) | Posterior, alpha = 0: mean (95% interval) | Prior: mean (sd) |
|:---|---:|---:|---:|---:|
| age, NEV vs BCC | -1.35 (-2.18, -0.61) | 0.26 (0.11, 0.55) | -3.32 (-3.82, -2.68) | -1.33 (0.60) |
| elevation_False, ACK vs BCC | 2.25 (1.09, 3.62) | 9.49 (2.96, 37.2) | 6.39 (5.02, 7.80) | 2.82 (0.95) |
| grew_False, ACK vs BCC | 1.96 (0.38, 3.50) | 7.12 (1.47, 33.1) | 9.70 (6.90, 11.60) | 0.63 (1.04) |
| changed_True, MEL vs BCC | 2.19 (0.50, 4.26) | 8.94 (1.65, 70.7) | 5.03 (3.06, 6.36) | 1.23 (1.29) |
| region_BACK, NEV vs BCC | 3.17 (0.85, 5.97) | 23.9 (2.34, 391.0) | 3.60 (1.98, 4.78) | 3.42 (1.71) |
| region_HAND, SCC vs BCC | 4.33 (1.44, 7.54) | 75.7 (4.20, 1876.5) | 12.99 (8.33, 17.56) | 2.99 (1.97) |
| region_FOREARM, ACK vs BCC | 2.11 (0.42, 3.97) | 8.22 (1.52, 52.7) | 8.42 (5.12, 10.78) | 1.83 (1.33) |

![Figure 8. Posterior means and 95% credible intervals of the contrasts against BCC for the eight most important features, split 1: AI prior with alpha = 178 (blue) against alpha = 0 (orange).](results/inference/split_01_alpha_178/fig_forest_top.png)

Figure 8 shows the intervals only for the eight most important features, the first eight rows of Table 11. The intervals for all 50 features are in `results/inference/split_01_alpha_178/coef_summary.csv`.

Reading the effects (the numbers are in Table 12):

-   **Age and NEV.** One standard deviation more in age (14.8 years) multiplies the odds of NEV against BCC by 0.26 (95% interval 0.11 to 0.55), in line with nevi occurring in young patients. The prior mean ($-1.33$) and the posterior mean ($-1.35$) are almost the same, so the LLM already knew this and the labelled data confirm it. The labelled only estimate ($-3.32$) is much larger.
-   **ACK.** A lesion that is not raised has odds of ACK against BCC about 9.5 times larger (interval 3.0 to 37.2), and a lesion that did not grow about 7.1 times larger (1.5 to 33.1). For `grew` the prior mean (0.63) is far from the posterior (1.96): the AI did not expect this, and the labelled data moved the belief towards Table 3 (73.7% of ACK lesions did not grow, against 14.0% of BCC).
-   **MEL.** A lesion that changed has odds of MEL against BCC about 8.9 times larger (1.6 to 70.7), in line with 58.1% of MEL lesions that changed.
-   **Region.** The back for NEV (odds ratio 23.9 against BCC), the hand for SCC (75.7) and the forearm for ACK (8.2) agree with Table 3. The intervals are very wide (for the hand, 4.2 to 1877), because these regions have few patients in one labelled set.

![Figure 9. Prior (dashed), posterior at alpha = 0 (orange) and posterior at alpha = 178 (blue) for the coefficient of age, against BCC, split 1.](results/inference/split_01_alpha_178/fig_density_age.png)

Figure 9 shows the effect of the AI prior on one coefficient. For SCC against BCC, the labelled data alone suggest a large positive effect of age (mean 2.85), while the posterior with the AI prior stays near 0.25, close to the prior. In the NEV panel the posterior also stays close to the prior, and the labelled only fit is far away. Plots for the other features are in `results/inference/split_01_alpha_178/`.

**Cautions.** This is one split, with 120 labelled patients and one random lesion per patient. The intervals use 200 draws, so their ends are noisy. The posterior at $\alpha = 178$ is a compromise with an AI that we know is biased (Section 5), and we did not correct for the many coefficients examined.

# 9. Discussion and conclusion

**Main findings.**

1.  With 15% of the patients labelled, the AI prior raises the test macro F1 from 0.342 ($\alpha = 0$) to 0.418 ($\alpha = 178$), better than the labelled only fit (0.343) and the AI only fit (0.360), in all 10 splits for $\alpha$ between 100 and 316.
2.  The log loss drops from 3.2 to 1.2, so the predicted probabilities improve, not only the labels.
3.  Accuracy improves only a little (0.557 to 0.594 at the best value) and is not far from always predicting BCC (0.570), so the macro F1 tells the story better.
4.  The AI helps most for the rare classes MEL and SCC, and does not rescue SEK.
5.  Too much weight is harmful. At $\alpha = 1000$ accuracy falls to 0.492, because the posterior inherits the LLM's bias against BCC. This is what the theory of the paper predicts (Theorem 1), and it is the reason to tune $\alpha$.
6.  For the coefficients, the labelled only posterior is extreme and overconfident. The AI prior stabilises it, and the posterior at $\alpha = 178$ agrees with the exploratory analysis and with clinical expectations (age for NEV, elevation and growth for ACK, change for MEL), with wide intervals.
7.  Keeping the whole LLM probability vector is better than keeping only its most likely class, as the paper does: the best macro F1 is a little higher (0.418 against 0.403, a tendency across splits) and the log loss is clearly lower at every alpha (Section 7.5).

**Limitations.**

-   **Alpha is chosen on the test sets.** Following Figure 1 of the paper, we pick the best $\alpha$ by test performance, so the reported gain at the best value is optimistic. The broad plateau between 100 and 560 and the paired results make a real gain plausible, but a clean evaluation would choose $\alpha$ on the labelled data (cross validation, or the calibration of the paper, Sec. 4.1) and report test performance at that value.
-   **Small data.** Each split has 120 labelled and 158 test patients, with 3 to 7 labelled patients in the three smallest classes, and the standard deviations between splits are large (0.04 to 0.07 in macro F1).
-   **One lesion per patient, complete cases only.** The results apply to patients with complete records, the random choice of lesion is a source of variation that we did not study, and the `UNK` answers may carry information about the class (Section 3.3).
-   **One LLM, one prompt.** We did not compare prompts or models. The prompt was fixed in advance and not tuned, which keeps the prior honest but may leave performance on the table.
-   **Inference from one split,** with intervals that were not calibrated for coverage.

**Conclusion.** The AI prior of O'Hagan & Ročková works in this multiclass problem in the way the theory suggests. A moderately informative but biased LLM gives a clear improvement when its weight is between the number of labelled patients and a few times that number ($\alpha$ from about 100 to 500 with $n = 120$), and it does harm when its weight is too large. Using the full probability vector of the LLM through $N \times K$ weighted rows is a simple way to put the AI into the posterior bootstrap without sampling imaginary labels.

# 10. Reproducibility

Run from the project root, with the R project open (`DSC536_Project.Rproj`, renv active), in this order.

| Step | Script | Input | Output |
|:---|:---|:---|:---|
| 1 | `classification/01_clean.R` | `data/metadata.csv` | `data/pad_clean.csv` |
| 2 | `classification/02_eda.R` | `data/pad_clean.csv` | `classification/results/eda/` |
| 3 | `classification/03_llm_prior.R` | `data/pad_clean.csv`, `data/metadata.csv`, API key in `~/.Renviron` | `data/llm_classification/` |
| 4 | `classification/04_posterior_bootstrap.R` | `data/pad_clean.csv`, `llm_probs.csv` | `classification/results/posterior_bootstrap/` |
| 5 | `classification/05_inference.R` | the output of step 4 | `classification/results/inference/` |
| 6 | `classification/04b_argmax.R` | as step 4 | `classification/results/posterior_bootstrap_argmax/` |
| 7 | `classification/06_compare_argmax.R` | `results_raw.csv` of steps 4 and 6 | `classification/results/compare_argmax/` |

-   The LLM answers in `data/llm_classification/llm_responses.rds` are stored and must be kept, because repeating step 3 costs money and may give different answers.
-   The folders `results/posterior_bootstrap/draws/` and `results/posterior_bootstrap_argmax/draws/`, the file `prior_draws.rds` and the `progress.log` files are not tracked by git because they are large and can be recomputed. All seeds are fixed. Step 4 takes about 16 minutes of computing time summed over the 180 fits, shared over the cores, and it skips fits that already exist, so it can be restarted. Step 5 needs step 4 first. Step 6 runs step 4 with the most likely class only, without changing `04_posterior_bootstrap.R`, and takes about as long. Step 7 needs steps 4 and 6 and takes a few seconds.
-   Step 5 also writes `fig_forest_top.png` (Figure 8), which shows the eight features at the top of `important_predictors.csv` (change the number with `INF_TOP`), and `inference_report.md`, a short summary of the run with the table of those features.

# References

-   O'Hagan, A. and Ročková, V. (2025). AI-Powered Bayesian Inference. arXiv:2502.19231.
-   Pacheco, A. G. C. et al. (2020). PAD-UFES-20: a skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief* 32:106221.
-   Ferguson, T. S. (1973). A Bayesian analysis of some nonparametric problems. *Annals of Statistics* 1(2):209 to 230.
-   Rubin, D. B. (1981). The Bayesian bootstrap. *Annals of Statistics* 9(1):130 to 134.
