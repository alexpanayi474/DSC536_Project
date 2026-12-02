# DSC536 Project – AI-Powered Bayesian Inference

Group project on O'Hagan & Ročková (2025), *AI-Powered Bayesian Inference*
([arXiv:2502.19231](https://arxiv.org/abs/2502.19231)): using LLM predictions to build a Bayesian prior.

Dataset: `campus_ai_pulse_2026.csv` (1200 students; AI use, study habits, CGPA, critical-thinking score).
It is a **synthetic** dataset by Muhammad Aamir,
[Campus AI Pulse 2026 on Kaggle](https://www.kaggle.com/datasets/aamir28/student-ai-usage-and-academic-performance-2026),
licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); it is redistributed
here under the same licence, for non-commercial coursework.

## Folder structure

```
data/
  campus_ai_pulse_2026.csv      raw dataset
  llm/                          LLM (Groq, gpt-oss-120b) answers for the regression
    llm_split_v3.rds            labelled / AI split (student_ids, seed 30175; recreated by the script if missing)
    llm_probs_v3.rds            LLM probabilities over value ranges, one row per AI student (used)
    llm_responses_v3.rds        raw LLM answers behind llm_probs_v3.rds
regression/                     linear-regression half (critical thinking, CGPA ~ AI hours + 8 predictors; check with AI hours only)
  regression_ai_prior.R         THE regression analysis, in one script: data checks, split, LLM prompt and
                                request code (switched off, the stored answers are used), quality of the LLM
                                answers, AI prior with the posterior bootstrap (paper Alg. 1) over a grid of
                                alpha, alpha chosen by bootstrap coverage calibration, 100 random splits,
                                Theorem 1 and truth checks, report figures and slide figures
  output_final/                 its tables and figures (used in the report); slides/ holds the slide figures
classification/                 multiclass half (PAD-UFES-20 skin lesions, 6 diagnoses)
  01_clean.R                    cleaning: one row per lesion, complete cases, one lesion per patient
  02_eda.R, 02_eda.Rmd          exploratory analysis (the Rmd is the Markdown version)
  03_llm_prior.R                asks the LLM (Claude Haiku) for class probabilities, one patient per call
  04_posterior_bootstrap.R      AI prior, posterior bootstrap, 10 splits, run with the full LLM probabilities
                                and with the most likely LLM class only (the paper's version), then the
                                comparison of both versions with all baselines
  05_inference.R                posterior of the logistic regression coefficients for one split
  06_report.md                  write-up of the classification part
  results/                      tables and figures
report/                         final report and slides
```

## How to run (classification)

The dataset is PAD-UFES-20 (Pacheco et al., 2020, Mendeley Data, doi:10.17632/zr7vgbcyr2.1); only the
metadata file is used (`data/metadata.csv`), not the images. From the project root:

```r
source("classification/01_clean.R")               # writes data/pad_clean.csv
source("classification/02_eda.R")                 # or knit classification/02_eda.Rmd
source("classification/04_posterior_bootstrap.R") # ~30 min, both versions; writes classification/results/
                                                  # posterior_bootstrap/, posterior_bootstrap_argmax/, compare/
source("classification/05_inference.R")           # needs step 4
```

`classification/03_llm_prior.R` calls the Anthropic API and is only needed to regenerate
`data/llm_classification/`. It needs `ANTHROPIC_API_KEY` in `~/.Renviron` and `renv::install("httr2")`.

## How to run (regression)

Open `DSC536_Project.Rproj` (activates renv), then from the project root:

```r
source("regression/regression_ai_prior.R")     # about 25 minutes, offline, writes regression/output_final/
```

It reads the dataset and the stored LLM answers (`data/llm/llm_probs_v3.rds`); the split
(`data/llm/llm_split_v3.rds`) is recreated from the seed if it is missing. The LLM request code is in the
same script and only runs with `RUN_LLM <- TRUE`: it needs `GROQ_API_KEY` in `~/.Renviron` (never in the
code) and `renv::install("httr")`, costs money, and saves every answer, so a stopped run resumes.
Quick test: `Sys.setenv(N_REP = "2", B_PB = "50", B_CAL = "50")` before `source()`.
