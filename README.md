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
  llm/                          LLM (Groq, gpt-oss-20b) outputs
    llm_split_v2.rds            known / AI split (student_ids, seed 30175)
    llm_responses_v2.rds        raw LLM answers
    llm_probs_v2.rds            LLM probability distributions per student
    data_ai_complete_v2.rds     AI rows with LLM-sampled labels
    data_known_v2.rds           known (labelled) rows
    risposte_groq_oss20b.rds    old responses from bapr2.R (not used: split not reproducible)
regression/                     linear-regression half (cgpa, critical_thinking_score ~ ai_hours_per_week)
  data_check.R                  dataset quality / suitability checks
  llm_prior_labels.R            asks the LLM for label distributions (v2: gpt-oss-20b, 15 students per call)
  llm_prior_labels_v3.R         same in the paper's style (v3: gpt-oss-120b, one student per call, detailed prompt);
                                LLM_TARGET = "known" also labels the 300 labelled students (for PPI);
                                LLM_PROVIDER = "openrouter" uses a paid OpenRouter key, pinned to Groq
  finalize_v3.R                 (only needed for a partial v3 run) analysis files from the completed answers
  llm_bins_sensitivity.R        optional check: other output formats (finer bins, mean + SD) on 300 students
  regression_analysis.Rmd       Markdown document: code + explanations of the whole regression analysis
  regression_power_prior.R      AI-prior analysis: power prior + posterior bootstrap (paper Alg. 1),
                                alpha chosen by CV and by bootstrap coverage calibration
  output/                       tables and figures
classification/                 multiclass half (PAD-UFES-20 skin lesions, 6 diagnoses)
  01_clean.R                    cleaning: one row per lesion, complete cases, one lesion per patient
  02_eda.R, 02_eda.Rmd          exploratory analysis (the Rmd is the Markdown version)
  03_llm_prior.R                asks the LLM (Claude Haiku) for class probabilities, one patient per call
  04_posterior_bootstrap.R      AI prior with the full LLM probabilities, posterior bootstrap, 10 splits
  04b_argmax.R                  same with the most likely LLM class only (the paper's version)
  05_inference.R                posterior of the logistic regression coefficients for one split
  06_compare_argmax.R           full probabilities against most likely class
  06_report.md                  write-up of the classification part
  results/                      tables and figures
report/                         final report and slides
bapr2.R                         first draft of the regression pipeline (kept for reference)
```

## How to run (classification)

The dataset is PAD-UFES-20 (Pacheco et al., 2020, Mendeley Data, doi:10.17632/zr7vgbcyr2.1); only the
metadata file is used (`data/metadata.csv`), not the images. From the project root:

```r
source("classification/01_clean.R")               # writes data/pad_clean.csv
source("classification/02_eda.R")                 # or knit classification/02_eda.Rmd
source("classification/04_posterior_bootstrap.R") # ~15 min, writes classification/results/posterior_bootstrap/
source("classification/05_inference.R")           # needs step 4
source("classification/04b_argmax.R")             # ~15 min, most likely class only
source("classification/06_compare_argmax.R")      # needs 04 and 04b, a few seconds
```

`classification/03_llm_prior.R` calls the Anthropic API and is only needed to regenerate
`data/llm_classification/`. It needs `ANTHROPIC_API_KEY` in `~/.Renviron` and `renv::install("httr2")`.

## How to run (regression)

Open `DSC536_Project.Rproj` (activates renv), then from the project root:

```r
source("regression/data_check.R")              # ~10 s, writes regression/output/data_check/
source("regression/regression_power_prior.R")  # ~20 min, offline, writes regression/output/
```

For the v3 labels (main results, 900 AI + 300 labelled students, with the PPI comparison):
`Sys.setenv(LLM_TAG = "v3"); source("regression/regression_power_prior.R")` (~1 h, results in
`regression/output_v3/`). Adding `AI_LABELS = "point"` uses one prediction per student instead of the
LLM's full distribution (the paper's regression set-up; results in `regression/output_v3_point/`).
Knit `regression/regression_analysis.Rmd` to get the Markdown document with all results.

`regression/llm_prior_labels.R` calls the Groq API and is only needed to regenerate `data/llm/`.
It needs `GROQ_API_KEY` in `~/.Renviron` (never in the code) and `renv::install("httr")`.
