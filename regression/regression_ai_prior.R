# ==========================================================================
# regression_ai_prior.R -- regression part of the DSC536 project on
# O'Hagan & Rockova (2025), "AI-Powered Bayesian Inference" (arXiv:2502.19231).
#
# Question: how is weekly AI use related to the critical-thinking score (0-100) and the CGPA
# (0-4) of students, when only a few students have known outcomes and an LLM gives a predictive
# distribution for the other students? Two models: AI hours alone (Model 1), and AI hours with
# the student's background and study habits (Model 2, multivariable; see AI_USE_VARS).
#
# Method (the paper's): a Dirichlet-process prior DP(alpha, F_AI) whose base measure F_AI is the
# LLM's predictive distribution, sampled with the posterior bootstrap (paper, Algorithm 1).
# alpha = how many real students the AI is worth. We report a grid of alpha values, as in the
# paper's regression experiments (Sec. 5.4, Figure 4), and choose alpha by bootstrap coverage
# calibration (paper, Sec. 4.1.1 and 5.3).
#
# Sections: 1 settings | 2 data and checks | 3 LLM elicitation (switched off: the stored answers
# are used) | 4 quality of the LLM answers | 5 method | 6 saved split | 7 random splits |
# 8 figures. Base R, plus jsonlite and httr only if the LLM part is switched on.
#
# Run from the project root:  source("regression/regression_ai_prior.R")   (a few minutes)
# Quick test:  Sys.setenv(N_REP = "2", B_PB = "50", B_CAL = "50") before source().
# ==========================================================================

# --------------------------------------------------------------------------
# 1. Settings
# --------------------------------------------------------------------------
SEED        <- 30175
LEVEL       <- 0.90                                   # credible level, as in the paper
ALPHA_GRID  <- c(0, 1, 3, 10, 30, 100, 300, 1000)     # alpha = N (1:1 pooling) is added automatically
N_KNOWN_SET <- c(300, 100)                            # numbers of labelled students
N_REP       <- as.integer(Sys.getenv("N_REP", "100")) # random splits
N_AI_REP    <- 600                                    # AI students per random split
B_PB        <- as.integer(Sys.getenv("B_PB", "200"))  # posterior bootstrap draws
B_CAL       <- as.integer(Sys.getenv("B_CAL", "200")) # bootstrap samples for calibration
RIDGE       <- 1e-6                                   # tiny, only for numerical stability
RUN_LLM     <- FALSE                                  # TRUE = ask the LLM again (costs money)

DATA_DIR <- "data"
LLM_DIR  <- file.path(DATA_DIR, "llm")
OUT_DIR  <- Sys.getenv("REG_OUT_DIR", file.path("regression", "output_final"))
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

X_KEY    <- "ai_hours_per_week"
OUTCOMES <- c(critical_thinking = "critical_thinking_score", cgpa = "cgpa")
# not used as predictors: other indicators of AI use and consequences of AI use that are
# measured at the same time as the outcomes
DROP_COLS <- c("uses_ai", "paid_ai_subscription", "prompt_skill_level", "time_saved_pct",
               "ai_dependency_score", "ai_dependency_level", "integrity_concern_level",
               "flagged_by_ai_detector", "would_recommend_ai")
# Two regression models for each outcome:
#   Model 1 (simple):        outcome ~ AI hours
#   Model 2 (multivariable): outcome ~ AI hours + who the student is and how they study.
# Model 2 leaves out the three other variables that describe AI use itself (they are part of the
# exposure, not background): the main AI tool ("No AI tool" = exactly the 148 students with zero AI
# hours), the main use case ("No AI use" = the same 148 students) and the share of assignments done
# with AI (r = 0.87 with AI hours). The LLM still sees all 12 characteristics in the prompt.
AI_USE_VARS <- c("primary_ai_tool", "primary_use_case", "ai_assignment_share_pct")

# --------------------------------------------------------------------------
# 2. Data and checks
# --------------------------------------------------------------------------
raw  <- read.csv(file.path(DATA_DIR, "campus_ai_pulse_2026.csv"), stringsAsFactors = TRUE)
data <- raw[, setdiff(names(raw), DROP_COLS)]
data$student_id <- as.character(data$student_id)
N <- nrow(data)
predictors <- setdiff(names(data), c("student_id", OUTCOMES))       # 12: all are shown to the LLM
model2_vars <- setdiff(predictors, AI_USE_VARS)                       # AI hours + 8 others
MODELS <- list(simple        = cbind(1, data[[X_KEY]]),
               multivariable = model.matrix(reformulate(model2_vars), data))   # categorical -> indicators
J_OF   <- c(simple = 2, multivariable = which(colnames(MODELS$multivariable) == X_KEY))  # column of AI hours
MODEL_LAB <- c(simple = "Model 1 (AI hours)", multivariable = "Model 2 (AI hours + 8 predictors)")

skew <- function(x) mean((x - mean(x))^3) / sd(x)^3
r2_single <- function(y) vapply(setdiff(names(raw), c("student_id", OUTCOMES)), function(v)
  summary(lm(raw[[y]] ~ raw[[v]]))$r.squared, 0)
checks <- data.frame(check = c(
    "students", "predictors used", "predictors in Model 2 (incl. AI hours)", "coefficients in Model 2",
    "students with 'No AI tool'", "... of them with zero AI hours", "missing or empty values", "duplicated students",
    "CGPA outside 0-4", "critical-thinking score outside 0-100", "CGPA skewness",
    "% students with zero AI hours", "correlation AI hours vs AI share of assignments",
    "largest R2 of a single variable (critical thinking)", "largest R2 of a single variable (CGPA)"),
  value = c(
    N, length(predictors), length(model2_vars), ncol(MODELS$multivariable),
    sum(raw$primary_ai_tool == "No AI tool"), sum(raw$primary_ai_tool == "No AI tool" & raw[[X_KEY]] == 0),
    sum(vapply(raw, function(v) sum(is.na(v) | trimws(as.character(v)) == ""), 0)),
    sum(duplicated(raw[, setdiff(names(raw), "student_id")])),
    sum(raw$cgpa < 0 | raw$cgpa > 4), sum(raw$critical_thinking_score < 0 | raw$critical_thinking_score > 100),
    round(skew(raw$cgpa), 2), round(100 * mean(raw[[X_KEY]] == 0), 1),
    round(cor(raw[[X_KEY]], raw$ai_assignment_share_pct), 2),
    round(max(r2_single("critical_thinking_score")), 3), round(max(r2_single("cgpa")), 3)))
print(checks, row.names = FALSE)
write.csv(checks, file.path(OUT_DIR, "data_checks.csv"), row.names = FALSE)

# least-squares effect of AI hours on all 1200 students, in both models (the signal is weak)
ols_all <- do.call(rbind, lapply(names(MODELS), function(mdl) do.call(rbind, lapply(names(OUTCOMES), function(o) {
  vars <- if (mdl == "simple") X_KEY else model2_vars
  f <- lm(reformulate(vars, OUTCOMES[[o]]), data = raw); ci <- confint(f)[X_KEY, ]
  data.frame(model = mdl, outcome = o, beta = coef(f)[[X_KEY]], ci_lo = ci[[1]], ci_hi = ci[[2]],
             r2 = summary(f)$r.squared)
}))))
print(ols_all, digits = 3, row.names = FALSE)
write.csv(ols_all, file.path(OUT_DIR, "ols_all_students.csv"), row.names = FALSE)

# histograms; the normal curve (same mean and sd) only for the two outcomes: AI hours are skewed
# with many zeros, so a normal curve says nothing there
var_lab <- c(critical_thinking_score = "Critical-thinking score", cgpa = "CGPA",
             ai_hours_per_week = "AI hours per week")
var_x   <- c(critical_thinking_score = "score (0-100)", cgpa = "CGPA (0-4)", ai_hours_per_week = "hours per week")
png(file.path(OUT_DIR, "distributions.png"), width = 1500, height = 500, res = 110)
par(mfrow = c(1, 3), mar = c(4.2, 4.2, 2.5, 1))
for (v in c(OUTCOMES, X_KEY)) {
  hist(raw[[v]], breaks = 40, main = var_lab[[v]], xlab = var_x[[v]], col = "grey80", freq = FALSE)
  if (v != X_KEY) curve(dnorm(x, mean(raw[[v]]), sd(raw[[v]])), add = TRUE, col = "red", lwd = 2)
}
dev.off()

# --------------------------------------------------------------------------
# 3. LLM elicitation. SWITCHED OFF: with RUN_LLM = FALSE the stored answers are used.
#    One student per request, a prompt in the style of the paper's Appendix A.1, temperature 0.7.
#    The LLM sees only the features of a student and returns probabilities over value ranges.
# --------------------------------------------------------------------------
split   <- readRDS(file.path(LLM_DIR, "llm_split_v3.rds"))        # 900 AI ids, 300 labelled ids
llm_rows <- match(split$ai_ids, data$student_id)
LLM_FILE <- file.path(LLM_DIR, "llm_probs_v3.rds")                 # stored answers
P_GPA   <- paste0("p_cgpa_", 1:8); P_SCORE <- paste0("p_score_", 1:10)

FEATURE_DESC <- c(
  age                     = "age in years",
  gender                  = "gender",
  country                 = "country where the student studies",
  university_type         = "Public or Private university",
  program                 = "field of study",
  year_of_study           = "year of study (1 = first year, ..., 4 = fourth year)",
  uni_ai_policy           = "the university's policy on using AI tools in coursework",
  primary_ai_tool         = "the AI tool the student uses most ('No AI tool' = the student does not use AI)",
  primary_use_case        = "what the student mainly uses AI for ('No AI use' = the student does not use AI)",
  ai_hours_per_week       = "hours per week the student spends using AI tools",
  ai_assignment_share_pct = "percentage (0-100) of the student's assignment work done with AI help",
  study_hours_per_week    = "hours per week of independent study")
SYSTEM_PROMPT <- paste0(
  "You are an advanced AI educational assessment assistant. Your current task is to analyze a set ",
  "of characteristics of a university student, related to their study habits and their use of ",
  "generative AI tools, and estimate the probability distribution of two academic outcomes for this ",
  "student. Your analysis should be based on a deep understanding of how these characteristics ",
  "typically relate to students' academic performance. The input will be a list of characteristics ",
  "with their values for ONE student. Pay close attention to the meaning and scale of each one and ",
  "judge this student individually.\n\n",
  "Understanding the Input Features:\n",
  paste0(predictors, ": ", FEATURE_DESC[predictors], ".", collapse = "\n"), "\n\n",
  "Outcomes to Estimate:\n",
  "cgpa: the student's cumulative grade point average on a 0-4 scale. Estimate the probability that ",
  "it falls in each of 8 bins: [0.0-0.5, 0.5-1.0, 1.0-1.5, 1.5-2.0, 2.0-2.5, 2.5-3.0, 3.0-3.5, 3.5-4.0].\n",
  "score: the student's score on a standardised critical-thinking assessment on a 0-100 scale. ",
  "Estimate the probability that it falls in each of 10 bins: ",
  "[0-10, 10-20, 20-30, 30-40, 40-50, 50-60, 60-70, 70-80, 80-90, 90-100].\n",
  "Each set of probabilities must sum to 1 and should reflect your genuine uncertainty.\n\n",
  "Output Format:\n",
  "Return ONLY a JSON object of the form {\"cgpa\": [8 probabilities], \"score\": [10 probabilities]}, ",
  "with the probabilities in the bin order given above and no other text.")
student_text <- function(i) paste0("Student:\n", paste0(predictors, ": ",
  vapply(predictors, function(v) as.character(data[[v]][i]), ""), collapse = "\n"))

# One request: Groq's endpoint for openai/gpt-oss-120b. The key is read only here.
ask_llm <- function(user_text) {
  key <- Sys.getenv("GROQ_API_KEY")
  if (!nzchar(key)) stop("GROQ_API_KEY is not set (put it in ~/.Renviron).")
  body <- jsonlite::toJSON(list(
    model = "openai/gpt-oss-120b", temperature = 0.7, reasoning_effort = "medium", max_tokens = 4000,
    response_format = list(type = "json_object"),
    messages = list(list(role = "system", content = SYSTEM_PROMPT),
                    list(role = "user", content = user_text))), auto_unbox = TRUE)
  r <- httr::POST("https://api.groq.com/openai/v1/chat/completions", body = body, encode = "raw",
                  httr::add_headers(Authorization = paste("Bearer", key), `Content-Type` = "application/json"))
  if (httr::status_code(r) != 200) return(NA_character_)
  jsonlite::fromJSON(httr::content(r, "text", encoding = "UTF-8"), simplifyVector = FALSE)$choices[[1]]$message$content
}
# Answer -> 8 + 10 probabilities (rescaled to sum to 1), or NULL if the answer is not valid.
parse_answer <- function(txt) {
  if (is.null(txt) || is.na(txt)) return(NULL)
  js <- tryCatch(jsonlite::fromJSON(regmatches(txt, regexpr("\\{[\\s\\S]*\\}", txt, perl = TRUE)),
                                    simplifyVector = FALSE), error = function(e) NULL)
  g <- suppressWarnings(as.numeric(unlist(js$cgpa))); s <- suppressWarnings(as.numeric(unlist(js$score)))
  if (length(g) != 8 || length(s) != 10 || anyNA(c(g, s)) || any(c(g, s) < 0) || sum(g) <= 0 || sum(s) <= 0)
    return(NULL)
  c(setNames(g / sum(g), P_GPA), setNames(s / sum(s), P_SCORE))
}

cat("Prompt sent with every request:\n", SYSTEM_PROMPT, "\n\nExample of the student part:\n",
    student_text(llm_rows[1]), "\n", sep = "")
if (RUN_LLM) {                                          # one request per AI student (up to 3 tries)
  answers <- lapply(llm_rows, function(i) {
    for (try in 1:3) { p <- parse_answer(ask_llm(student_text(i))); if (!is.null(p)) return(p); Sys.sleep(3) }
    stop("No valid answer for student ", data$student_id[i])
  })
  probs <- data.frame(student_id = split$ai_ids, do.call(rbind, answers))
  probs$exp_cgpa  <- drop(as.matrix(probs[P_GPA])   %*% seq(0.25, 3.75, 0.5))
  probs$exp_score <- drop(as.matrix(probs[P_SCORE]) %*% seq(5, 95, 10))
  LLM_FILE <- file.path(LLM_DIR, "llm_probs_rerun.rds"); saveRDS(probs, LLM_FILE)
}
probs <- readRDS(LLM_FILE)
stopifnot(identical(probs$student_id, split$ai_ids))

# --------------------------------------------------------------------------
# 4. Quality of the LLM answers on the 900 AI students (true outcomes used only here)
# --------------------------------------------------------------------------
tr <- data[llm_rows, ]
llm_pred <- list(critical_thinking = probs$exp_score, cgpa = probs$exp_cgpa)   # mean of each distribution
llm_quality <- do.call(rbind, lapply(names(OUTCOMES), function(o) {
  y <- tr[[OUTCOMES[[o]]]]; f <- llm_pred[[o]]
  X2 <- MODELS$multivariable[llm_rows, ]; j2 <- J_OF[["multivariable"]]
  data.frame(outcome = o, mean_llm = mean(f), mean_true = mean(y), correlation = cor(f, y),
             mse_llm = mean((f - y)^2), variance_true = var(y),
             slope_llm = coef(lm(f ~ tr[[X_KEY]]))[[2]], slope_true = coef(lm(y ~ tr[[X_KEY]]))[[2]],
             slope_llm_model2 = lm.fit(X2, f)$coefficients[[j2]], slope_true_model2 = lm.fit(X2, y)$coefficients[[j2]])
}))
print(llm_quality, digits = 3, row.names = FALSE)
write.csv(llm_quality, file.path(OUT_DIR, "llm_quality.csv"), row.names = FALSE)

# --------------------------------------------------------------------------
# 5. Method
#    LLM distribution of one student: probabilities over K bins, a value uniformly inside a bin.
#    F_AI puts mass p_jk / N on (features of AI student j, bin k). Posterior bootstrap (paper
#    Algorithm 1), one draw: weights Gamma(1) for the labelled students and Gamma(alpha * p_jk / N)
#    for the N x K atoms (AI student j, bin k), each atom with a value drawn inside its bin, then
#    weighted least squares. This is Algorithm 1 with the truncation m -> infinity at the level of
#    the bins (paper Sec. 4.1: "the larger m is, the better"); resampling only m = N rows would
#    count the noise of the AI rows twice and make the intervals too wide at large alpha. Normalising
#    Gamma weights gives the Dirichlet weights of the paper; least squares does not change when all
#    weights are multiplied by a constant, so no normalisation is needed.
# --------------------------------------------------------------------------
make_llm <- function(cols, lo, hi) {
  P <- matrix(NA_real_, N, length(lo)); P[llm_rows, ] <- as.matrix(probs[cols])
  list(P = P, lo = lo, hi = hi,
       m1 = drop(P %*% ((lo + hi) / 2)),                    # mean of the distribution
       m2 = drop(P %*% ((lo^2 + lo * hi + hi^2) / 3)))      # mean of the square
}
LLM <- list(critical_thinking = make_llm(P_SCORE, seq(0, 90, 10), seq(10, 100, 10)),
            cgpa              = make_llm(P_GPA, seq(0, 3.5, 0.5), seq(0.5, 4, 0.5)))
# X = design matrix of the model (MODELS$simple or MODELS$multivariable), J = column of AI hours

pb_draws <- function(X, J, Xk, yk, L, ai_idx, alpha, B) {
  n <- nrow(Xk); Na <- length(ai_idx); K <- length(L$lo)
  Xa <- X[ai_idx, , drop = FALSE]; Pa <- L$P[ai_idx, , drop = FALSE]
  LO <- matrix(L$lo, Na, K, byrow = TRUE); HI <- matrix(L$hi, Na, K, byrow = TRUE)
  vapply(seq_len(B), function(t) {
    wk <- rgamma(n, 1)
    G <- crossprod(Xk, Xk * wk); h <- crossprod(Xk, yk * wk); tot <- sum(wk)
    if (alpha > 0) {
      W  <- matrix(rgamma(Na * K, alpha * Pa / Na), Na, K)  # atom weights: total about alpha
      Y  <- matrix(runif(Na * K, LO, HI), Na, K)            # a value inside each bin
      wj <- rowSums(W)                                      # total weight of AI student j
      G <- G + crossprod(Xa, Xa * wj); h <- h + crossprod(Xa, rowSums(W * Y)); tot <- tot + sum(wj)
    }
    diag(G) <- diag(G) + RIDGE * tot
    solve(G, h)[J]
  }, 0)
}
# Theorem 1 of the paper: normal approximation of the same posterior (used inside the calibration,
# where real draws would be too slow). The AI part is averaged over the LLM distribution.
pb_normal <- function(J, Xk, yk, ai, alpha) {
  n <- nrow(Xk); g <- alpha / n
  A  <- crossprod(Xk) / n + g * ai$XX; diag(A) <- diag(A) + RIDGE
  th <- solve(A, crossprod(Xk, yk) / n + g * ai$Xm1)
  I  <- crossprod(Xk * drop(yk - Xk %*% th)) / n
  if (g > 0) {
    f <- drop(ai$X %*% th)
    I <- I + g * crossprod(ai$X, ai$X * pmax(ai$m2 - 2 * ai$m1 * f + f^2, 0)) / nrow(ai$X)
  }
  Ai <- solve(A); se <- sqrt((Ai %*% I %*% Ai)[J, J] / n)
  th[J] + c(-1, 1) * qnorm(1 - (1 - LEVEL) / 2) * se
}

# One analysis of one model: every outcome and every alpha, for given labelled and AI students
analyse <- function(known_idx, ai_idx, rep_id, model) {
  X <- MODELS[[model]]; J <- J_OF[[model]]
  n_ai <- length(ai_idx); nk <- length(known_idx)
  alphas <- sort(unique(c(ALPHA_GRID, n_ai)))
  boots  <- replicate(B_CAL, sample.int(nk, nk, replace = TRUE), simplify = FALSE)
  truth_idx <- setdiff(seq_len(N), known_idx)              # truth: all students not labelled
  out <- list()
  for (o in names(OUTCOMES)) {
    y <- data[[OUTCOMES[[o]]]]; L <- LLM[[o]]
    Xk <- X[known_idx, ]; yk <- y[known_idx]
    truth <- lm.fit(X[truth_idx, ], y[truth_idx])$coefficients[[J]]
    ai <- list(X = X[ai_idx, ], m1 = L$m1[ai_idx], m2 = L$m2[ai_idx])
    ai$XX <- crossprod(ai$X) / n_ai; ai$Xm1 <- crossprod(ai$X, ai$m1) / n_ai

    # calibration (paper Sec. 4.1.1): in bootstrap samples of the labelled students, how often does
    # the 90% interval cover the labelled-data estimate (the "truth" of the bootstrap world)?
    ref <- lm.fit(Xk, yk)$coefficients[[J]]
    cal_cov <- rowMeans(vapply(boots, function(bi) vapply(alphas, function(a) {
      ci <- pb_normal(J, Xk[bi, ], yk[bi], ai, a); ci[1] <= ref && ref <= ci[2] }, TRUE), logical(length(alphas))))

    for (a in seq_along(alphas)) {
      d <- pb_draws(X, J, Xk, yk, L, ai_idx, alphas[a], B_PB)
      q <- quantile(d, c((1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2), names = FALSE)
      out[[length(out) + 1]] <- data.frame(rep = rep_id, model = model, outcome = o, n_known = nk, n_ai = n_ai,
        alpha = alphas[a], truth = truth, mean = mean(d), lo = q[1], hi = q[2], cal_cov = cal_cov[a])
    }
  }
  do.call(rbind, out)
}

# Adds the three settings: real data only (alpha = 0), 1:1 pooling (alpha = N) and alpha chosen by
# calibration (the largest alpha whose bootstrap coverage is at least 90%).
finish <- function(d) {
  key <- paste(d$rep, d$model, d$outcome, d$n_known)
  chosen <- tapply(seq_len(nrow(d)), key, function(i) {
    ok <- d$cal_cov[i] >= LEVEL; if (any(ok)) max(d$alpha[i][ok]) else 0 })
  d$cal_best <- d$alpha == chosen[key]
  d$pooled   <- d$alpha == d$n_ai
  d$covers   <- d$lo <= d$truth & d$truth <= d$hi
  d
}
SETTINGS <- list(real_data_only = function(d) d$alpha == 0,
                 pooling_1to1   = function(d) d$pooled,
                 calibrated     = function(d) d$cal_best)

# --------------------------------------------------------------------------
# 6. Saved split: 300 labelled students (the first 100 of them for n = 100) and the 900 AI students
# --------------------------------------------------------------------------
# Each model starts from the same seed, so Model 1 gives exactly the same numbers as without Model 2.
known_saved <- match(split$known_ids, data$student_id)
saved <- finish(do.call(rbind, lapply(names(MODELS), function(mdl) {
  set.seed(SEED)
  do.call(rbind, lapply(N_KNOWN_SET, function(nk) analyse(known_saved[seq_len(nk)], llm_rows, 0, mdl)))
})))
write.csv(saved, file.path(OUT_DIR, "saved_split.csv"), row.names = FALSE)

# --------------------------------------------------------------------------
# 7. Random splits: 600 of the 900 AI students; labelled students drawn from the other 600
# --------------------------------------------------------------------------
cat("\nRunning", N_REP, "random splits ...\n"); t0 <- Sys.time()
reps <- vector("list", N_REP)
for (r in seq_len(N_REP)) {
  reps[[r]] <- do.call(rbind, lapply(names(MODELS), function(mdl) {
    set.seed(SEED + r)                                     # same split for both models
    ai_idx <- sample(llm_rows, N_AI_REP)
    pool   <- sample(setdiff(seq_len(N), ai_idx))
    do.call(rbind, lapply(N_KNOWN_SET, function(nk) analyse(pool[seq_len(nk)], ai_idx, r, mdl)))
  }))
  if (r %% 10 == 0) cat(sprintf("  %d / %d  (%.1f min)\n", r, N_REP, as.numeric(Sys.time() - t0, units = "mins")))
}
reps <- finish(do.call(rbind, reps))
write.csv(reps, file.path(OUT_DIR, "random_splits_raw.csv"), row.names = FALSE)

metrics <- function(s) data.frame(mean_alpha = mean(s$alpha), bias = mean(s$mean - s$truth),
  rmse = sqrt(mean((s$mean - s$truth)^2)), coverage = mean(s$covers), width = mean(s$hi - s$lo),
  correct_sign = mean(sign(s$mean) == sign(s$truth)))
summary_tab <- do.call(rbind, lapply(split(reps, list(reps$model, reps$outcome, reps$n_known), drop = TRUE), function(s)
  do.call(rbind, lapply(names(SETTINGS), function(nm)
    cbind(model = s$model[1], outcome = s$outcome[1], n_known = s$n_known[1], setting = nm,
          metrics(s[SETTINGS[[nm]](s), ]))))))
summary_tab <- summary_tab[order(match(summary_tab$model, names(MODELS)), match(summary_tab$outcome, names(OUTCOMES)),
                                 -summary_tab$n_known), ]
write.csv(summary_tab, file.path(OUT_DIR, "random_splits_summary.csv"), row.names = FALSE)
by_alpha <- do.call(rbind, lapply(split(reps, list(reps$model, reps$outcome, reps$n_known, reps$alpha), drop = TRUE), function(s)
  cbind(model = s$model[1], outcome = s$outcome[1], n_known = s$n_known[1], alpha = s$alpha[1],
        cal_cov = mean(s$cal_cov), metrics(s)[, -1])))
by_alpha <- by_alpha[order(match(by_alpha$model, names(MODELS)), match(by_alpha$outcome, names(OUTCOMES)),
                           -by_alpha$n_known, by_alpha$alpha), ]
write.csv(by_alpha, file.path(OUT_DIR, "random_splits_by_alpha.csv"), row.names = FALSE)
print(summary_tab, digits = 3, row.names = FALSE)

# --------------------------------------------------------------------------
# 8. Figures
# --------------------------------------------------------------------------
lab <- c(critical_thinking = "Critical thinking", cgpa = "CGPA")
set_lab <- c(real_data_only = "real data only", pooling_1to1 = "1:1 pooling (alpha = N)",
             calibrated = "alpha by calibration")
set_col <- c(real_data_only = "grey25", pooling_1to1 = "#1f77b4", calibrated = "#d95f02")

# One set of figures per model: Model 1 keeps the original file names, Model 2 adds "_multivariable".
for (mdl in names(MODELS)) {
suffix <- if (mdl == "simple") "" else "_multivariable"
ttl    <- if (mdl == "simple") "" else " (Model 2)"

# (a) intervals of the three settings on the saved split, with coverage | RMSE over the random splits
png(file.path(OUT_DIR, paste0("method_comparison", suffix, ".png")), width = 1500, height = 900, res = 120)
par(mfrow = c(2, 2), mar = c(4.5, 11, 3.5, 7.5))
yy <- 3:1
for (o in names(OUTCOMES)) for (nk in N_KNOWN_SET) {
  s  <- saved[saved$model == mdl & saved$outcome == o & saved$n_known == nk, ]
  ci <- t(vapply(names(SETTINGS), function(nm) { r <- s[SETTINGS[[nm]](s), ]; c(r$mean[1], r$lo[1], r$hi[1]) }, numeric(3)))
  plot(NA, xlim = range(c(ci, s$truth[1], 0)), ylim = c(0.5, 3.5), yaxt = "n", ylab = "",
       xlab = "effect of +1 AI hour per week (90% interval)", main = sprintf("%s, %d labelled%s", lab[[o]], nk, ttl))
  axis(2, at = yy, labels = set_lab, las = 1, tick = FALSE, cex.axis = 0.85)
  abline(v = s$truth[1], lty = 2); abline(v = 0, col = "grey70")
  segments(ci[, 2], yy, ci[, 3], yy, lwd = 3, col = set_col); points(ci[, 1], yy, pch = 16, cex = 1.3, col = set_col)
  st <- summary_tab[summary_tab$model == mdl & summary_tab$outcome == o & summary_tab$n_known == nk, ]
  txt <- sprintf("%.2f | %s", st$coverage, formatC(st$rmse, digits = 2, format = "fg", flag = "#"))
  text(par("usr")[2], yy, txt[match(names(SETTINGS), st$setting)], pos = 4, xpd = NA, cex = 0.8)
  mtext("coverage | RMSE", side = 3, at = par("usr")[2], adj = 0, line = 0.2, cex = 0.65)
}
dev.off()

# (b) as in the paper's Figure 4: error, coverage and width of the intervals over the alpha grid
png(file.path(OUT_DIR, paste0("alpha_grid", suffix, ".png")), width = 1500, height = 1500, res = 130)
par(mfrow = c(3, 2), mar = c(4.2, 4.5, 3, 1), oma = c(3, 0, 0, 0))
for (row in c("rmse", "coverage", "width")) for (o in names(OUTCOMES)) {
  s <- by_alpha[by_alpha$model == mdl & by_alpha$outcome == o, ]; al <- sort(unique(s$alpha)); xp <- seq_along(al)
  yl <- if (row == "coverage") c(0, 1) else range(s[[row]])
  plot(NA, xlim = range(xp), ylim = yl, xaxt = "n", xlab = "alpha (AI students worth ... real students)",
       ylab = c(rmse = "RMSE", coverage = "coverage of 90% interval", width = "width of 90% interval")[[row]],
       main = paste0(lab[[o]], ttl))
  axis(1, xp, ifelse(al >= 1000, paste0(al / 1000, "k"), al))
  if (row == "coverage") abline(h = LEVEL, lty = 3)
  for (nk in N_KNOWN_SET) {
    q <- s[s$n_known == nk, ]; q <- q[order(q$alpha), ]
    lines(xp, q[[row]], type = "b", pch = 16, lty = if (nk == 100) 1 else 2)
    if (row == "coverage") lines(xp, q$cal_cov, type = "b", pch = 1, lty = if (nk == 100) 1 else 2, col = "#d95f02")
  }
}
par(fig = c(0, 1, 0, 1), oma = c(0, 0, 0, 0), mar = c(0, 0, 0, 0), new = TRUE)
plot(0, 0, type = "n", bty = "n", xaxt = "n", yaxt = "n")
legend("bottom", ncol = 2, bty = "n", xpd = TRUE, cex = 0.95, x.intersp = 0.8, text.width = 0.55,
       legend = c("100 labelled", "300 labelled", "bootstrap estimate of coverage, 100 labelled",
                  "bootstrap estimate of coverage, 300 labelled"),
       lty = c(1, 2, 1, 2), pch = c(16, 16, 1, 1), col = c("black", "black", "#d95f02", "#d95f02"))
dev.off()
}

cat("\nOutputs in", normalizePath(OUT_DIR), ":", paste(list.files(OUT_DIR), collapse = ", "), "\n")
