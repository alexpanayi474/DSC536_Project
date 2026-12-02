# 04_posterior_bootstrap.R: AI-prior classification experiment, the analogue
# of Figure 1 in O'Hagan & Rockova (2025, Sec. 5.1) for PAD-UFES-20.
# Multinomial logistic regression.
#
# Two versions of the AI prior are run, differing only in f_AI^Y (Y* | X*):
#   probs   the full LLM probabilities (our version)
#   argmax  only the most likely LLM class, as in the paper's skin example (Sec. 5.1)
# Both use the same splits, alphas, B and seeds, so they are compared split
# by split.
#
# Input : data/pad_clean.csv                    (01_clean.R)
#         data/llm_classification/llm_probs.csv (03_llm_prior.R)
# Output: classification/results/posterior_bootstrap/
#   splits.rds                 the patient splits (labelled, unlabelled, test)
#   draws/, draws_argmax/      one file per (split, alpha) for each version:
#                              metrics, posterior predictive probabilities on
#                              the test patients, and the B coefficient draws
#                              (draws/ is used by 05_inference.R)
#   baselines.csv              per split: labelled only fit, AI only fit (both
#                              versions), LLM alone, majority class
#   baselines_summary.csv      mean and sd over splits
#   results_raw.csv            one row per (version, split, alpha)
#   results_summary.csv        mean and sd over splits for every (version, alpha)
#   paired_vs_alpha0.csv       difference to alpha = 0 within each split
#   best_alpha_by_split.csv
#   compare_by_alpha.csv       the two versions for every alpha, paired
#                              difference (probabilities minus most likely
#                              class), splits where the probabilities win,
#                              paired t-test p
#   summary_all.csv            one row per method: both versions at their best
#                              alpha, alpha = 0 and every baseline
#   fig_macro_f1.png, fig_accuracy.png, fig_log_loss.png,
#   fig_macro_recall.png, fig_macro_precision.png
#                              one metric each against alpha: both versions
#                              and all baselines
#   fig_per_class_f1.png       F1 of each class against alpha, both versions
#   fig_per_split.png          macro F1 of every split against alpha
#   progress.log
#
# Usage, from the project root: source("classification/04_posterior_bootstrap.R")
#   Quick test (2 splits, B = 20, 4 alphas): Sys.setenv(PB_QUICK = "1")
#   Number of worker processes:              Sys.setenv(PB_CORES = "10")
# Finished (split, alpha) files are skipped, so the script can be stopped and
# started again, and new alphas can be added to ALPHAS without redoing old ones.
# With all draws saved, a run only refits the baselines and redraws the tables
# and figures. The draws folders are large; keep them out of git.
#
# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------
# theta is a multinomial logistic regression f_theta(x) over the 6 classes,
# defined as the minimiser of the expected cross entropy under the unknown
# data distribution F (paper, eq. 3.1). No model is assumed to be true; theta
# is the best logistic approximation under F.
#
# Prior: F ~ DP(alpha, F_AI). Posterior: F | D_n ~ DP(alpha + n, G_n) with
# G_n = (alpha F_AI + sum of point masses at the n labelled patients) / (alpha + n).
#
# Construction of F_AI (paper, Sec. 3.2.1):
#   f_AI(Y*, X*) = f_AI^X(X*) * f_AI^Y(Y* | X*)
#   f_AI^X : uniform over the N unlabelled patients of the split, g_j = 1/N.
#            Only their features are used, never their labels.
#   f_AI^Y : the LLM's probabilities p*_j1 ... p*_j6 for patient j, asked once
#            per patient with a prompt fixed before any results were seen.
#   F_AI therefore puts mass p*_jk / N on the pair (class k, features of
#   patient j): a discrete measure on N x 6 points.
#
# Because F_AI is discrete, a posterior draw of F is a Dirichlet weighting of
# all its points (paper, eq. 3.8):
#   n labelled rows                    Dirichlet parameter 1 each
#   N x 6 AI rows (patient j, class k) Dirichlet parameter alpha * p*_jk / N
# Together the AI rows carry parameter alpha: the prior is worth alpha pseudo
# observations whatever N is, spread over the classes by the LLM's confidence.
# Rows with p*_jk = 0 have no mass and are dropped. This uses the whole LLM
# distribution instead of sampling Y* (paper's galaxy example) or keeping
# only the most likely class (paper's skin example); with one hot p* it
# reduces exactly to the one label per patient version.
#
# Dirichlet weights = independent Gamma(shape) draws divided by their sum,
# rescaled to sum to n so the small weight decay has the same strength for
# every alpha. Each draw gives theta(t) by a weighted fit; the posterior
# predictive for a test patient is the average of the B probability vectors
# and the prediction is the class with the highest average (paper, eq. 5.1).
# alpha = 0 is the Bayesian bootstrap on the labelled data only.
#
# Speed: every draw starts the optimiser from the fit with the expected
# weights (warm start), rows with negligible weight are left out, and the
# B draws of each (split, alpha) are shared out over parallel workers.
#
# Metrics: classes are unbalanced (BCC is over half of the cases), so the
# main metric is macro F1 (F1 per class, then the plain mean). Macro recall
# and macro precision (also plain means over the classes) show which side of
# F1 moves. Accuracy is reported because the paper uses it, but here it
# mostly rewards predicting BCC: always saying BCC already gives about 0.57.
# Recall, precision and F1 per class and the log loss are saved too.
#
# Design: 10 random splits at patient level (as in the paper), stratified by
# class so the rare classes appear in every labelled set; the same splits for
# every alpha, so differences between alphas are paired within a split.

library(nnet)
library(parallel)

DATA_DIR  <- "data"
CLEAN     <- file.path(DATA_DIR, "pad_clean.csv")
PROBS     <- file.path(DATA_DIR, "llm_classification", "llm_probs.csv")
PB_DIR    <- file.path("classification", "results", "posterior_bootstrap")
LOG_FILE  <- file.path(PB_DIR, "progress.log")
dir.create(PB_DIR, showWarnings = FALSE, recursive = TRUE)
# the two versions of f_AI^Y (the LLM part of the AI prior)
PRIORS    <- c("probs", "argmax")
draw_dir_of <- function(p) file.path(PB_DIR, if (p == "argmax") "draws_argmax" else "draws")

QUICK     <- identical(Sys.getenv("PB_QUICK"), "1")
SEED      <- 536
N_SPLITS  <- if (QUICK) 2 else 10
B         <- if (QUICK) 20 else 200
# log grid from 0.1 to 1000, four points per decade, rounded to 3 digits
# so the values are readable in file names and tables
ALPHAS    <- if (QUICK) c(0, 1, 10, 100) else c(0, signif(10^seq(-1, 3, by = 0.25), 3))
PROP      <- c(lab = 0.15, unl = 0.65, test = 0.20)
DECAY     <- 1e-3          # small weight decay, same for every fit
MAXIT     <- 500
RELTOL    <- 1e-6
SAVE_COEF <- TRUE          # keep the coefficient draws for 05_inference.R
N_CORES   <- as.integer(Sys.getenv("PB_CORES", max(1, detectCores() - 1)))

CLASSES   <- c("ACK", "BCC", "SCC", "MEL", "NEV", "SEK")
K         <- length(CLASSES)

# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
pad   <- read.csv(CLEAN, stringsAsFactors = FALSE)
probs <- read.csv(PROBS, stringsAsFactors = FALSE)
probs <- probs[match(paste(pad$patient_id, pad$lesion_id),
                     paste(probs$patient_id, probs$lesion_id)), ]
stopifnot(!anyNA(probs$p_ACK))

feat_cols <- setdiff(names(pad), c("patient_id", "lesion_id", "diagnostic"))
num_cols  <- c("age", "fitspatrick", "diameter_1", "diameter_2")
X_all <- as.matrix(pad[feat_cols])
y_all <- match(pad$diagnostic, CLASSES)
P_all <- as.matrix(probs[paste0("p_", CLASSES)])
P_all <- P_all / rowSums(P_all)
P_llm <- P_all             # LLM probabilities as given (also the "LLM alone" baseline)
n_all <- nrow(pad)

cat("Patients:", n_all, " features:", length(feat_cols), "\n")
print(table(factor(pad$diagnostic, CLASSES)))

# ---------------------------------------------------------------------------
# 2. Splits (stratified by class; one row = one patient)
# ---------------------------------------------------------------------------
make_split <- function(s) {
  set.seed(SEED + s)
  role <- character(n_all)
  for (k in seq_len(K)) {
    idx <- sample(which(y_all == k)); n_k <- length(idx)
    n_lab <- max(1, round(PROP["lab"] * n_k)); n_test <- max(1, round(PROP["test"] * n_k))
    role[idx] <- c(rep("lab", n_lab), rep("test", n_test), rep("unl", n_k - n_lab - n_test))
  }
  list(lab = which(role == "lab"), unl = which(role == "unl"), test = which(role == "test"))
}
splits <- lapply(seq_len(N_SPLITS), make_split)
saveRDS(splits, file.path(PB_DIR, "splits.rds"))
# random number state after the splits; both versions start section 5 from
# it, so the baselines and the warm starts use the same random numbers in
# both versions (and the argmax version matches the earlier 04b_argmax.R)
RNG_AFTER_SPLITS <- .Random.seed
cat("Split sizes (labelled / unlabelled / test):", paste(lengths(splits[[1]]), collapse = " / "), "\n")

# ---------------------------------------------------------------------------
# 3. Building blocks
# ---------------------------------------------------------------------------
onehot <- function(k) { m <- matrix(0, length(k), K); m[cbind(seq_along(k), k)] <- 1; m }

# P_all (the LLM part of F_AI) is set for each version in section 5.
# numeric features scaled with the labelled and unlabelled features of the
# split (no labels used); the test patients never enter the scaling
prep_split <- function(sp) {
  X <- X_all; sc <- list()
  for (v in num_cols) {
    ref <- X[c(sp$lab, sp$unl), v]; m <- mean(ref); s <- sd(ref); if (s == 0) s <- 1
    X[, v] <- (X[, v] - m) / s; sc[[v]] <- c(mean = m, sd = s)
  }
  # AI rows: each unlabelled patient once per class, mass p*_jk / N in F_AI
  N <- length(sp$unl)
  j <- rep(sp$unl, times = K); k <- rep(seq_len(K), each = N)
  p <- as.vector(P_all[sp$unl, ]); keep <- p > 0
  list(X = X, scale = sc, n = length(sp$lab), N = N,
       X_fit = rbind(X[sp$lab, , drop = FALSE], X[j[keep], , drop = FALSE]),
       Y_fit = rbind(onehot(y_all[sp$lab]), onehot(k[keep])),
       mass  = p[keep] / N,
       X_tst = X[sp$test, , drop = FALSE], y_tst = y_all[sp$test])
}

fit_lr <- function(X, Y, w, init = NULL) {
  args <- list(X, Y, weights = w, size = 0, skip = TRUE, softmax = TRUE, decay = DECAY,
               maxit = MAXIT, reltol = RELTOL, trace = FALSE, MaxNWts = 10000)
  if (!is.null(init)) args$Wts <- init
  do.call(nnet, args)
}

metrics_from_pred <- function(pred, y, prob = NULL) {
  tp <- sapply(1:K, function(k) sum(pred == k & y == k))
  fp <- sapply(1:K, function(k) sum(pred == k & y != k))
  fn <- sapply(1:K, function(k) sum(pred != k & y == k))
  prec <- ifelse(tp + fp > 0, tp / (tp + fp), 0)
  rec  <- ifelse(tp + fn > 0, tp / (tp + fn), NA)
  f1   <- ifelse(!is.na(rec) & prec + rec > 0, 2 * prec * rec / (prec + rec), 0)
  ok   <- tp + fn > 0
  ll   <- if (is.null(prob)) NA else -mean(log(pmax(prob, 1e-12)[cbind(seq_along(y), y)]))
  c(macro_f1 = mean(f1[ok]), macro_recall = mean(rec[ok]), macro_precision = mean(prec[ok]),
    accuracy = mean(pred == y), log_loss = ll,
    setNames(f1, paste0("f1_", CLASSES)), setNames(rec, paste0("recall_", CLASSES)),
    setNames(prec, paste0("precision_", CLASSES)))
}
metrics <- function(prob, y) metrics_from_pred(max.col(prob, ties.method = "first"), y, prob)

draw_file <- function(s, alpha) file.path(DRAW_DIR, sprintf("split_%02d_alpha_%s.rds", s, format(alpha, scientific = FALSE)))
task_seed <- function(s, alpha) SEED * 1000 + s * 97 + sum(utf8ToInt(format(alpha, scientific = FALSE)) * seq_len(nchar(format(alpha, scientific = FALSE))))

# ---------------------------------------------------------------------------
# 4. A chunk of posterior draws for one (split, alpha) (runs on a worker)
# ---------------------------------------------------------------------------
# Every draw t has its own seed, so the result does not depend on how the
# draws are shared out between the workers. D (the prepared split) and INIT
# (the warm start for the current alpha) are sent to the workers beforehand.
run_draws <- function(ts, s, alpha) {
  n <- D$n; m <- length(D$mass)
  pred  <- matrix(0, length(D$y_tst), K)
  coefs <- matrix(NA_real_, length(ts), length(INIT))
  for (i in seq_along(ts)) {
    set.seed(task_seed(s, alpha) + ts[i])
    g <- c(rgamma(n, shape = 1), if (alpha > 0) rgamma(m, shape = alpha * D$mass) else numeric(m))
    w <- g / sum(g) * n
    use <- w > 1e-8 * max(w)
    fit <- fit_lr(D$X_fit[use, , drop = FALSE], D$Y_fit[use, , drop = FALSE], w[use], INIT)
    pred <- pred + predict(fit, D$X_tst)
    coefs[i, ] <- fit$wts
  }
  list(pred = pred, coefs = coefs)
}

# ---------------------------------------------------------------------------
# 5. Baselines and posterior draws, once for each version of f_AI
# ---------------------------------------------------------------------------
# Both versions start from the random number state after the splits, so the
# baselines and the warm starts use the same random numbers in both.
base_rows <- list(); res_rows <- list()
for (PRIOR_Y in PRIORS) {
  cat("\n=================== f_AI from the LLM:", PRIOR_Y, "===================\n")
  DRAW_DIR <- draw_dir_of(PRIOR_Y)
  dir.create(DRAW_DIR, showWarnings = FALSE, recursive = TRUE)
  P_all <- P_llm
  if (PRIOR_Y == "argmax") {
    # one hot on the most probable class, ties at random (paper, Sec. 5.1)
    set.seed(SEED)
    P_all <- diag(K)[max.col(P_all, ties.method = "random"), ]
  }
  assign(".Random.seed", RNG_AFTER_SPLITS, envir = globalenv())

  # baselines; the labelled only fit, LLM alone and majority class do not
  # depend on the version, so they are kept from the first one only
  cat("Fitting the baselines on", N_SPLITS, "splits ...\n")
  for (s in seq_len(N_SPLITS)) {
    d  <- prep_split(splits[[s]]); n <- d$n
    sp <- splits[[s]]
    f_lab <- fit_lr(d$X_fit[1:n, , drop = FALSE], d$Y_fit[1:n, , drop = FALSE], rep(1, n))
    ai <- (n + 1):nrow(d$X_fit)
    f_ai  <- fit_lr(d$X_fit[ai, , drop = FALSE], d$Y_fit[ai, , drop = FALSE], d$mass / sum(d$mass) * d$N)
    maj   <- which.max(tabulate(y_all[sp$lab], K))
    rows <- data.frame(split = s, model = paste0("ai_only_fit_", PRIOR_Y),
                       t(metrics(predict(f_ai, d$X_tst), d$y_tst)))
    if (PRIOR_Y == PRIORS[1]) rows <- rbind(
      data.frame(split = s, model = "labelled_only_fit", t(metrics(predict(f_lab, d$X_tst), d$y_tst))),
      rows,
      data.frame(split = s, model = "llm_alone",         t(metrics(P_llm[sp$test, , drop = FALSE], d$y_tst))),
      data.frame(split = s, model = "majority_class",    t(metrics_from_pred(rep(maj, length(d$y_tst)), d$y_tst))))
    base_rows[[length(base_rows) + 1]] <- rows
  }

  # posterior draws for every (split, alpha)
  tasks <- list()
  for (s in seq_len(N_SPLITS)) for (a in ALPHAS) {
    f <- draw_file(s, a)
    done <- file.exists(f) && isTRUE(readRDS(f)$B == B)
    if (!done) tasks[[length(tasks) + 1]] <- list(s = s, alpha = a)
  }
  n_total <- N_SPLITS * length(ALPHAS)
  cat(sprintf("\n%d of %d (split, alpha) tasks already done, %d to run. B = %d, %d workers.\n",
              n_total - length(tasks), n_total, length(tasks), B, N_CORES))
  cat("Progress is also written to", LOG_FILE, "\n")

  run_task <- function(s, alpha) {
    t0 <- Sys.time()
    # warm start: fit with the expected weights (labelled 1 each, AI alpha * mass)
    n  <- D$n
    w0 <- c(rep(1, n), alpha * D$mass); w0 <- w0 / sum(w0) * n
    use0 <- w0 > 1e-8 * max(w0)
    INIT <<- fit_lr(D$X_fit[use0, , drop = FALSE], D$Y_fit[use0, , drop = FALSE], w0[use0])$wts
    clusterExport(cl, "INIT")

    # draws in chunks; one round = one chunk per worker, progress after each round
    size   <- max(1, ceiling(B / (4 * N_CORES)))
    chunks <- split(seq_len(B), ceiling(seq_len(B) / size))
    rounds <- split(chunks, ceiling(seq_along(chunks) / N_CORES))
    out <- list(); done <- 0
    for (r in rounds) {
      out  <- c(out, parLapplyLB(cl, r, run_draws, s = s, alpha = alpha))
      done <- done + length(unlist(r))
      cat(sprintf("\r    draws %4d / %d  (%.0f s)", done, B, as.numeric(Sys.time() - t0, units = "secs")))
      flush.console()
    }
    cat("\n")

    pred  <- Reduce(`+`, lapply(out, `[[`, "pred")) / B
    coefs <- do.call(rbind, lapply(out, `[[`, "coefs"))
    res <- list(split = s, alpha = alpha, B = B, metrics = metrics(pred, D$y_tst),
                test_idx = splits[[s]]$test, pred = pred,
                coefs = if (SAVE_COEF) signif(coefs, 5) else NULL,
                coef_layout = list(rows = c("(Intercept)", colnames(X_all)), cols = CLASSES),
                scale = D$scale, seconds = as.numeric(Sys.time() - t0, units = "secs"))
    saveRDS(res, draw_file(s, alpha), compress = "xz")
    cat(format(Sys.time(), "%H:%M:%S"), sprintf("%s split %d alpha %g done in %.0f s, macro F1 %.3f\n",
        PRIOR_Y, s, alpha, res$seconds, res$metrics["macro_f1"]), file = LOG_FILE, append = TRUE)
    res
  }

  if (length(tasks) > 0) {
    cat(format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "start", PRIOR_Y, ":", length(tasks), "tasks\n", file = LOG_FILE, append = TRUE)
    t_start <- Sys.time()
    cat("Starting", N_CORES, "workers ...\n")
    cl <- makeCluster(N_CORES)
    clusterEvalQ(cl, library(nnet))
    clusterExport(cl, c("K", "fit_lr", "task_seed", "SEED", "DECAY", "MAXIT", "RELTOL"))
    s_loaded <- 0
    for (i in seq_along(tasks)) {
      s <- tasks[[i]]$s; a <- tasks[[i]]$alpha
      if (s != s_loaded) {             # new split: prepare it and send it to the workers
        D <- prep_split(splits[[s]]); clusterExport(cl, "D"); s_loaded <- s
      }
      cat(sprintf("\n[%s] split %d of %d, alpha = %g  (task %d of %d)\n",
                  format(Sys.time(), "%H:%M:%S"), s, N_SPLITS, a, i, length(tasks)))
      r <- run_task(s, a)
      elapsed <- as.numeric(Sys.time() - t_start, units = "mins")
      cat(sprintf("    done in %.0f s: macro F1 %.3f, macro recall %.3f, macro precision %.3f, accuracy %.3f\n",
                  r$seconds, r$metrics["macro_f1"], r$metrics["macro_recall"],
                  r$metrics["macro_precision"], r$metrics["accuracy"]))
      cat(sprintf("    %d / %d tasks done, %.1f min elapsed, about %.1f min left\n",
                  i, length(tasks), elapsed, elapsed / i * (length(tasks) - i)))
      flush.console()
    }
    stopCluster(cl)
  }

  res_rows[[PRIOR_Y]] <- do.call(rbind, lapply(seq_len(N_SPLITS), function(s) do.call(rbind, lapply(ALPHAS, function(a) {
    r <- readRDS(draw_file(s, a))
    data.frame(prior = PRIOR_Y, split = s, alpha = a, t(r$metrics), seconds = r$seconds)
  }))))
}

# ---------------------------------------------------------------------------
# 6. Tables
# ---------------------------------------------------------------------------
cat("\nCollecting results ...\n")
METRICS <- c("macro_f1", "macro_recall", "macro_precision", "accuracy", "log_loss",
             paste0("f1_", CLASSES), paste0("recall_", CLASSES), paste0("precision_", CLASSES))
mean_sd <- function(d) unlist(lapply(METRICS, function(v)
  setNames(c(mean(d[[v]]), sd(d[[v]])), paste0(v, c("_mean", "_sd")))))

baselines <- do.call(rbind, base_rows)
BASE_ORDER <- c("labelled_only_fit", "ai_only_fit_probs", "ai_only_fit_argmax", "llm_alone", "majority_class")
baselines <- baselines[order(match(baselines$model, BASE_ORDER), baselines$split), ]
write.csv(baselines, file.path(PB_DIR, "baselines.csv"), row.names = FALSE)
base_summ <- do.call(rbind, lapply(BASE_ORDER, function(m)
  data.frame(model = m, t(mean_sd(baselines[baselines$model == m, ])))))
write.csv(base_summ, file.path(PB_DIR, "baselines_summary.csv"), row.names = FALSE)

res <- do.call(rbind, res_rows)
write.csv(res, file.path(PB_DIR, "results_raw.csv"), row.names = FALSE)

summ <- do.call(rbind, lapply(PRIORS, function(p) do.call(rbind, lapply(ALPHAS, function(a)
  data.frame(prior = p, alpha = a, t(mean_sd(res[res$prior == p & res$alpha == a, ])))))))
write.csv(summ, file.path(PB_DIR, "results_summary.csv"), row.names = FALSE)
sp_p <- summ[summ$prior == "probs", ]; sp_a <- summ[summ$prior == "argmax", ]

paired_p <- function(x) if (length(x) > 2 && sd(x) > 0) t.test(x)$p.value else NA

# paired comparison with alpha = 0 inside each split (positive macro F1
# difference = AI prior helps; for log loss negative = AI prior helps)
paired <- do.call(rbind, lapply(PRIORS, function(p) {
  r  <- res[res$prior == p, ]
  r0 <- r[r$alpha == 0, c("split", "macro_f1", "log_loss")]
  do.call(rbind, lapply(ALPHAS[ALPHAS > 0], function(a) {
    d <- merge(r[r$alpha == a, c("split", "macro_f1", "log_loss")], r0, by = "split", suffixes = c("", "_0"))
    dd <- d$macro_f1 - d$macro_f1_0
    data.frame(prior = p, alpha = a, macro_f1_diff_mean = mean(dd), macro_f1_diff_sd = sd(dd),
               splits_better = sum(dd > 0), splits = nrow(d), paired_t_p = paired_p(dd),
               log_loss_diff_mean = mean(d$log_loss - d$log_loss_0))
  }))
}))
write.csv(paired, file.path(PB_DIR, "paired_vs_alpha0.csv"), row.names = FALSE)

best <- do.call(rbind, lapply(PRIORS, function(p) do.call(rbind, lapply(seq_len(N_SPLITS), function(s) {
  d <- res[res$prior == p & res$split == s, ]
  data.frame(prior = p, split = s, best_alpha = d$alpha[which.max(d$macro_f1)],
             best_macro_f1 = max(d$macro_f1), macro_f1_alpha0 = d$macro_f1[d$alpha == 0])
}))))
write.csv(best, file.path(PB_DIR, "best_alpha_by_split.csv"), row.names = FALSE)

# the two versions against each other, paired within each split
d2 <- merge(res[res$prior == "probs", ], res[res$prior == "argmax", ],
            by = c("split", "alpha"), suffixes = c("_prob", "_argmax"))
cmp <- do.call(rbind, lapply(ALPHAS, function(a) {
  s <- d2[d2$alpha == a, ]
  row <- data.frame(alpha = a)
  for (m in c("macro_f1", "accuracy", "log_loss")) {
    x <- s[[paste0(m, "_prob")]]; y <- s[[paste0(m, "_argmax")]]; diff <- x - y
    row[[paste0(m, "_prob")]]      <- mean(x)
    row[[paste0(m, "_argmax")]]    <- mean(y)
    row[[paste0(m, "_diff")]]      <- mean(diff)
    # for log loss lower is better
    row[[paste0(m, "_prob_wins")]] <- if (m == "log_loss") sum(diff < 0) else sum(diff > 0)
    row[[paste0(m, "_p")]]         <- paired_p(diff)
  }
  row
}))
write.csv(cmp, file.path(PB_DIR, "compare_by_alpha.csv"), row.names = FALSE)

# one row per method; the best alpha of each version is chosen by mean test
# macro F1, as in the paper's Figure 1 (optimistic: alpha picked on the test sets)
SUMM_METRICS <- c("macro_f1", "macro_recall", "macro_precision", "accuracy", "log_loss")
row_of <- function(method, alpha, d) {
  out <- data.frame(method = method, alpha = alpha)
  for (m in SUMM_METRICS) {
    out[[paste0(m, "_mean")]] <- d[[paste0(m, "_mean")]]
    out[[paste0(m, "_sd")]]   <- d[[paste0(m, "_sd")]]
  }
  out
}
bp <- which.max(sp_p$macro_f1_mean); ba <- which.max(sp_a$macro_f1_mean)
bl <- function(m) base_summ[base_summ$model == m, ]
summary_all <- rbind(
  row_of("AI prior, f_AI from LLM probabilities (best alpha)",              sp_p$alpha[bp], sp_p[bp, ]),
  row_of("AI prior, f_AI from LLM most likely class, paper (best alpha)",   sp_a$alpha[ba], sp_a[ba, ]),
  row_of("No AI, alpha = 0 (Bayesian bootstrap)",                           0,              sp_p[sp_p$alpha == 0, ]),
  row_of("Labelled only fit",                                               NA, bl("labelled_only_fit")),
  row_of("AI only fit, LLM probabilities",                                  NA, bl("ai_only_fit_probs")),
  row_of("AI only fit, LLM most likely class",                              NA, bl("ai_only_fit_argmax")),
  row_of("LLM alone (no model)",                                            NA, bl("llm_alone")),
  row_of("Majority class",                                                  NA, bl("majority_class")))
write.csv(summary_all, file.path(PB_DIR, "summary_all.csv"), row.names = FALSE)

show <- summary_all[, c("method", "alpha", paste0(SUMM_METRICS, "_mean"))]
show[-(1:2)] <- lapply(show[-(1:2)], round, 3)
cat("\n===== All methods, mean over", N_SPLITS, "splits (B =", B, ") =====\n")
print(show, row.names = FALSE)

show <- cmp[, c("alpha", "macro_f1_prob", "macro_f1_argmax", "macro_f1_prob_wins", "macro_f1_p",
                "log_loss_prob", "log_loss_argmax", "log_loss_prob_wins")]
show[-1] <- lapply(show[-1], round, 3)
cat("\nLLM probabilities against most likely class (wins out of", N_SPLITS, "splits):\n")
print(show, row.names = FALSE)

# ---------------------------------------------------------------------------
# 7. Figures
# ---------------------------------------------------------------------------
# One figure per metric, in the style of the paper's Figure 1: the posterior
# predictive of both versions against alpha (log scale), the baselines as
# horizontal lines, the legend to the right of the plot.
cat("\nDrawing the figures ...\n")
COL_P <- "#1b64be"; COL_A <- "#d85a30"
LAB_P <- "AI prior, f_AI = LLM probabilities"
LAB_A <- "AI prior, f_AI = LLM most likely class (paper)"
a_pos <- ALPHAS[ALPHAS > 0]
x_ticks <- 10^(floor(log10(min(a_pos))):ceiling(log10(max(a_pos))))
x_axis <- function() axis(1, at = x_ticks, labels = format(x_ticks, scientific = FALSE, drop0trailing = TRUE))
big_text <- function() par(cex = 1, cex.lab = 1.4, cex.axis = 1.2, cex.main = 1.4, mgp = c(3.5, 1, 0))

# horizontal reference lines; the majority class only where it is informative
refs <- function(m) {
  r <- list(
    list(lab = "No AI, alpha = 0 (Bayesian bootstrap)", v = sp_p[sp_p$alpha == 0, paste0(m, "_mean")], col = "grey70", lty = 1, lwd = 5),
    list(lab = "Labelled only fit",                     v = bl("labelled_only_fit")[[paste0(m, "_mean")]],  col = "black",   lty = 2),
    list(lab = "AI only fit, LLM probabilities",        v = bl("ai_only_fit_probs")[[paste0(m, "_mean")]],  col = COL_P,     lty = 3),
    list(lab = "AI only fit, LLM most likely class",    v = bl("ai_only_fit_argmax")[[paste0(m, "_mean")]], col = COL_A,     lty = 3),
    list(lab = "LLM alone (no model)",                  v = bl("llm_alone")[[paste0(m, "_mean")]],          col = "#2e8b57", lty = 4))
  if (m == "accuracy")
    r[[length(r) + 1]] <- list(lab = "Majority class (always BCC)", v = bl("majority_class")$accuracy_mean, col = "grey60", lty = 5)
  r
}

metric_fig <- function(m, ylab, main, file, log_y = FALSE) {
  x  <- a_pos
  yp <- sp_p[sp_p$alpha > 0, paste0(m, "_mean")]
  ya <- sp_a[sp_a$alpha > 0, paste0(m, "_mean")]
  r  <- refs(m)
  yl <- range(c(yp, ya, sapply(r, `[[`, "v")), na.rm = TRUE)
  yl <- if (log_y) yl * c(0.95, 1.05) else yl + c(-1, 1) * 0.04 * diff(yl)
  png(file.path(PB_DIR, file), width = 2000, height = 900, res = 150)
  layout(matrix(1:2, 1), widths = c(2.6, 1.4))
  big_text(); par(mar = c(5, 5.5, 3.5, 1))
  plot(x, yp, type = "n", log = if (log_y) "xy" else "x", ylim = yl, xaxt = "n", yaxt = if (log_y) "n" else "s",
       las = 1, xlab = expression("Concentration parameter " * alpha), ylab = ylab, main = main)
  x_axis()
  if (log_y) axis(2, at = c(1, 1.5, 2, 3, 5, 10), las = 1)
  for (h in r) abline(h = h$v, col = h$col, lty = h$lty, lwd = if (is.null(h$lwd)) 2 else h$lwd)
  lines(x, yp, type = "o", pch = 19, col = COL_P, lwd = 2.5, cex = 1.1)
  lines(x, ya, type = "o", pch = 17, col = COL_A, lwd = 2.5, cex = 1.1)
  par(mar = c(5, 0, 3.5, 0)); plot.new()
  legend("left", bty = "n", cex = 1.15, y.intersp = 1.3,
         legend = c(LAB_P, LAB_A, sapply(r, `[[`, "lab")),
         col = c(COL_P, COL_A, sapply(r, `[[`, "col")),
         lty = c(1, 1, sapply(r, `[[`, "lty")),
         lwd = c(2.5, 2.5, sapply(r, function(h) if (is.null(h$lwd)) 2 else h$lwd)),
         pch = c(19, 17, rep(NA, length(r))))
  invisible(dev.off())
}

metric_fig("macro_f1",        "Test macro F1",        sprintf("Test macro F1, mean over %d splits", N_SPLITS),        "fig_macro_f1.png")
metric_fig("accuracy",        "Test accuracy",        sprintf("Test accuracy, mean over %d splits", N_SPLITS),        "fig_accuracy.png")
metric_fig("log_loss",        "Test log loss (log scale)", sprintf("Test log loss (lower is better), mean over %d splits", N_SPLITS),
           "fig_log_loss.png", log_y = TRUE)
metric_fig("macro_recall",    "Test macro recall",    sprintf("Test macro recall, mean over %d splits", N_SPLITS),    "fig_macro_recall.png")
metric_fig("macro_precision", "Test macro precision", sprintf("Test macro precision, mean over %d splits", N_SPLITS), "fig_macro_precision.png")

# F1 of each class, both versions
png(file.path(PB_DIR, "fig_per_class_f1.png"), width = 2000, height = 1250, res = 150)
layout(rbind(matrix(1:6, 2, byrow = TRUE), 7), heights = c(4, 4, 1))
big_text()
for (k in CLASSES) {
  v  <- paste0("f1_", k, "_mean")
  yp <- sp_p[sp_p$alpha > 0, v]; ya <- sp_a[sp_a$alpha > 0, v]; y0 <- sp_p[sp_p$alpha == 0, v]
  par(mar = c(4.5, 5, 3, 1))
  plot(a_pos, yp, type = "n", log = "x", ylim = range(c(yp, ya, y0)) + c(-0.02, 0.02), xaxt = "n", las = 1,
       xlab = expression(alpha), ylab = "Test F1", main = k)
  x_axis()
  abline(h = y0, col = "grey70", lty = 1, lwd = 5)
  lines(a_pos, yp, type = "o", pch = 19, col = COL_P, lwd = 2)
  lines(a_pos, ya, type = "o", pch = 17, col = COL_A, lwd = 2)
}
par(mar = c(0, 0, 0, 0)); plot.new()
legend("center", bty = "n", ncol = 3, cex = 1.2, text.width = c(0.27, 0.36, 0.17),
       legend = c(LAB_P, LAB_A, "No AI, alpha = 0"), col = c(COL_P, COL_A, "grey70"),
       lty = 1, lwd = c(2, 2, 5), pch = c(19, 17, NA))
invisible(dev.off())

# macro F1 of every split, one panel per version
png(file.path(PB_DIR, "fig_per_split.png"), width = 2000, height = 850, res = 150)
par(mfrow = c(1, 2)); big_text(); par(mar = c(5, 5.5, 3.5, 1))
yl <- range(res$macro_f1)
for (p in PRIORS) {
  plot(NA, xlim = range(a_pos), ylim = yl, log = "x", xaxt = "n", las = 1,
       xlab = expression(alpha), ylab = "Test macro F1",
       main = if (p == "probs") "f_AI = LLM probabilities" else "f_AI = LLM most likely class")
  x_axis()
  for (s in seq_len(N_SPLITS)) {
    d <- res[res$prior == p & res$split == s & res$alpha > 0, ]
    lines(d$alpha, d$macro_f1, col = adjustcolor("grey30", 0.5))
  }
  sp <- summ[summ$prior == p & summ$alpha > 0, ]
  lines(sp$alpha, sp$macro_f1_mean, lwd = 3, col = if (p == "probs") COL_P else COL_A)
  legend("topleft", bty = "n", cex = 1.1, legend = c("One split", "Mean over splits"),
         lty = 1, lwd = c(1, 3), col = c("grey30", if (p == "probs") COL_P else COL_A))
}
invisible(dev.off())

cat(sprintf("\nBest mean macro F1: probabilities %.3f at alpha = %s, most likely class %.3f at alpha = %s, alpha = 0 %.3f\n",
            sp_p$macro_f1_mean[bp], sp_p$alpha[bp], sp_a$macro_f1_mean[ba], sp_a$alpha[ba],
            sp_p$macro_f1_mean[sp_p$alpha == 0]))
cat("Saved tables and figures in", PB_DIR, "\n")
