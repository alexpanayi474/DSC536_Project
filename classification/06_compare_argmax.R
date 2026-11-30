# 06_compare_argmax.R: AI prior built from the full LLM probabilities (04)
# against the paper's version with only the most probable class (04b).
# Both runs use the same splits, alphas and B, so differences are paired
# within each split.
#
# Input : classification/results/posterior_bootstrap/results_raw.csv
#         classification/results/posterior_bootstrap_argmax/results_raw.csv
# Output: classification/results/compare_argmax/
#   compare_by_alpha.csv     mean over splits for both versions, paired
#                            difference (probabilities minus argmax), number
#                            of splits where probabilities win, paired t-test p
#   per_class_f1.csv         mean F1 per class for both versions
#   fig_compare_argmax.png   macro F1 and log loss against alpha
#
# Usage, from the project root: source("classification/06_compare_argmax.R")

RES     <- file.path("classification", "results")
OUT_DIR <- file.path(RES, "compare_argmax")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

prob <- read.csv(file.path(RES, "posterior_bootstrap", "results_raw.csv"))
amax <- read.csv(file.path(RES, "posterior_bootstrap_argmax", "results_raw.csv"))
d <- merge(prob, amax, by = c("split", "alpha"), suffixes = c("_prob", "_argmax"))
stopifnot(nrow(d) == nrow(prob), nrow(d) == nrow(amax))
cat("Splits:", length(unique(d$split)), " alphas:", length(unique(d$alpha)), "\n")

METRICS <- c("macro_f1", "accuracy", "log_loss")
CLASSES <- c("ACK", "BCC", "SCC", "MEL", "NEV", "SEK")
alphas  <- sort(unique(d$alpha))

paired_p <- function(x) if (sd(x) > 0) t.test(x)$p.value else NA

# ---------------------------------------------------------------------------
# 1. Mean over splits and paired difference, by alpha
# ---------------------------------------------------------------------------
cmp <- do.call(rbind, lapply(alphas, function(a) {
  s <- d[d$alpha == a, ]
  row <- data.frame(alpha = a)
  for (m in METRICS) {
    x <- s[[paste0(m, "_prob")]]; y <- s[[paste0(m, "_argmax")]]
    diff <- x - y
    row[[paste0(m, "_prob")]]   <- mean(x)
    row[[paste0(m, "_argmax")]] <- mean(y)
    row[[paste0(m, "_diff")]]   <- mean(diff)
    # for log loss lower is better
    row[[paste0(m, "_prob_wins")]] <- if (m == "log_loss") sum(diff < 0) else sum(diff > 0)
    row[[paste0(m, "_p")]]      <- paired_p(diff)
  }
  row
}))
write.csv(cmp, file.path(OUT_DIR, "compare_by_alpha.csv"), row.names = FALSE)

show <- cmp[, c("alpha", "macro_f1_prob", "macro_f1_argmax", "macro_f1_prob_wins", "macro_f1_p",
                "log_loss_prob", "log_loss_argmax", "log_loss_prob_wins")]
show[-1] <- lapply(show[-1], function(x) round(x, 3))
cat("\nProbabilities against argmax (wins out of", length(unique(d$split)), "splits):\n")
print(show, row.names = FALSE)

best_p <- cmp$alpha[which.max(cmp$macro_f1_prob)]
best_a <- cmp$alpha[which.max(cmp$macro_f1_argmax)]
cat(sprintf("\nBest mean macro F1: probabilities %.3f at alpha = %s, argmax %.3f at alpha = %s\n",
            max(cmp$macro_f1_prob), best_p, max(cmp$macro_f1_argmax), best_a))

# ---------------------------------------------------------------------------
# 2. F1 per class
# ---------------------------------------------------------------------------
pc <- do.call(rbind, lapply(alphas, function(a) {
  s <- d[d$alpha == a, ]
  row <- data.frame(alpha = a)
  for (k in CLASSES) {
    row[[paste0(k, "_prob")]]   <- mean(s[[paste0("f1_", k, "_prob")]])
    row[[paste0(k, "_argmax")]] <- mean(s[[paste0("f1_", k, "_argmax")]])
  }
  row
}))
write.csv(pc, file.path(OUT_DIR, "per_class_f1.csv"), row.names = FALSE)

# ---------------------------------------------------------------------------
# 3. Figure: macro F1 and log loss against alpha
# ---------------------------------------------------------------------------
COL_P <- "#1b64be"; COL_A <- "#d85a30"
draw <- function() {
  par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1))
  for (m in c("macro_f1", "log_loss")) {
    keep <- cmp$alpha > 0
    x  <- cmp$alpha[keep]
    yp <- cmp[[paste0(m, "_prob")]][keep]
    ya <- cmp[[paste0(m, "_argmax")]][keep]
    base <- cmp[[paste0(m, "_prob")]][cmp$alpha == 0]
    yl <- range(c(yp, ya, base)); yl <- yl + c(-1, 1) * 0.08 * diff(yl)
    plot(x, yp, log = "x", type = "b", pch = 19, col = COL_P, ylim = yl, las = 1,
         xlab = expression(alpha),
         ylab = if (m == "macro_f1") "Macro F1 (test)" else "Log loss (test)",
         main = if (m == "macro_f1") "Macro F1, mean over splits" else "Log loss, mean over splits")
    lines(x, ya, type = "b", pch = 17, col = COL_A)
    abline(h = base, lty = 2, col = "grey40")
    legend(if (m == "macro_f1") "topleft" else "bottomleft", bty = "n", cex = 0.85,
           legend = c("LLM probabilities", "LLM argmax (paper)", "alpha = 0, no LLM"),
           col = c(COL_P, COL_A, "grey40"), pch = c(19, 17, NA), lty = c(1, 1, 2))
  }
}
png(file.path(OUT_DIR, "fig_compare_argmax.png"), width = 1700, height = 750, res = 150)
draw()
dev.off()
draw()

cat("\nSaved in", OUT_DIR, "\n")
