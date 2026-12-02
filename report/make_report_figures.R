# make_report_figures.R: regression figures for report/report.md, posterior bootstrap only,
# models with all covariates. Reads the saved results of regression_power_prior.R (v3 labels),
# runs nothing new.
#
# Input : regression/output_v3/single_split_grid.csv, regression/output_v3/replicates_raw.csv
# Output: report/figures/reg_alpha_path.png      mean and 90% interval against alpha, saved split
#         report/figures/reg_rmse_coverage.png   RMSE and coverage against alpha, 100 random splits
#         report/figures/reg_table.csv           numbers behind the second figure (and Table 7)
#
# Usage, from the project root: source("report/make_report_figures.R")

IN_DIR  <- file.path("regression", "output_v3")
OUT_DIR <- file.path("report", "figures")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

MODELS <- c(score_all = "Critical thinking", cgpa_all = "CGPA")
COL    <- c(`100` = "#d85a30", `300` = "#1b64be")

# ---------------------------------------------------------------------------
# 1. Saved split: posterior mean and 90% interval of the AI-hours coefficient
# ---------------------------------------------------------------------------
g <- read.csv(file.path(IN_DIR, "single_split_grid.csv"))
g <- g[g$method == "pb" & g$model %in% names(MODELS), ]
g$x <- ifelse(g$alpha == 0, 0.3, g$alpha)          # alpha = 0 drawn at the left edge of the log axis

png(file.path(OUT_DIR, "reg_alpha_path.png"), width = 1800, height = 1300, res = 160)
par(mfrow = c(2, 2), mar = c(4.2, 4.6, 2.6, 1))
for (mn in names(MODELS)) for (nk in c(100, 300)) {
  s <- g[g$model == mn & g$n_known == nk, ]
  s <- s[order(s$x), ]
  plot(s$x, s$mean, log = "x", type = "n", ylim = range(c(s$lo, s$hi, s$truth)), las = 1, xaxt = "n",
       xlab = expression(alpha), ylab = "AI-hours coefficient",
       main = sprintf("%s, n = %d", MODELS[[mn]], nk))
  axis(1, at = s$x, labels = s$alpha, cex.axis = 0.7, gap.axis = 0)
  segments(s$x, s$lo, s$x, s$hi, col = COL[[as.character(nk)]], lwd = 2)
  points(s$x, s$mean, pch = 19, col = COL[[as.character(nk)]])
  abline(h = s$truth[1], lty = 2, col = "grey30")
  abline(h = 0, col = "grey80")
}
dev.off()

# ---------------------------------------------------------------------------
# 2. 100 random splits: bias, RMSE, coverage, width and correct sign by alpha
# ---------------------------------------------------------------------------
r <- read.csv(file.path(IN_DIR, "replicates_raw.csv"))
r <- r[r$method == "pb" & r$model %in% names(MODELS), ]
r$err  <- r$mean - r$truth
r$sign <- sign(r$mean) == sign(r$truth)
base <- r[r$alpha == 0, c("rep", "model", "n_known", "err")]
names(base)[4] <- "err0"
r <- merge(r, base, by = c("rep", "model", "n_known"))

key <- unique(r[, c("model", "n_known", "alpha")])
tab <- do.call(rbind, lapply(seq_len(nrow(key)), function(i) {
  s <- r[r$model == key$model[i] & r$n_known == key$n_known[i] & r$alpha == key$alpha[i], ]
  data.frame(key[i, ], bias = mean(s$err), rmse = sqrt(mean(s$err^2)), coverage = mean(s$covers),
             width = mean(s$hi - s$lo), correct_sign = mean(s$sign),
             better_than_alpha0 = mean(abs(s$err) < abs(s$err0)))
}))
tab <- tab[order(tab$model, tab$n_known, tab$alpha), ]
write.csv(tab, file.path(OUT_DIR, "reg_table.csv"), row.names = FALSE)

png(file.path(OUT_DIR, "reg_rmse_coverage.png"), width = 1800, height = 1300, res = 160)
par(mfrow = c(2, 2), mar = c(4.2, 4.6, 2.6, 1))
for (what in c("rmse", "coverage")) for (mn in names(MODELS)) {
  s <- tab[tab$model == mn, ]
  s$x <- ifelse(s$alpha == 0, 0.3, s$alpha)
  yl <- if (what == "coverage") c(0.7, 1) else c(0, max(s$rmse))
  plot(NA, xlim = range(s$x), ylim = yl, log = "x", las = 1, xaxt = "n", xlab = expression(alpha),
       ylab = if (what == "rmse") "RMSE" else "Coverage of the 90% interval",
       main = sprintf("%s, %s", MODELS[[mn]], if (what == "rmse") "RMSE" else "coverage"))
  axis(1, at = sort(unique(s$x)), labels = sort(unique(s$alpha)), cex.axis = 0.7, gap.axis = 0)
  if (what == "coverage") abline(h = 0.9, lty = 3, col = "grey40")
  for (nk in c(100, 300)) {
    u <- s[s$n_known == nk, ]
    lines(u$x, u[[what]], type = "b", pch = 19, col = COL[[as.character(nk)]])
  }
  legend(if (what == "rmse") "topright" else "bottomright", bty = "n", cex = 0.85,
         legend = c("n = 100", "n = 300"), col = COL, pch = 19, lty = 1)
}
dev.off()

cat("Saved in", OUT_DIR, "\n")
