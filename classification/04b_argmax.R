# 04b_argmax.R: runs 04_posterior_bootstrap.R with only the most probable LLM
# class per unlabelled patient, as in the paper's skin example (Sec. 5.1),
# instead of the full LLM probabilities. 04 itself is not changed: its code is
# read, two lines are edited in memory, and the result is run.
#
# Output: classification/results/posterior_bootstrap_argmax/
# Same splits, alphas, B and model as 04, so the two runs can be compared
# split by split.
#
# Usage, from the project root: source("classification/04b_argmax.R")
#   Quick test first: Sys.setenv(PB_QUICK = "1"), then Sys.setenv(PB_QUICK = "")

code <- readLines("classification/04_posterior_bootstrap.R")

i <- grep('OUT_DIR   <- file.path("classification", "results", "posterior_bootstrap")', code, fixed = TRUE)
j <- grep("P_all <- P_all / rowSums(P_all)", code, fixed = TRUE)
stopifnot(length(i) == 1, length(j) == 1)   # fails if these lines change in 04

code[i] <- sub('"posterior_bootstrap")', '"posterior_bootstrap_argmax")', code[i], fixed = TRUE)
# one hot on the most probable class, ties at random
code <- append(code, 'set.seed(SEED); P_all <- diag(K)[max.col(P_all, ties.method = "random"), ]', after = j)

eval(parse(text = code))
