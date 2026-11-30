# Inference summary, split 1, alpha = 178

Posterior draws: 200. Prior draws: 1000. Contrasts are each class against BCC (250 contrasts: 50 features, 5 classes).

Contrasts whose 95% interval excludes 0:

* prior (AI rows only): 6 of 250
* posterior with the AI prior (alpha = 178): 17 of 250
* posterior without the AI prior (alpha = 0): 175 of 250

## The 8 most important features

Features are ranked by the largest absolute value of posterior mean divided by posterior sd over the five contrasts. The table gives the strongest contrast of each feature.

| Feature | Contrast | Posterior mean | 95% interval | Odds ratio | Largest abs(mean/sd) | Same at alpha = 0 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| elevation_False | ACK vs BCC | 2.25 | 1.09 to 3.62 | 9.49 | 3.64 | 9.61 |
| age | NEV vs BCC | -1.35 | -2.18 to -0.61 | 0.26 | 3.09 | 10.94 |
| region_HAND | SCC vs BCC | 4.33 | 1.44 to 7.54 | 75.75 | 2.80 | 5.83 |
| region_ABDOMEN | NEV vs BCC | 6.51 | 1.59 to 10.73 | 670.81 | 2.79 | 5.28 |
| region_BACK | NEV vs BCC | 3.17 | 0.85 to 5.97 | 23.87 | 2.52 | 4.56 |
| grew_False | ACK vs BCC | 1.96 | 0.38 to 3.50 | 7.12 | 2.51 | 7.93 |
| region_FOOT | SCC vs BCC | 4.74 | 0.48 to 8.44 | 114.49 | 2.42 | 4.27 |
| changed_True | MEL vs BCC | 2.19 | 0.50 to 4.26 | 8.94 | 2.38 | 6.18 |

![Posterior means and 95% credible intervals for the most important features](fig_forest_top.png)

The intervals in the figure are shown for these 8 features only, the most important by the ranking above. The intervals for all features are in `coef_summary.csv`, and `fig_forest.png` shows the chosen covariates of the script.

