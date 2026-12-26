| model | test_auc | auc_ci_low | auc_ci_high | average_precision | brier | spearman_vs_score | top10pct_good_rate | walk_forward_mean_auc |
|---|---|---|---|---|---|---|---|---|
| constant | 0.5 | 0.5 | 0.5 | 0.156 | 0.132 | nan | 0.156 | 0.5 |
| humidity_logistic | 0.652 | 0.595 | 0.71 | 0.236 | 0.128 | 0.373 | 0.254 | 0.649 |
| yesterday_logistic | 0.761 | 0.7 | 0.814 | 0.378 | 0.122 | 0.478 | 0.448 | 0.666 |
| logistic_all | 0.808 | 0.758 | 0.854 | 0.394 | 0.111 | 0.58 | 0.466 | 0.799 |
| random_forest_weather | 0.792 | 0.749 | 0.834 | 0.385 | 0.113 | 0.541 | 0.431 | 0.788 |
| random_forest | 0.845 | 0.808 | 0.881 | 0.475 | 0.104 | 0.596 | 0.534 | 0.808 |
| gradient_boosting | 0.813 | 0.775 | 0.852 | 0.408 | 0.112 | 0.604 | 0.448 | 0.803 |
