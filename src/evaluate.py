"""Step 4: score the models on the test period and make the plots.

Outputs in results/:
  metrics.csv / metrics.md       one row per model
  yesterday_gain.csv             AUC gained by adding yesterday's score
  permutation_importance.csv     which features the best tree model relies on
  roc_curves.png                 ROC curve of each model on the test period
  permutation_importance.png     bar chart of the importance table
  cloud_layers.png               good sunset rate by low, mid and high cloud

Run from the project root:  python -m src.evaluate
"""

import joblib
import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from src import config
from src.train import load_data, time_split

MODEL_NAMES = ["constant", "humidity_logistic", "yesterday_logistic", "logistic_all",
               "random_forest_weather", "random_forest", "gradient_boosting"]
PRETTY = {
    "constant": "Constant (base rate)",
    "humidity_logistic": "Logistic, humidity only",
    "yesterday_logistic": "Logistic, yesterday only",
    "logistic_all": "Logistic, all features",
    "random_forest_weather": "Random forest, weather only",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}
# Models drawn on the ROC plot. The weather-only forest is left off to keep
# the plot readable; its numbers are in the metrics table.
ROC_MODELS = ["humidity_logistic", "yesterday_logistic", "logistic_all",
              "random_forest", "gradient_boosting"]
# Plot colours: a fixed, colourblind checked order (blue, orange, aqua, yellow, magenta).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def bootstrap_auc_ci(y, p, n_boot=1000, seed=config.RANDOM_STATE):
    """95 percent interval for AUC by resampling test days with replacement."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():  # need both classes to compute AUC
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def paired_auc_gain(y, p_with, p_without, n_boot=1000, seed=config.RANDOM_STATE):
    """AUC of one model minus another, with a 95 percent bootstrap interval.

    Both models are scored on the SAME resampled days each time ("paired"),
    which gives a much tighter interval for the difference than comparing
    the two separate intervals.
    """
    rng = np.random.default_rng(seed)
    y, p_with, p_without = map(np.asarray, (y, p_with, p_without))
    gains = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        gains.append(roc_auc_score(y[idx], p_with[idx]) - roc_auc_score(y[idx], p_without[idx]))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return roc_auc_score(y, p_with) - roc_auc_score(y, p_without), lo, hi


def top_decile_rate(y, p):
    """Share of good sunsets among the 10 percent of days the model rates highest."""
    cutoff = np.quantile(p, 0.9)
    return y[p >= cutoff].mean()


def compute_metrics(preds, walk_forward):
    y = preds[config.TARGET].to_numpy()
    rows = []
    for name in MODEL_NAMES:
        p = preds[f"p_{name}"].to_numpy()
        lo, hi = bootstrap_auc_ci(y, p)
        rows.append({
            "model": name,
            "test_auc": roc_auc_score(y, p),
            "auc_ci_low": lo,
            "auc_ci_high": hi,
            "average_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p),
            "spearman_vs_score": spearmanr(p, preds[config.SCORE]).statistic if np.unique(p).size > 1 else np.nan,
            "top10pct_good_rate": top_decile_rate(y, p) if np.unique(p).size > 1 else y.mean(),
            "walk_forward_mean_auc": walk_forward[name].mean(),
        })
    return pd.DataFrame(rows)


def markdown_table(df):
    """A plain Markdown table, so we do not need an extra package."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def style(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)


def plot_roc(preds, metrics, path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    y = preds[config.TARGET]
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1.2, label="Chance (AUC 0.50)")
    for color, name in zip(COLORS, ROC_MODELS):
        fpr, tpr, _ = roc_curve(y, preds[f"p_{name}"])
        auc = metrics.set_index("model").loc[name, "test_auc"]
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{PRETTY[name]} (AUC {auc:.2f})")
    ax.set_xlabel("False positive rate", color=INK_2)
    ax.set_ylabel("True positive rate", color=INK_2)
    ax.set_title("Spotting good sunsets on unseen days (Apr to May 2016)", color=INK, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def importance_table(best_name, test):
    saved = joblib.load(config.MODELS_DIR / f"{best_name}.joblib")
    result = permutation_importance(
        saved["model"], test[saved["features"]], test[config.TARGET],
        scoring="roc_auc", n_repeats=30, random_state=config.RANDOM_STATE, n_jobs=config.N_JOBS,
    )
    return (pd.DataFrame({"feature": saved["features"],
                          "auc_drop_mean": result.importances_mean,
                          "auc_drop_std": result.importances_std})
            .sort_values("auc_drop_mean", ascending=False))


def plot_importance(imp, best_name, path):
    imp = imp.sort_values("auc_drop_mean")  # largest at the top of a horizontal bar chart
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.barh(imp["feature"], imp["auc_drop_mean"], xerr=imp["auc_drop_std"],
            color=COLORS[0], height=0.6, error_kw={"ecolor": INK_2, "elinewidth": 1})
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_xlabel("Drop in test AUC when the feature is shuffled", color=INK_2)
    ax.set_title(f"What the {PRETTY[best_name].lower()} relies on", color=INK, loc="left")
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cloud_layers(df, path):
    """Descriptive plot on the training period only, so the test set stays unseen."""
    bins = [-1, 10, 30, 50, 70, 90, 100]
    labels = ["0-10", "10-30", "30-50", "50-70", "70-90", "90-100"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for color, (col, name) in zip(COLORS, [("cloud_cover_low", "Low cloud"),
                                           ("cloud_cover_mid", "Mid cloud"),
                                           ("cloud_cover_high", "High cloud")]):
        rate = df.groupby(pd.cut(df[col], bins=bins, labels=labels), observed=False)[config.TARGET].mean()
        ax.plot(labels, rate.values * 100, marker="o", markersize=7, linewidth=2, color=color, label=name)
    ax.axhline(df[config.TARGET].mean() * 100, color="#999999", linestyle="--", linewidth=1.2,
               label="Overall rate")
    ax.set_xlabel("Cloud cover at sunset hour (percent of sky)", color=INK_2)
    ax.set_ylabel("Good sunset days (percent)", color=INK_2)
    ax.set_title("Clear low sky helps; some high cloud helps (train period)", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    preds = pd.read_csv(config.RESULTS_DIR / "test_predictions.csv", parse_dates=["date"])
    walk_forward = pd.read_csv(config.RESULTS_DIR / "walk_forward_auc.csv")
    train, test = time_split(load_data())

    metrics = compute_metrics(preds, walk_forward)
    metrics.to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    (config.RESULTS_DIR / "metrics.md").write_text(markdown_table(metrics.round(3)))
    print(metrics.round(3).to_string(index=False))

    # What does yesterday's score add? Same random forest, with and without it.
    gain, lo, hi = paired_auc_gain(preds[config.TARGET], preds["p_random_forest"],
                                   preds["p_random_forest_weather"])
    pd.DataFrame([{"comparison": "random_forest minus random_forest_weather",
                   "auc_gain": gain, "ci_low": lo, "ci_high": hi}]).to_csv(
        config.RESULTS_DIR / "yesterday_gain.csv", index=False)
    print(f"\nAUC gain from yesterday's score: {gain:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")

    # Explain the better of the two tree models on the test period.
    trees = metrics[metrics["model"].isin(["random_forest", "gradient_boosting"])]
    best_name = trees.sort_values("test_auc", ascending=False)["model"].iloc[0]
    imp = importance_table(best_name, test)
    imp.to_csv(config.RESULTS_DIR / "permutation_importance.csv", index=False)
    print(f"\npermutation importance ({best_name}):")
    print(imp.round(4).to_string(index=False))

    plot_roc(preds, metrics, config.RESULTS_DIR / "roc_curves.png")
    plot_importance(imp, best_name, config.RESULTS_DIR / "permutation_importance.png")
    plot_cloud_layers(train, config.RESULTS_DIR / "cloud_layers.png")
    print("\nplots written to", config.RESULTS_DIR)


if __name__ == "__main__":
    main()
