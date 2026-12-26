"""Step 3: fit the models with a time based split.

Models, from simplest to most flexible:
  constant            always predicts the training base rate (about 15 percent)
  humidity_logistic   logistic regression on humidity alone (Pierson's baseline)
  yesterday_logistic  logistic regression on yesterday's sunset score alone
  logistic_all        logistic regression on all features
  random_forest_weather  random forest on the weather features only
  random_forest       random forest on all features (weather plus yesterday)
  gradient_boosting   histogram gradient boosting on all features

Outputs:
  results/test_predictions.csv   predicted probabilities on the test period
  results/walk_forward_auc.csv   month by month check (train on the past only)
  models/*.joblib                fitted models, used by evaluate.py

Run from the project root:  python -m src.train
"""

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config


def one_feature_logistic():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())


def random_forest():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                               n_jobs=config.N_JOBS, random_state=config.RANDOM_STATE),
    )


def make_models():
    """Return {name: (unfitted model, list of feature columns)}."""
    rs = config.RANDOM_STATE
    return {
        "constant": (DummyClassifier(strategy="prior"), config.FEATURES),
        "humidity_logistic": (one_feature_logistic(), [config.BASELINE_FEATURE]),
        # How far does "today will be like yesterday" get on its own?
        "yesterday_logistic": (one_feature_logistic(), ["yesterday_score"]),
        "logistic_all": (
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=1000)),
            config.FEATURES,
        ),
        # Same forest twice: without and with yesterday's score, so the
        # difference shows what that one feature adds on top of the weather.
        "random_forest_weather": (random_forest(), config.WEATHER_FEATURES),
        "random_forest": (random_forest(), config.FEATURES),
        "gradient_boosting": (
            # Handles missing values on its own, so no imputer is needed.
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                           min_samples_leaf=20, random_state=rs),
            config.FEATURES,
        ),
    }


def load_data():
    df = pd.read_csv(config.PROCESSED_DIR / "dataset.csv", parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def time_split(df):
    is_train = df["date"] < pd.Timestamp(config.SPLIT_DATE)
    return df[is_train], df[~is_train]


def walk_forward(df):
    """For each month from January on: train on all earlier months, test on it.

    This checks that the holdout result is not a fluke of one split, while
    still never letting the model see the future.
    """
    rows = []
    months = df["date"].dt.to_period("M")
    for month in sorted(months.unique())[2:]:  # need at least two months to train
        train, test = df[months < month], df[months == month]
        row = {"test_month": str(month), "n_train": len(train), "n_test": len(test)}
        for name, (model, cols) in make_models().items():
            model.fit(train[cols], train[config.TARGET])
            row[name] = roc_auc_score(test[config.TARGET], model.predict_proba(test[cols])[:, 1])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    df = load_data()
    train, test = time_split(df)
    print(f"train: {len(train)} rows ({train['date'].min():%Y-%m-%d} to {train['date'].max():%Y-%m-%d})")
    print(f"test:  {len(test)} rows ({test['date'].min():%Y-%m-%d} to {test['date'].max():%Y-%m-%d})")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    preds = test[["city", "date", config.TARGET, config.SCORE]].copy()
    for name, (model, cols) in make_models().items():
        model.fit(train[cols], train[config.TARGET])
        preds[f"p_{name}"] = model.predict_proba(test[cols])[:, 1]
        joblib.dump({"model": model, "features": cols}, config.MODELS_DIR / f"{name}.joblib")
        print(f"  fitted {name:18s} test AUC = {roc_auc_score(test[config.TARGET], preds[f'p_{name}']):.3f}")
    preds.to_csv(config.RESULTS_DIR / "test_predictions.csv", index=False)

    wf = walk_forward(df)
    wf.to_csv(config.RESULTS_DIR / "walk_forward_auc.csv", index=False)
    print("\nwalk forward AUC by test month:")
    print(wf.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
