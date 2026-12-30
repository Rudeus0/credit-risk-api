import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.schema import CATEGORICAL_COLS, EXCLUDED_COLS, NUMERIC_COLS, TARGET

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "credit_customers.csv"
MODEL_PATH = ROOT / "models" / "model.pkl"
META_PATH = ROOT / "models" / "model_meta.json"
RESULTS_PATH = ROOT / "results" / "metrics.json"

SEED = 42
COST_FN = (
    5  # approving an applicant who turns out bad (UCI Statlog cost matrix; verify)
)
COST_FP = 1  # rejecting an applicant who would have repaid
SELECTED = "logreg"  # set this AFTER reading the cross-validation table


def load_data(path=DATA_PATH):
    """Return all feature columns (including the excluded ones) and a 0/1 target (1 = bad)."""
    df = pd.read_csv(path)
    expected = set(NUMERIC_COLS + CATEGORICAL_COLS + EXCLUDED_COLS + [TARGET])
    if set(df.columns) != expected:
        raise ValueError(
            f"Unexpected columns. Missing: {sorted(expected - set(df.columns))}; "
            f"extra: {sorted(set(df.columns) - expected)}"
        )
    if set(df[TARGET].unique()) != {"good", "bad"}:
        raise ValueError(f"Unexpected target values: {df[TARGET].unique()}")
    y = (df[TARGET] == "bad").astype(int)
    X = df.drop(columns=[TARGET])
    return X, y


def drop_excluded(X):
    return X.drop(columns=EXCLUDED_COLS)


def make_pipeline(estimator, numeric=NUMERIC_COLS, categorical=CATEGORICAL_COLS):
    transformers = [("num", StandardScaler(), list(numeric))]
    if categorical:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(categorical),
            )
        )
    return Pipeline([("pre", ColumnTransformer(transformers)), ("clf", estimator)])


def candidate_pipelines():
    return {
        "baseline_numeric_logreg": make_pipeline(
            LogisticRegression(max_iter=1000), categorical=[]
        ),
        "logreg": make_pipeline(LogisticRegression(max_iter=1000)),
        "random_forest": make_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=SEED)
        ),
        "hist_gradient_boosting": make_pipeline(
            HistGradientBoostingClassifier(random_state=SEED)
        ),
    }


def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def compare_models(X_train, y_train):
    """Cross-validation on the TRAINING split only. Never touches the test set."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rows = []
    for name, pipe in candidate_pipelines().items():
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "brier": "neg_brier_score"},
        )
        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": res["test_roc_auc"].mean(),
                "cv_roc_auc_std": res["test_roc_auc"].std(),
                "cv_brier_mean": -res["test_brier"].mean(),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("cv_roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )


def expected_cost(y_true, proba, threshold):
    """Cost of predicting 'bad' (reject) when proba >= threshold."""
    y_true = np.asarray(y_true)
    reject = np.asarray(proba) >= threshold
    fn = int(((~reject) & (y_true == 1)).sum())
    fp = int((reject & (y_true == 0)).sum())
    return COST_FN * fn + COST_FP * fp


def choose_threshold(y_train, oof_proba):
    grid = np.linspace(0.05, 0.95, 91)
    costs = [expected_cost(y_train, oof_proba, t) for t in grid]
    return float(grid[int(np.argmin(costs))])


def trivial_costs(y_true):
    y_true = np.asarray(y_true)
    return {
        "approve_everyone": COST_FN * int(y_true.sum()),
        "reject_everyone": COST_FP * int((y_true == 0).sum()),
    }


def bootstrap_ci(y_true, proba, threshold, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y_true), np.asarray(proba)
    aucs, recalls = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb, pb = y[idx], p[idx]
        if yb.min() == yb.max():
            continue
        aucs.append(roc_auc_score(yb, pb))
        recalls.append(((pb >= threshold) & (yb == 1)).sum() / (yb == 1).sum())
    lo, hi = 2.5, 97.5
    return {
        "roc_auc_95ci": [
            float(np.percentile(aucs, lo)),
            float(np.percentile(aucs, hi)),
        ],
        "recall_95ci": [
            float(np.percentile(recalls, lo)),
            float(np.percentile(recalls, hi)),
        ],
    }


def evaluate(pipe, X_test, y_test, threshold):
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = proba >= threshold
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    frac_pos, mean_pred = calibration_curve(
        y_test, proba, n_bins=5, strategy="quantile"
    )
    cost_model = expected_cost(y_test, proba, threshold)
    cost_default = expected_cost(y_test, proba, 0.5)
    trivial = trivial_costs(y_test)
    return {
        "n_test": int(len(y_test)),
        "n_bad_test": int(np.sum(y_test)),
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "brier": float(brier_score_loss(y_test, proba)),
        "recall_bad": float(tp / (tp + fn)),
        "precision_bad": float(tp / (tp + fp)) if (tp + fp) else None,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "cost_at_threshold": cost_model,
        "cost_at_0.5": cost_default,
        "cost_trivial": trivial,
        "best_trivial_cost": min(trivial.values()),
        "calibration_bins": [
            {"mean_predicted": float(m), "observed_bad_rate": float(f)}
            for m, f in zip(mean_pred, frac_pos)
        ],
        **bootstrap_ci(y_test, proba, threshold),
    }


def run_training(
    selected=SELECTED,
    model_path=MODEL_PATH,
    meta_path=META_PATH,
    results_path=RESULTS_PATH,
):
    X, y = load_data()
    X = drop_excluded(X)
    X_train, X_test, y_train, y_test = split(X, y)

    pipe = candidate_pipelines()[selected]
    oof = cross_val_predict(
        pipe,
        X_train,
        y_train,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        method="predict_proba",
    )[:, 1]
    threshold = choose_threshold(y_train, oof)

    pipe.fit(X_train, y_train)
    test_metrics = evaluate(pipe, X_test, y_test, threshold)

    baseline = candidate_pipelines()["baseline_numeric_logreg"].fit(X_train, y_train)
    baseline_auc = float(roc_auc_score(y_test, baseline.predict_proba(X_test)[:, 1]))

    meta = {
        "model_version": f"{selected}-{datetime.now(timezone.utc):%Y%m%d}",
        "selected_model": selected,
        "threshold": threshold,
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "sklearn_version": sklearn.__version__,
        "excluded_columns": EXCLUDED_COLS,
        "n_train": int(len(y_train)),
        "test": test_metrics,
        "baseline_numeric_test_roc_auc": baseline_auc,
    }

    for p in (model_path, meta_path, results_path):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)
    Path(meta_path).write_text(json.dumps(meta, indent=2))
    Path(results_path).write_text(json.dumps(meta, indent=2))
    return meta
