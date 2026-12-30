"""Cross-validated model comparison on the training split only.

Run from the project root:  python -m scripts.compare_models
Read the table, then set SELECTED in src/train.py. The test set is not used here.
"""

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from src.schema import CATEGORICAL_COLS, EXCLUDED_COLS
from src.train import (
    SEED,
    compare_models,
    drop_excluded,
    load_data,
    make_pipeline,
    split,
)


def main():
    X, y = load_data()
    X_train, _, y_train, _ = split(X, y)

    table = compare_models(drop_excluded(X_train), y_train)
    print(table.to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/cv_comparison.csv", index=False)

    # Does leaving out the sensitive columns cost accuracy? (logistic regression, same CV)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    with_sensitive = make_pipeline(
        LogisticRegression(max_iter=1000), categorical=CATEGORICAL_COLS + EXCLUDED_COLS
    )
    res = cross_validate(with_sensitive, X_train, y_train, cv=cv, scoring="roc_auc")
    print(
        f"\nlogreg WITH {EXCLUDED_COLS}: cv ROC-AUC {res['test_score'].mean():.3f} ± {res['test_score'].std():.3f}"
    )


if __name__ == "__main__":
    main()
