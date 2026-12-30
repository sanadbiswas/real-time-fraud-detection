"""Show how much a random split overstates the results.

Both models use the same settings and the same payments (days 0 to 150). Only the way
of choosing the held-out rows changes. The test period is not used.
"""

import json

import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from fraud_detection.config import (
    BEST_PARAMS_PATH,
    RANDOM_STATE,
    SELECTED_FEATURES_PATH,
    SPLIT_COMPARISON_PATH,
)
from fraud_detection.data import load_features, split_by_time, split_xy
from fraud_detection.features import Encoder
from fraud_detection.model import build_xgboost

N_TREES = 500


def held_out_pr_auc(train: pd.DataFrame, held_out: pd.DataFrame) -> float:
    """Fit on one part and return the PR-AUC on the other."""
    X, y = split_xy(train)
    encoder = Encoder.fit(X).select(json.loads(SELECTED_FEATURES_PATH.read_text()))
    params = json.loads(BEST_PARAMS_PATH.read_text())
    model = build_xgboost(params, n_estimators=N_TREES).fit(encoder.transform(X), y)
    X_new, y_new = split_xy(held_out)
    return average_precision_score(
        y_new, model.predict_proba(encoder.transform(X_new))[:, 1]
    )


def main() -> None:
    """Compare the two ways of splitting."""
    periods = split_by_time(load_features())
    past = pd.concat([periods["fit"], periods["tune"]])
    future = periods["validation"]
    random_train, random_held_out = train_test_split(
        pd.concat([past, future]), test_size=len(future), random_state=RANDOM_STATE
    )
    result = {
        "time_split_pr_auc": round(held_out_pr_auc(past, future), 4),
        "random_split_pr_auc": round(held_out_pr_auc(random_train, random_held_out), 4),
    }
    SPLIT_COMPARISON_PATH.write_text(json.dumps(result, indent=1) + "\n")
    print(result)


if __name__ == "__main__":
    main()
