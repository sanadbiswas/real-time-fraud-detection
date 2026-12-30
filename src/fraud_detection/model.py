"""Build and fit the XGBoost and logistic regression models."""

from typing import Any

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud_detection.config import EARLY_STOPPING_ROUNDS, MAX_TREES, RANDOM_STATE


def build_xgboost(params: dict[str, Any], **overrides: Any) -> XGBClassifier:  # noqa: ANN401
    """Build XGBoost.

    There is no oversampling and no class weight on purpose. Both raise the predicted
    probabilities far above the real fraud rate, and the dollar-cost rule needs
    probabilities that mean what they say. The rare class is handled by the metric
    (PR-AUC) and by the threshold.
    """
    settings = {
        "tree_method": "hist",
        "eval_metric": "aucpr",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    return XGBClassifier(**(settings | params | overrides))


def find_n_trees(
    params: dict[str, Any],
    fit: tuple[pd.DataFrame, pd.Series],
    tune: tuple[pd.DataFrame, pd.Series],
) -> tuple[int, float]:
    """Add trees until PR-AUC on the later period stops improving.

    Returns the number of trees and the best PR-AUC.
    """
    model = build_xgboost(
        params, n_estimators=MAX_TREES, early_stopping_rounds=EARLY_STOPPING_ROUNDS
    )
    model.fit(*fit, eval_set=[tune], verbose=False)
    return model.best_iteration + 1, float(model.best_score)


def build_logistic() -> Pipeline:
    """Build the simple baseline: logistic regression on the same inputs."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=500),
    )
