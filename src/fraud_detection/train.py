"""Fit the models and compare them on the validation period."""

import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from fraud_detection.config import (
    BEST_PARAMS_PATH,
    ENCODER_PATH,
    MODEL_PATH,
    SELECTED_FEATURES_PATH,
    VALIDATION_METRICS_PATH,
)
from fraud_detection.data import load_features, split_by_time, split_xy
from fraud_detection.features import Encoder
from fraud_detection.model import build_logistic, build_xgboost, find_n_trees

logger = logging.getLogger(__name__)


def train_xgboost(
    names: list[str], params: dict[str, float], periods: dict[str, pd.DataFrame]
) -> tuple[XGBClassifier, Encoder]:
    """Find the number of trees on the tuning period, then refit on fit + tune."""
    X_fit, y_fit = split_xy(periods["fit"])
    X_tune, y_tune = split_xy(periods["tune"])
    encoder = Encoder.fit(X_fit).select(names)
    n_trees, _ = find_n_trees(
        params, (encoder.transform(X_fit), y_fit), (encoder.transform(X_tune), y_tune)
    )
    X, y = pd.concat([X_fit, X_tune]), pd.concat([y_fit, y_tune])
    encoder = Encoder.fit(X).select(names)
    model = build_xgboost(params, n_estimators=n_trees)
    return model.fit(encoder.transform(X), y), encoder


def one_row_milliseconds(model: XGBClassifier, X: pd.DataFrame) -> float:
    """Return the median time to score one payment with the model alone."""
    booster = model.get_booster()
    booster.set_param({"nthread": 1})  # for one row, more threads only add overhead
    rows = X.head(500).to_numpy()
    times = []
    for i in range(len(rows)):
        start = time.perf_counter()
        booster.inplace_predict(rows[i : i + 1])
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1_000


def main() -> None:
    """Compare the models and save the one with the selected features."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    selected = json.loads(SELECTED_FEATURES_PATH.read_text())
    params = json.loads(BEST_PARAMS_PATH.read_text())
    periods = split_by_time(load_features())
    periods.pop("test")  # nothing in this file may look at the test period
    X_val, y_val = split_xy(periods["validation"])
    fraud = y_val.to_numpy()
    metrics: dict = {"models": {}}

    def log_model(name: str, probability: np.ndarray, **extra: float) -> None:
        scores = {
            "pr_auc": round(float(average_precision_score(fraud, probability)), 4),
            "roc_auc": round(float(roc_auc_score(fraud, probability)), 4),
        } | extra
        metrics["models"][name] = scores
        logger.info("%s on the validation period: %s", name, scores)

    # 1. XGBoost with all features, then with the selected features only.
    for name, names in (
        ("XGBoost, all features", list(X_val.columns)),
        ("XGBoost, selected features", selected),
    ):
        model, encoder = train_xgboost(names, params, periods)
        encoded = encoder.transform(X_val)
        probability = model.predict_proba(encoded)[:, 1].astype(float)
        log_model(
            name,
            probability,
            n_features=len(names),
            n_trees=model.n_estimators,
            one_row_ms=round(one_row_milliseconds(model, encoded), 3),
        )

    # 2. The simple baseline, on the selected features.
    X_train, y_train = split_xy(pd.concat([periods["fit"], periods["tune"]]))
    logistic = build_logistic().fit(encoder.transform(X_train), y_train)
    log_model(
        "Logistic regression, selected features",
        logistic.predict_proba(encoded)[:, 1],
        n_features=len(selected),
    )

    # 3. Save the model with the selected features, which is still in `model`.
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save_model(MODEL_PATH)
    encoder.save(ENCODER_PATH)
    VALIDATION_METRICS_PATH.write_text(json.dumps(metrics, indent=1) + "\n")


if __name__ == "__main__":
    main()
