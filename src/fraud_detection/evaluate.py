"""Score the frozen model once on the test period: the most recent payments."""

import json
import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from fraud_detection.config import (
    AMOUNT,
    DAY,
    DRIFT_REFERENCE_PATH,
    ENCODER_PATH,
    MODEL_PATH,
    N_BOOTSTRAP,
    POLICY_PATH,
    RANDOM_STATE,
    TEST_METRICS_PATH,
    TIME,
)
from fraud_detection.costs import Policy, row_costs
from fraud_detection.data import load_features, split_by_time, split_xy
from fraud_detection.drift import DriftReference
from fraud_detection.features import Encoder

logger = logging.getLogger(__name__)


def day_bootstrap(
    metric: Callable[[np.ndarray], float], day: np.ndarray
) -> list[float]:
    """Return a 95% interval by resampling whole days.

    Payments of one day are related: one stolen card can cause many of them. Drawing
    single rows would ignore that and give an interval that is too narrow.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    rows_by_day = [np.flatnonzero(day == d) for d in np.unique(day)]
    values = []
    for _ in range(N_BOOTSTRAP):
        drawn = rng.integers(0, len(rows_by_day), len(rows_by_day))
        values.append(metric(np.concatenate([rows_by_day[i] for i in drawn])))
    return np.round(np.percentile(values, [2.5, 97.5]), 4).tolist()


def main() -> None:
    """Run the final test and save the numbers."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if TEST_METRICS_PATH.exists():
        raise SystemExit(
            f"{TEST_METRICS_PATH} exists: the test period was already used. Testing "
            "again after a change would turn it into a second validation period."
        )
    test = split_by_time(load_features())["test"]
    X, y = split_xy(test)
    fraud, amount = y.to_numpy(), X[AMOUNT].to_numpy(dtype=float)
    day = (test[TIME] // DAY).to_numpy()

    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    policy = Policy.load(POLICY_PATH)
    encoded = Encoder.load(ENCODER_PATH).transform(X)
    probability = model.predict_proba(encoded)[:, 1].astype(float)
    alerts = policy.alerts(probability, amount)

    # A rule without a model, with the same number of alerts: check the largest amounts.
    largest = np.zeros(len(fraud), dtype=bool)
    largest[np.argsort(-amount, kind="stable")[: alerts.sum()]] = True

    costs = {
        "no_model": row_costs(fraud, amount, np.zeros(len(fraud), dtype=bool)),
        "review_largest_amounts": row_costs(fraud, amount, largest),
        "model_probability_0.5": row_costs(fraud, amount, probability >= 0.5),
        "model_cost_based_rule": row_costs(fraud, amount, alerts),
    }

    def pr_auc(rows: np.ndarray) -> float:
        return float(average_precision_score(fraud[rows], probability[rows]))

    def saved_versus(name: str) -> Callable[[np.ndarray], float]:
        gap = costs[name] - costs["model_cost_based_rule"]
        return lambda rows: float(gap[rows].mean() * 1_000)

    all_rows = np.arange(len(fraud))
    fraud_dollars = amount[fraud == 1].sum()
    metrics = {
        "payments": len(fraud),
        "days": len(np.unique(day)),
        "fraud_rate": round(float(fraud.mean()), 4),
        "pr_auc": round(pr_auc(all_rows), 4),
        "pr_auc_95_interval": day_bootstrap(pr_auc, day),
        "roc_auc": round(float(roc_auc_score(fraud, probability)), 4),
        "alert_rate": round(float(alerts.mean()), 4),
        "precision": round(float(fraud[alerts].mean()), 4),
        "recall_payments": round(float(alerts[fraud == 1].mean()), 4),
        "recall_dollars": round(
            float(amount[(fraud == 1) & alerts].sum() / fraud_dollars), 4
        ),
        "cost_per_1000": {
            name: round(float(cost.mean() * 1_000), 2) for name, cost in costs.items()
        },
        "saved_per_1000_versus": {
            name: {
                "dollars": round(saved_versus(name)(all_rows), 2),
                "95_interval": day_bootstrap(saved_versus(name), day),
            }
            for name in costs
            if name != "model_cost_based_rule"
        },
    }

    # Week by week: does the model get worse, and does the drift check notice?
    reference = DriftReference.load(DRIFT_REFERENCE_PATH)
    week = pd.Series((day - day.min()) // 7)
    metrics["by_week"] = []
    for number, group in week.groupby(week):
        rows = group.index.to_numpy()
        drift = reference.report(encoded.to_numpy()[rows], probability[rows])
        metrics["by_week"].append(
            {
                "week": int(number) + 1,
                "payments": len(rows),
                "pr_auc": round(pr_auc(rows), 4),
                "saved_per_1000": round(saved_versus("no_model")(rows), 2),
                "score_psi": drift["score_psi"],
                "drifted_share": drift["drifted_share"],
                "status": drift["status"],
            }
        )

    TEST_METRICS_PATH.write_text(json.dumps(metrics, indent=1) + "\n")
    logger.info(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
