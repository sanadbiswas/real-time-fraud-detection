"""Fit the models, compare them on the validation period and choose the alert rule."""

import json
import logging

import matplotlib

matplotlib.use("Agg")  # draw to a file, no screen needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from fraud_detection.config import (
    ALERT_COST_SCENARIOS,
    AMOUNT,
    BEST_PARAMS_PATH,
    COST_PLOT_PATH,
    DRIFT_REFERENCE_PATH,
    ENCODER_PATH,
    MODEL_PATH,
    POLICY_PATH,
    SELECTED_FEATURES_PATH,
    VALIDATION_METRICS_PATH,
)
from fraud_detection.costs import Policy, best_policy, cost_curve, row_costs
from fraud_detection.data import load_features, split_by_time, split_xy
from fraud_detection.drift import DriftReference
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


def plot_costs(
    probability: np.ndarray, fraud: np.ndarray, amount: np.ndarray, policy: Policy
) -> None:
    """Draw the cost per 1,000 payments against the share of payments checked."""
    thousands = len(fraud) / 1_000
    fig, ax = plt.subplots(figsize=(7, 4))
    for rule, label in (
        ("probability", "Rank by fraud probability"),
        ("expected_loss", "Rank by expected loss in dollars"),
    ):
        score = Policy(rule, 0.0).score(probability, amount)
        thresholds, costs = cost_curve(score, fraud, amount)
        checked = np.searchsorted(np.sort(-score), -thresholds, side="right")
        ax.plot(100 * checked / len(fraud), costs / thousands, label=label)
    chosen = 100 * policy.alerts(probability, amount).mean()
    ax.axvline(chosen, color="gray", linestyle="--", label="Chosen rule")
    ax.set(
        xlim=(0, 20),
        ylim=(0, None),
        xlabel="Payments sent to review (%)",
        ylabel="Cost per 1,000 payments ($)",
        title="Cost on the validation period",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(COST_PLOT_PATH, dpi=150)
    plt.close(fig)


def main() -> None:
    """Compare the models, choose the rule and save what the API needs."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    selected = json.loads(SELECTED_FEATURES_PATH.read_text())
    params = json.loads(BEST_PARAMS_PATH.read_text())
    periods = split_by_time(load_features())
    periods.pop("test")  # nothing in this file may look at the test period
    X_val, y_val = split_xy(periods["validation"])
    fraud, amount = y_val.to_numpy(), X_val[AMOUNT].to_numpy(dtype=float)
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
        )

    # 2. The simple baseline, on the selected features.
    X_train, y_train = split_xy(pd.concat([periods["fit"], periods["tune"]]))
    logistic = build_logistic().fit(encoder.transform(X_train), y_train)
    log_model(
        "Logistic regression, selected features",
        logistic.predict_proba(encoded)[:, 1],
        n_features=len(selected),
    )

    # 3. The alert rule. `model` is now the one with the selected features.
    policy, _ = best_policy(probability, fraud, amount)
    thousands = len(fraud) / 1_000
    metrics["policy"] = {
        "rule": policy.rule,
        "threshold": policy.threshold,
        "alert_rate": float(policy.alerts(probability, amount).mean()),
        "mean_probability": float(probability.mean()),
        "fraud_rate": float(fraud.mean()),
    }
    never = np.zeros(len(fraud), dtype=bool)
    metrics["cost_per_1000"] = {"no model": row_costs(fraud, amount, never).sum()}
    for rule in ("probability", "expected_loss"):
        _, cost = best_policy(probability, fraud, amount, rules=(rule,))
        metrics["cost_per_1000"][f"best {rule} rule"] = cost
    half = row_costs(fraud, amount, probability >= 0.5).sum()
    metrics["cost_per_1000"]["probability >= 0.5"] = half
    metrics["cost_per_1000"] = {
        name: round(float(cost) / thousands, 2)
        for name, cost in metrics["cost_per_1000"].items()
    }
    # How much does the choice depend on our guess of the cost of an alert?
    metrics["alert_cost_scenarios"] = {}
    for alert_cost in ALERT_COST_SCENARIOS:
        option, cost = best_policy(probability, fraud, amount, alert_cost)
        metrics["alert_cost_scenarios"][f"${alert_cost:.0f}"] = {
            "rule": option.rule,
            "threshold": round(option.threshold, 4),
            "alert_rate": round(float(option.alerts(probability, amount).mean()), 4),
            "cost_per_1000": round(cost / thousands, 2),
        }

    # 4. Save the model, the rule and the picture of a normal month.
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save_model(MODEL_PATH)
    encoder.save(ENCODER_PATH)
    policy.save(POLICY_PATH)
    DriftReference.fit(selected, encoded.to_numpy(), probability).save(
        DRIFT_REFERENCE_PATH
    )
    plot_costs(probability, fraud, amount, policy)
    VALIDATION_METRICS_PATH.write_text(json.dumps(metrics, indent=1) + "\n")
    logger.info(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
