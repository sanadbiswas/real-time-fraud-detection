"""The dollar cost of alert rules, and the choice of the cheapest rule.

What each outcome costs:

==================  ==============================
Fraud, no alert     the amount plus a chargeback fee
Any alert           a fixed review cost
Good, no alert      nothing
==================  ==============================

We assume that a review always stops the fraud.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np

from fraud_detection.config import ALERT_COST, CHARGEBACK_FEE

RuleName = Literal["probability", "expected_loss"]


def expected_loss(probability: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Return the dollars that we expect to lose if we do not check the payment."""
    return probability * (amount + CHARGEBACK_FEE)


@dataclass(frozen=True)
class Policy:
    """An alert rule: raise an alert if the score is at least the threshold.

    ``probability`` uses one probability cutoff for every payment.
    ``expected_loss`` uses dollars, so a $2,000 payment needs a much lower fraud
    probability to be checked than a $5 payment.
    """

    rule: RuleName
    threshold: float

    def score(self, probability: np.ndarray, amount: np.ndarray) -> np.ndarray:
        """Return the number that is compared with the threshold."""
        if self.rule == "expected_loss":
            return expected_loss(probability, amount)
        return probability

    def alerts(self, probability: np.ndarray, amount: np.ndarray) -> np.ndarray:
        """Return True for each payment that needs a review."""
        return self.score(probability, amount) >= self.threshold

    def save(self, path: Path) -> None:
        """Write the policy as JSON."""
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a policy that ``save`` wrote."""
        return cls(**json.loads(path.read_text()))


def row_costs(
    fraud: np.ndarray,
    amount: np.ndarray,
    alerts: np.ndarray,
    alert_cost: float = ALERT_COST,
) -> np.ndarray:
    """Return the cost of each payment in dollars."""
    missed = (fraud == 1) & ~alerts
    return np.where(missed, amount + CHARGEBACK_FEE, 0.0) + alert_cost * alerts


def cost_curve(
    score: np.ndarray,
    fraud: np.ndarray,
    amount: np.ndarray,
    alert_cost: float = ALERT_COST,
) -> tuple[np.ndarray, np.ndarray]:
    """Return every possible threshold (highest first) and its total cost.

    Lowering the threshold past one payment adds one alert, and saves the loss if that
    payment is a fraud. One sort and one running sum therefore cover all thresholds.
    """
    order = np.argsort(-score, kind="stable")
    loss = np.where(fraud == 1, amount + CHARGEBACK_FEE, 0.0)[order]
    cost = loss.sum() + np.cumsum(alert_cost - loss)
    # Payments with the same score get the same decision, so keep the last of each.
    last = np.append(np.diff(score[order]) != 0, True)
    # Infinity means "never raise an alert".
    thresholds = np.append(np.inf, score[order][last])
    return thresholds, np.append(loss.sum(), cost[last])


def best_policy(
    probability: np.ndarray,
    fraud: np.ndarray,
    amount: np.ndarray,
    alert_cost: float = ALERT_COST,
    rules: tuple[RuleName, ...] = ("probability", "expected_loss"),
) -> tuple[Policy, float]:
    """Return the cheapest policy and its total cost."""
    options = []
    for rule in rules:
        score = Policy(rule, 0.0).score(probability, amount)
        thresholds, costs = cost_curve(score, fraud, amount, alert_cost)
        i = int(np.argmin(costs))
        options.append((Policy(rule, float(thresholds[i])), float(costs[i])))
    return min(options, key=lambda option: option[1])
