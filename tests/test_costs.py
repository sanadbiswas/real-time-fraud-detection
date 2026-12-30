"""The cost rules, checked against small cases and a brute-force search."""

import numpy as np
import pytest

from fraud_detection.costs import Policy, best_policy, row_costs


def test_cost_of_each_outcome():
    fraud = np.array([1, 1, 0, 0])
    amount = np.array([100.0, 100.0, 100.0, 100.0])
    alerts = np.array([False, True, True, False])
    costs = row_costs(fraud, amount, alerts, alert_cost=10)
    assert costs.tolist() == [125, 10, 10, 0]


def test_expected_loss_checks_large_payments_first():
    policy = Policy("expected_loss", 10.0)
    alerts = policy.alerts(np.array([0.05, 0.05]), np.array([5.0, 2_000.0]))
    assert alerts.tolist() == [False, True]


@pytest.mark.parametrize("rule", ["probability", "expected_loss"])
def test_best_policy_matches_brute_force(rule):
    rng = np.random.default_rng(0)
    probability = rng.random(300).round(2)  # rounding makes ties
    amount = rng.lognormal(4, 1, 300).round()
    fraud = (rng.random(300) < probability**3).astype(int)

    policy, cost = best_policy(probability, fraud, amount, rules=(rule,))

    scores = policy.score(probability, amount)
    brute = min(row_costs(fraud, amount, scores >= t).sum() for t in [np.inf, *scores])
    assert cost == pytest.approx(brute)
    alerts = policy.alerts(probability, amount)
    assert row_costs(fraud, amount, alerts).sum() == pytest.approx(brute)
