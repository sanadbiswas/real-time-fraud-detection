"""The drift check must stay quiet on normal data and react to a change."""

import numpy as np
import pytest

from fraud_detection.drift import DriftMonitor, DriftReference, psi


@pytest.fixture
def reference():
    rng = np.random.default_rng(0)
    return DriftReference.fit(
        ["a", "b"], rng.normal(size=(5_000, 2)), rng.random(5_000)
    )


def test_psi_is_zero_for_equal_shares():
    shares = np.array([0.2, 0.3, 0.5])
    assert psi(shares, shares) == 0


def test_same_distribution_is_stable(reference):
    rng = np.random.default_rng(1)
    report = reference.report(rng.normal(size=(5_000, 2)), rng.random(5_000))
    assert report["status"] == "stable"


def test_shifted_feature_asks_for_retraining(reference):
    rng = np.random.default_rng(1)
    values = rng.normal(size=(5_000, 2)) + [2, 0]
    report = reference.report(values, rng.random(5_000))
    assert report["status"] == "retrain"
    assert list(report["largest_drift"]) == ["a"]


def test_missing_values_count_as_drift(reference):
    rng = np.random.default_rng(1)
    values = rng.normal(size=(5_000, 2))
    values[:2_500, 1] = np.nan
    assert "b" in reference.report(values, rng.random(5_000))["largest_drift"]


def test_monitor_waits_for_enough_payments(reference):
    monitor = DriftMonitor(reference)
    monitor.add(np.zeros((1, 2)), 0.5)
    assert monitor.report() == {"status": "collecting", "rows": 1}
