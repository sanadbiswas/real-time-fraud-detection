"""Run everything on made-up data and check the promises that matter."""

import json

import numpy as np
import pandas as pd
import pytest

from fraud_detection import evaluate
from fraud_detection.config import (
    AMOUNT,
    MODEL_PATH,
    NON_FEATURES,
    TEST_METRICS_PATH,
    TIME,
    VALIDATION_METRICS_PATH,
)
from fraud_detection.data import load_raw, split_by_time
from fraud_detection.features import Encoder
from fraud_detection.scorer import Scorer


def test_periods_do_not_overlap(project):
    periods = split_by_time(load_raw())
    parts = [periods[name][TIME] for name in ("fit", "tune", "validation", "test")]
    for earlier, later in zip(parts, parts[1:], strict=False):
        assert earlier.max() < later.min()


def test_api_scores_equal_training_scores(project):
    """Replay payments one by one: no training-serving skew."""
    from xgboost import XGBClassifier

    from fraud_detection.config import FEATURES_FILE

    scorer = Scorer.load()
    raw = load_raw().head(1_000)
    live = [
        scorer.score(
            row[TIME], {k: v for k, v in row.items() if k not in NON_FEATURES}
        ).fraud_probability
        for row in raw.to_dict("records")
    ]
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    table = pd.read_parquet(FEATURES_FILE).head(1_000)
    batch = model.predict_proba(scorer.encoder.transform(table))[:, 1]
    np.testing.assert_allclose(live, batch, rtol=1e-5)


def test_new_and_missing_categories():
    train = pd.DataFrame({"x": ["a"] * 200 + ["b"] * 100 + ["rare"], AMOUNT: 1.0})
    encoder = Encoder.fit(train)
    new = pd.DataFrame({"x": ["a", "b", "rare", "new", None], AMOUNT: 1.0})
    codes = encoder.transform(new)["x"].tolist()
    assert codes[:4] == [0, 1, -1, -1]
    assert np.isnan(codes[4])


def test_model_beats_a_random_guess(project):
    metrics = json.loads(VALIDATION_METRICS_PATH.read_text())
    selected = metrics["models"]["XGBoost, selected features"]
    assert selected["pr_auc"] > 2 * metrics["policy"]["fraud_rate"]


def test_test_period_is_used_once(project):
    assert TEST_METRICS_PATH.exists()
    with pytest.raises(SystemExit, match="already used"):
        evaluate.main()
