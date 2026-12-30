"""The time split must keep the future out of the past."""

import sys
from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.config import ID, NON_FEATURES, TIME
from fraud_detection.data import add_history, load_raw, split_by_time, split_xy

sys.path.append(str(Path(__file__).parents[1] / "scripts"))
from make_sample_data import make_sample


@pytest.fixture
def frame(tmp_path, monkeypatch):
    """Return made-up payments, written to and read from a temporary folder."""
    monkeypatch.chdir(tmp_path)
    make_sample(n_rows=2_000)
    return load_raw()


def test_join_keeps_every_payment_once(frame):
    assert len(frame) == 2_000
    assert frame[ID].is_unique


def test_periods_do_not_overlap_and_cover_everything(frame):
    periods = split_by_time(frame)
    parts = [periods[name][TIME] for name in ("fit", "tune", "validation", "test")]
    assert sum(len(part) for part in parts) == len(frame)
    for earlier, later in zip(parts, parts[1:], strict=False):
        assert earlier.max() < later.min()


def test_label_and_time_are_not_inputs(frame):
    X, _ = split_xy(frame)
    assert not set(NON_FEATURES) & set(X.columns)


def test_history_ignores_the_future(frame):
    """Features of early payments stay the same when later payments are removed."""
    early = len(frame) // 2
    everything = add_history(frame).head(early)
    past_only = add_history(frame.head(early))
    pd.testing.assert_frame_equal(everything, past_only)
