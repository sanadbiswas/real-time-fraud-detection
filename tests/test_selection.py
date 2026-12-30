"""The permutation test must keep a signal and drop a column that is never used."""

import numpy as np
import pandas as pd

from fraud_detection.selection import select_features


def test_selection_keeps_signal_and_drops_constant():
    rng = np.random.default_rng(0)
    signal = rng.normal(size=1_000)
    X = pd.DataFrame({"signal": signal, "constant": 0.0})
    y = pd.Series((signal + rng.normal(size=1_000) > 0).astype(int))
    assert select_features(X, y, n_permutations=10) == ["signal"]
