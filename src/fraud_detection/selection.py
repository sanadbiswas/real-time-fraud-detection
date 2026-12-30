"""Choose features with the target-permutation test."""

import json
import logging

import numpy as np
import pandas as pd
from xgb_feature_significance import REAL_DATA_XGB_PARAMS, target_permutation_test

from fraud_detection.config import (
    ALPHA,
    N_PERMUTATIONS,
    RANDOM_STATE,
    SELECTED_FEATURES_PATH,
    SELECTION_ROWS,
)
from fraud_detection.data import load_features, split_by_time, split_xy
from fraud_detection.features import Encoder

logger = logging.getLogger(__name__)


def select_features(
    X: pd.DataFrame, y: pd.Series, n_permutations: int = N_PERMUTATIONS
) -> list[str]:
    """Keep the features whose importance is larger than after shuffling the labels."""
    result = target_permutation_test(
        X,
        y,
        task="classification",
        params=REAL_DATA_XGB_PARAMS,
        n_permutations=n_permutations,
        random_state=RANDOM_STATE,
        verbose=True,
    )
    # A feature that no tree uses has importance 0 in every fit and gets p = 0, which
    # looks significant. It gives the model nothing, so it is removed here.
    used = result.observed_importance > 0
    return list(X.columns[np.asarray(used & (result.p_values <= ALPHA))])


def main(n_permutations: int = N_PERMUTATIONS) -> None:
    """Run the test on a sample of the oldest period and save the kept features."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    X, y = split_xy(split_by_time(load_features())["fit"])
    sample = X.sample(min(SELECTION_ROWS, len(X)), random_state=RANDOM_STATE).index
    X, y = X.loc[sample], y.loc[sample]

    selected = select_features(Encoder.fit(X).transform(X), y, n_permutations)
    SELECTED_FEATURES_PATH.parent.mkdir(exist_ok=True)
    SELECTED_FEATURES_PATH.write_text(json.dumps(selected, indent=1) + "\n")
    logger.info("Selected %d of %d features", len(selected), X.shape[1])


if __name__ == "__main__":
    main()
