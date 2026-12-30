"""Load the payments, add the history features and split them by time."""

import logging

import numpy as np
import pandas as pd

from fraud_detection.config import (
    ADDRESS,
    AMOUNT,
    CARD,
    CARD_AGE_DAYS,
    DAY,
    FEATURES_FILE,
    FIT_END_DAY,
    ID,
    IDENTITY_FILE,
    NON_FEATURES,
    TARGET,
    TIME,
    TRAIN_END_DAY,
    TRANSACTIONS_FILE,
    VALIDATION_END_DAY,
)
from fraud_detection.history import CardHistory, card_key, time_features

logger = logging.getLogger(__name__)


def load_raw() -> pd.DataFrame:
    """Join the two Kaggle files and sort the payments by time.

    The Kaggle test files are not used, because their labels are not public.
    """
    transactions = pd.read_csv(TRANSACTIONS_FILE)
    identity = pd.read_csv(IDENTITY_FILE)
    # Most payments have no identity row, so keep all payments (a left join).
    frame = transactions.merge(identity, on=ID, how="left", validate="one_to_one")
    # float32 is what XGBoost uses inside, and it halves the memory. The time and
    # the amount keep full precision.
    to_shrink = frame.select_dtypes("float64").columns.drop(AMOUNT, errors="ignore")
    frame = frame.astype(dict.fromkeys(to_shrink, "float32"))
    return frame.sort_values([TIME, ID], ignore_index=True)


def add_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Replay the payments in time order and add the features the API would see."""
    history = CardHistory()
    rows = []
    columns = [TIME, AMOUNT, CARD, ADDRESS, CARD_AGE_DAYS]
    for time, amount, card, address, card_age in zip(
        *(frame[name].tolist() for name in columns), strict=True
    ):
        key = card_key(time, card, address, card_age)
        # The order matters: first look at the past, then add this payment.
        rows.append(history.features(key, time, amount) | time_features(time))
        history.add(key, time, amount)
    new = pd.DataFrame(rows, index=frame.index).astype("float32")
    return pd.concat([frame, new], axis=1)


def load_features() -> pd.DataFrame:
    """Return the payments with all features. The first call saves them to disk."""
    if not FEATURES_FILE.exists():
        logger.info("Building the features (only the first time)...")
        add_history(load_raw()).to_parquet(FEATURES_FILE)
    return pd.read_parquet(FEATURES_FILE)


def split_by_time(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split into fit, tune, validation and test periods, oldest first."""
    day = (frame[TIME] - frame[TIME].min()) // DAY
    names = np.select(
        [day < FIT_END_DAY, day < TRAIN_END_DAY, day < VALIDATION_END_DAY],
        ["fit", "tune", "validation"],
        default="test",
    )
    return {
        name: frame[names == name] for name in ("fit", "tune", "validation", "test")
    }


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the inputs from the label. The id and the raw time are not inputs."""
    return frame.drop(columns=NON_FEATURES), frame[TARGET]
