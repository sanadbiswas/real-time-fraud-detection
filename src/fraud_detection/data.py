"""Load the payments and split them by time."""

import numpy as np
import pandas as pd

from fraud_detection.config import (
    AMOUNT,
    DAY,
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
