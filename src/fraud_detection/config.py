"""Project-wide constants."""

from pathlib import Path

# --- Files -------------------------------------------------------------------
DATA_DIR = Path("data")
TRANSACTIONS_FILE = DATA_DIR / "train_transaction.csv"
IDENTITY_FILE = DATA_DIR / "train_identity.csv"

# --- Columns of the IEEE-CIS data --------------------------------------------
ID = "TransactionID"
TARGET = "isFraud"
TIME = "TransactionDT"  # seconds from a fixed, unpublished start date
AMOUNT = "TransactionAmt"  # US dollars
NON_FEATURES = [ID, TARGET, TIME]

DAY = 24 * 3_600

# --- Time split: train on the past, test on the future -----------------------
# The data covers about 182 days. Each period ends where the next one starts.
FIT_END_DAY = 90  # days before this: feature selection and model fitting
TRAIN_END_DAY = 120  # 90 to 120: tuning. The final model is fitted on 0 to 120
VALIDATION_END_DAY = 150  # 120 to 150: comparing models and choosing the threshold
# From day 150 to the end: the test period, scored once.

RANDOM_STATE = 42
