"""Project-wide constants."""

from pathlib import Path

# --- Files -------------------------------------------------------------------
DATA_DIR = Path("data")
TRANSACTIONS_FILE = DATA_DIR / "train_transaction.csv.zip"  # pandas reads zip files
IDENTITY_FILE = DATA_DIR / "train_identity.csv.zip"
FEATURES_FILE = DATA_DIR / "features.parquet"
SELECTED_FEATURES_PATH = Path("reports/selected_features.json")
BEST_PARAMS_PATH = Path("reports/best_params.json")
VALIDATION_METRICS_PATH = Path("reports/validation_metrics.json")
TEST_METRICS_PATH = Path("reports/test_metrics.json")
SPLIT_COMPARISON_PATH = Path("reports/split_comparison.json")
LATENCY_PATH = Path("reports/latency.json")
COST_PLOT_PATH = Path("reports/cost_curve.png")

MODEL_PATH = Path("models/model.ubj")
ENCODER_PATH = Path("models/encoder.json")
POLICY_PATH = Path("models/policy.json")
DRIFT_REFERENCE_PATH = Path("models/drift_reference.json")

# --- Columns of the IEEE-CIS data --------------------------------------------
ID = "TransactionID"
TARGET = "isFraud"
TIME = "TransactionDT"  # seconds from a fixed, unpublished start date
AMOUNT = "TransactionAmt"  # US dollars
CARD = "card1"
ADDRESS = "addr1"
CARD_AGE_DAYS = "D1"  # days since the card was first seen (our reading of D1)
NON_FEATURES = [ID, TARGET, TIME]

HOUR = 3_600
DAY = 24 * HOUR

# --- Time split: train on the past, test on the future -----------------------
# The data covers about 182 days. Each period ends where the next one starts.
FIT_END_DAY = 90  # days before this: feature selection and model fitting
TRAIN_END_DAY = 120  # 90 to 120: tuning. The final model is fitted on 0 to 120
VALIDATION_END_DAY = 150  # 120 to 150: comparing models and choosing the threshold
# From day 150 to the end: the test period, scored once.

# --- Features ----------------------------------------------------------------
MIN_CATEGORY_COUNT = 100  # rarer categories share one code

# --- Feature selection -------------------------------------------------------
ALPHA = 0.10
N_PERMUTATIONS = 200
SELECTION_ROWS = 100_000  # a random sample, because the test fits 201 models

# --- Model -------------------------------------------------------------------
RANDOM_STATE = 42
N_TRIALS = 25
MAX_TREES = 2_000
EARLY_STOPPING_ROUNDS = 50

# --- Dollar costs (assumptions, change them for a real business) -------------
CHARGEBACK_FEE = 25.0  # paid to the bank for each fraud we miss, plus the amount
ALERT_COST = 10.0  # analyst time and customer friction for each alert
ALERT_COST_SCENARIOS = [5.0, 10.0, 20.0]

# --- Evaluation --------------------------------------------------------------
N_BOOTSTRAP = 1_000

# --- Drift -------------------------------------------------------------------
N_BINS = 10
PSI_WATCH = 0.10  # common rule of thumb: below 0.10 is stable
PSI_ALERT = 0.25  # above 0.25 is a large change
MAX_DRIFTED_SHARE = 0.20  # retrain if more than this share of features drifted
DRIFT_WINDOW = 5_000
MIN_DRIFT_ROWS = 500

# --- API ---------------------------------------------------------------------
N_REASONS = 5  # features named by /explain
