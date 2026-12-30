"""Write made-up payments with the shape of the Kaggle files.

Use this to run the whole project without a Kaggle account. The tests use it too. The
results on this data mean nothing.
"""

import numpy as np
import pandas as pd

from fraud_detection.config import (
    DATA_DIR,
    DAY,
    ID,
    IDENTITY_FILE,
    RANDOM_STATE,
    TARGET,
    TIME,
    TRANSACTIONS_FILE,
)

N_DAYS = 182


def make_sample(n_rows: int = 20_000, seed: int = RANDOM_STATE) -> None:
    """Create both files in the data folder."""
    rng = np.random.default_rng(seed)
    time = np.sort(rng.integers(DAY, (N_DAYS + 1) * DAY, n_rows))
    client = rng.integers(0, n_rows // 10, n_rows)
    first_day = rng.integers(-300, 0, client.max() + 1)[client]
    amount = np.round(rng.lognormal(4, 1, n_rows), 2)
    signal = rng.normal(size=n_rows)
    product = rng.choice(["W", "C", "H"], n_rows, p=[0.7, 0.2, 0.1])
    log_odds = -5.5 + 1.8 * signal + 1.5 * (product == "C") + 0.3 * np.log(amount)
    frame = pd.DataFrame(
        {
            ID: np.arange(n_rows) + 1_000_000,
            TARGET: (rng.random(n_rows) < 1 / (1 + np.exp(-log_odds))).astype(int),
            TIME: time,
            "TransactionAmt": amount,
            "ProductCD": product,
            "card1": 1_000 + client % 500,
            "card6": rng.choice(["debit", "credit"], n_rows),
            "addr1": np.where(rng.random(n_rows) < 0.1, np.nan, 100 + client % 50),
            "D1": time // DAY - first_day,
            "V1": signal,
            **{f"V{i}": rng.normal(size=n_rows) for i in range(2, 8)},
        }
    )
    has_identity = rng.random(n_rows) < 0.25
    identity = pd.DataFrame(
        {
            ID: frame.loc[has_identity, ID],
            "id_01": rng.normal(size=has_identity.sum()),
            "DeviceType": rng.choice(["mobile", "desktop"], has_identity.sum()),
        }
    )
    DATA_DIR.mkdir(exist_ok=True)
    frame.to_csv(TRANSACTIONS_FILE, index=False)
    identity.to_csv(IDENTITY_FILE, index=False)


if __name__ == "__main__":
    if TRANSACTIONS_FILE.exists():
        raise SystemExit(f"{TRANSACTIONS_FILE} exists and will not be replaced.")
    make_sample()
