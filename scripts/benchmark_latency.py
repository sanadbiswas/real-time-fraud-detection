"""Measure how long the running API takes to answer.

Start the API first: ``python -m uvicorn fraud_detection.api:app``
"""

import http.client
import json
import platform
import time

import numpy as np

from fraud_detection.config import DAY, LATENCY_PATH, RANDOM_STATE
from fraud_detection.features import Encoder
from fraud_detection.history import HISTORY_FEATURES
from fraud_detection.scorer import Scorer

N_WARM_UP = 200
N_REQUESTS = 5_000


def make_payment(scorer: Scorer, rng: np.random.Generator, i: int) -> dict:
    """Return a made-up payment that fills every detail the model reads."""
    encoder: Encoder = scorer.encoder
    details = {}
    for name in scorer.accepted_details.intersection(encoder.feature_names):
        codes = encoder.codes.get(name)
        if codes is None:
            details[name] = float(rng.integers(0, 100))
        else:
            details[name] = next(iter(codes), "unknown")
    return {
        "transaction_id": str(i),
        "event_time": 200 * DAY + 10 * i,
        "amount": float(np.round(rng.lognormal(4, 1), 2)),
        "card": int(rng.integers(1_000, 1_500)),
        "address": 100,
        "card_age_days": 30,
        "details": details,
    }


def main() -> None:
    """Send the payments one after the other and save the percentiles."""
    rng = np.random.default_rng(RANDOM_STATE)
    scorer = Scorer.load()
    connection = http.client.HTTPConnection("127.0.0.1", 8000)
    times = []
    for i in range(N_WARM_UP + N_REQUESTS):
        body = json.dumps(make_payment(scorer, rng, i))
        start = time.perf_counter()
        connection.request("POST", "/score", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        response.read()
        times.append((time.perf_counter() - start) * 1_000)
        if response.status != 200:
            raise SystemExit(f"The API answered {response.status}")
    p50, p95, p99 = np.percentile(times[N_WARM_UP:], [50, 95, 99])
    result = {
        "requests": N_REQUESTS,
        "features_read_by_model": len(scorer.encoder.feature_names),
        "history_features_used": len(
            set(HISTORY_FEATURES).intersection(scorer.encoder.feature_names)
        ),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
        "setup": "one client, same machine, one request at a time",
        "machine": f"{platform.system()} {platform.machine()}",
    }
    LATENCY_PATH.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
