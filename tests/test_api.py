"""The API: answers, input checks and card history."""

import pytest


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_main_address_opens_the_docs(client):
    answer = client.get("/", follow_redirects=False)
    assert answer.headers["location"] == "/docs"


def test_score(client, payment):
    answer = client.post("/score", json=payment)
    assert answer.status_code == 200
    body = answer.json()
    assert body["transaction_id"] == "t1"
    assert body["decision"] in {"approve", "review"}
    assert 0 <= body["fraud_probability"] <= 1


def test_strong_fraud_signal_is_reviewed(client, payment):
    payment["amount"] = 900.0
    payment["details"] = {"ProductCD": "C", "V1": 4.0}
    assert client.post("/score", json=payment).json()["decision"] == "review"


def test_score_updates_the_card_history(client, payment):
    from fraud_detection.api import get_scorer

    client.post("/score", json=payment)
    client.post("/explain", json=payment)  # must not count as a payment
    client.post("/score", json=payment | {"event_time": payment["event_time"] + 60})
    (state,) = get_scorer().history._cards.values()
    assert state.count == 2


def test_explain_names_the_signal(client, payment):
    payment["details"] = {"ProductCD": "C", "V1": 4.0}
    reasons = client.post("/explain", json=payment).json()["reasons"]
    assert next(iter(reasons)) == "V1"


@pytest.mark.parametrize(
    "change",
    [
        {"amount": -5},
        {"card": None},
        {"unknown_field": 1},
        {"details": {"V1_typo": 1.0}},
        {"details": {"V1": "text"}},
        {"details": {"ProductCD": 3.0}},
        {"details": {"hist_count_1h": 0.0}},
    ],
)
def test_bad_input_is_refused(client, payment, change):
    assert client.post("/score", json=payment | change).status_code == 422


def test_drift_waits_for_payments(client, payment):
    client.post("/score", json=payment)
    assert client.get("/drift").json() == {"status": "collecting", "rows": 1}
