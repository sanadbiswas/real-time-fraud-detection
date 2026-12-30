"""The history features must use the past only."""

import pytest

from fraud_detection.config import DAY, HOUR
from fraud_detection.history import CardHistory, card_key

KEY = (1, 2, 3)


def test_first_payment_has_no_past():
    features = CardHistory().features(KEY, 0, 50)
    assert features["hist_count_7d"] == 0
    assert features["hist_seconds_since_last"] is None


def test_current_payment_is_not_counted():
    history = CardHistory()
    history.add(KEY, 0, 100)
    features = history.features(KEY, 60, 300)
    assert features["hist_count_1h"] == 1
    assert features["hist_amount_24h"] == 100
    assert features["hist_seconds_since_last"] == 60
    assert features["hist_amount_vs_average"] == 3


def test_old_payments_leave_each_window():
    history = CardHistory()
    history.add(KEY, 0, 100)
    features = history.features(KEY, 2 * HOUR, 100)
    assert (features["hist_count_1h"], features["hist_count_24h"]) == (0, 1)
    features = history.features(KEY, 2 * DAY, 100)
    assert (features["hist_count_24h"], features["hist_count_7d"]) == (0, 1)


def test_cards_do_not_mix():
    history = CardHistory()
    history.add(KEY, 0, 100)
    assert history.features((9, 9, 9), 1, 100)["hist_count_1h"] == 0


def test_card_key_is_the_same_on_a_later_day():
    assert card_key(10 * DAY, 5, 7, 3) == card_key(14 * DAY, 5, 7, 7)


@pytest.mark.parametrize("card, age", [(None, 3), (float("nan"), 3), (5, None)])
def test_unknown_card_has_no_key(card, age):
    assert card_key(DAY, card, 7, age) is None
