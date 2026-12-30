"""Features from a card's past payments, updated one payment at a time.

The same class is used in training (replaying old payments in time order) and in the
live API. This prevents training-serving skew: a feature that means one thing in
training and another in production. It also prevents leakage, because the features
of a payment are computed before that payment is added.
"""

from collections import deque
from collections.abc import Hashable

from fraud_detection.config import DAY, HOUR

HISTORY_FEATURES = [
    "hist_count_1h",
    "hist_count_24h",
    "hist_count_7d",
    "hist_amount_24h",
    "hist_seconds_since_last",
    "hist_amount_vs_average",
]


TIME_FEATURES = ["hour_of_day", "day_of_week"]


def time_features(time: float) -> dict[str, float]:
    """Return the hour (0-23) and a day-of-week number (0-6)."""
    return {
        "hour_of_day": float(time // HOUR % 24),
        "day_of_week": float(time // DAY % 7),
    }


def card_key(
    time: float, card: float | None, address: float | None, card_age: float | None
) -> Hashable | None:
    """Return an identifier for one card, or None if it cannot be identified.

    The data has no card number, and ``card1`` alone is shared by many cards. The day
    a card was first seen (today minus its age) stays the same for every payment, so
    together with ``card1`` and the address it separates the cards well.
    """
    if _missing(card) or _missing(card_age):
        return None
    first_seen_day = int(time // DAY) - int(card_age)
    return (int(card), None if _missing(address) else int(address), first_seen_day)


def _missing(value: float | None) -> bool:
    """Say whether a value is None or NaN (only NaN is not equal to itself)."""
    return value is None or value != value


class _Window:
    """Count and sum of the payments in the last ``length`` seconds."""

    __slots__ = ("length", "payments", "total")

    def __init__(self, length: int) -> None:
        self.length = length
        self.payments: deque[tuple[float, float]] = deque()
        self.total = 0.0

    def drop_old(self, now: float) -> None:
        """Remove the payments that are too old for this window."""
        while self.payments and self.payments[0][0] <= now - self.length:
            self.total -= self.payments.popleft()[1]
        if not self.payments:
            self.total = 0.0  # removes rounding errors that built up

    def add(self, time: float, amount: float) -> None:
        """Add one payment."""
        self.payments.append((time, amount))
        self.total += amount


class _CardState:
    """Everything we remember about one card."""

    __slots__ = ("hour", "day", "week", "count", "total", "last_time")

    def __init__(self) -> None:
        self.hour = _Window(HOUR)
        self.day = _Window(DAY)
        self.week = _Window(7 * DAY)
        self.count = 0
        self.total = 0.0
        self.last_time = 0.0


class CardHistory:
    """Remember past payments per card and turn them into features.

    The state lives in memory. With several API servers it would live in a shared
    store such as Redis, behind the same two methods.
    """

    def __init__(self) -> None:
        self._cards: dict[Hashable, _CardState] = {}

    def features(
        self, key: Hashable | None, time: float, amount: float
    ) -> dict[str, float | None]:
        """Describe the card's past, without the current payment."""
        if key is None:
            return dict.fromkeys(HISTORY_FEATURES)
        state = self._cards.get(key)
        if state is None:  # first payment that we see from this card
            return dict(
                zip(HISTORY_FEATURES, (0.0, 0.0, 0.0, 0.0, None, None), strict=True)
            )
        for window in (state.hour, state.day, state.week):
            window.drop_old(time)
        average = state.total / state.count
        return {
            "hist_count_1h": float(len(state.hour.payments)),
            "hist_count_24h": float(len(state.day.payments)),
            "hist_count_7d": float(len(state.week.payments)),
            "hist_amount_24h": state.day.total,
            "hist_seconds_since_last": max(0.0, time - state.last_time),
            "hist_amount_vs_average": amount / average if average > 0 else None,
        }

    def add(self, key: Hashable | None, time: float, amount: float) -> None:
        """Remember one payment. Call this after ``features``."""
        if key is None:
            return
        state = self._cards.setdefault(key, _CardState())
        for window in (state.hour, state.day, state.week):
            window.add(time, amount)
        state.count += 1
        state.total += amount
        state.last_time = time
