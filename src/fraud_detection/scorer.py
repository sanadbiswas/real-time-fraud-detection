"""Score one live payment. This is all the API needs, and it does not use pandas."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import xgboost as xgb

from fraud_detection.config import (
    ADDRESS,
    AMOUNT,
    CARD,
    CARD_AGE_DAYS,
    DRIFT_REFERENCE_PATH,
    ENCODER_PATH,
    MODEL_PATH,
    N_REASONS,
    POLICY_PATH,
)
from fraud_detection.costs import Policy, expected_loss
from fraud_detection.drift import DriftMonitor, DriftReference
from fraud_detection.features import Encoder
from fraud_detection.history import (
    HISTORY_FEATURES,
    TIME_FEATURES,
    CardHistory,
    card_key,
    time_features,
)


@dataclass(frozen=True)
class Score:
    """The answer for one payment."""

    fraud_probability: float
    expected_loss: float
    alert: bool


class Scorer:
    """Hold the model, the rule, the card history and the drift monitor in memory."""

    def __init__(
        self,
        booster: xgb.Booster,
        encoder: Encoder,
        policy: Policy,
        reference: DriftReference,
    ) -> None:
        self.booster = booster
        self.encoder = encoder
        self.policy = policy
        self.history = CardHistory()
        self.monitor = DriftMonitor(reference)
        # The caller may send every column except the ones with their own field in the
        # request and the ones that we compute here.
        self.accepted_details = set(encoder.input_names).difference(
            HISTORY_FEATURES, TIME_FEATURES, (AMOUNT, CARD, ADDRESS, CARD_AGE_DAYS)
        )

    @classmethod
    def load(cls) -> Self:
        """Read the files that ``train`` saved."""
        booster = xgb.Booster(model_file=MODEL_PATH)
        booster.set_param({"nthread": 1})  # one row does not need more threads
        return cls(
            booster,
            Encoder.load(ENCODER_PATH),
            Policy.load(POLICY_PATH),
            DriftReference.load(DRIFT_REFERENCE_PATH),
        )

    def _encode(self, time: float, payment: Mapping[str, Any]) -> np.ndarray:
        """Add the time and history features and encode the payment."""
        past = self.history.features(self._key(time, payment), time, payment[AMOUNT])
        return self.encoder.transform_one({**payment, **time_features(time), **past})

    @staticmethod
    def _key(time: float, payment: Mapping[str, Any]) -> object:
        names = (CARD, ADDRESS, CARD_AGE_DAYS)
        return card_key(time, *(payment.get(name) for name in names))

    def score(self, time: float, payment: Mapping[str, Any]) -> Score:
        """Score a payment, then remember it for the next ones."""
        amount = payment[AMOUNT]
        values = self._encode(time, payment)
        probability = float(self.booster.inplace_predict(values)[0])
        self.history.add(self._key(time, payment), time, amount)
        self.monitor.add(values, probability)
        return Score(
            fraud_probability=probability,
            expected_loss=float(expected_loss(probability, amount)),
            alert=bool(self.policy.alerts(probability, amount)),
        )

    def explain(self, time: float, payment: Mapping[str, Any]) -> dict[str, float]:
        """Return the features that raise the score most (SHAP values, log-odds).

        This is slower than scoring and changes nothing, so it is a separate call for
        the few payments that an analyst looks at.
        """
        values = self._encode(time, payment)
        matrix = xgb.DMatrix(values, feature_names=self.encoder.feature_names)
        # The last value is the average prediction, not a feature.
        shares = self.booster.predict(matrix, pred_contribs=True)[0, :-1]
        order = np.argsort(-shares)[:N_REASONS]
        return {
            self.encoder.feature_names[i]: round(float(shares[i]), 4)
            for i in order
            if shares[i] > 0
        }
