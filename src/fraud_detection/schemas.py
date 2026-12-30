"""The shape of requests and answers. pydantic checks every request against it."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.config import ADDRESS, AMOUNT, CARD, CARD_AGE_DAYS


class Payment(BaseModel):
    """One payment to score."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "transaction_id": "demo-1",
                    "event_time": 1_798_700_000,
                    "amount": 250.0,
                    "card": 9500,
                    "address": 204,
                    "card_age_days": 0,
                    "details": {"ProductCD": "C", "card6": "credit"},
                }
            ]
        },
    )

    transaction_id: str = Field(max_length=100)
    event_time: float = Field(ge=0, description="Seconds, always from the same clock")
    amount: float = Field(gt=0, description="US dollars")
    card: int = Field(description=f"Card group ({CARD} in the data)")
    address: int | None = Field(None, description=f"Billing area ({ADDRESS})")
    card_age_days: int | None = Field(
        None, ge=0, description=f"Days since the card was first seen ({CARD_AGE_DAYS})"
    )
    details: dict[str, float | str | None] = Field(
        default_factory=dict,
        description="Other columns by their name in the data. Missing ones are fine.",
    )

    def to_row(self) -> dict[str, Any]:
        """Return the payment with the column names of the training data."""
        return self.details | {
            AMOUNT: self.amount,
            CARD: self.card,
            ADDRESS: self.address,
            CARD_AGE_DAYS: self.card_age_days,
        }


class Decision(BaseModel):
    """The answer for one payment."""

    transaction_id: str
    decision: Literal["approve", "review"]
    fraud_probability: float
    expected_loss: float = Field(description="Dollars, if nobody checks the payment")


class Explanation(BaseModel):
    """The features that raise the score most."""

    transaction_id: str
    reasons: dict[str, float]
