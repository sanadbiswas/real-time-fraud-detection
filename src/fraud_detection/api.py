"""The fraud scoring API."""

from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from fraud_detection.schemas import Decision, Explanation, Payment
from fraud_detection.scorer import Scorer

app = FastAPI(title="Real-Time Fraud Detection API", version="0.1.0")


@lru_cache
def get_scorer() -> Scorer:
    """Load the model once and keep it in memory."""
    return Scorer.load()


CurrentScorer = Annotated[Scorer, Depends(get_scorer)]


def checked_row(payment: Payment, scorer: Scorer) -> dict[str, Any]:
    """Return the payment as a row, or answer 422 if a detail cannot be used.

    A misspelled name would silently become a missing value, and the score would be
    wrong without any error. So unknown names and wrong types are refused.
    """
    known = scorer.encoder.codes
    allowed = scorer.accepted_details
    for name, value in payment.details.items():
        if name not in allowed:
            raise HTTPException(422, f"Unknown detail: {name}")
        if value is not None and isinstance(value, str) != (name in known):
            kind = "text" if name in known else "a number"
            raise HTTPException(422, f"{name} must be {kind}")
    return payment.to_row()


# The endpoints are `async def`, so they run one after the other in one thread and two
# payments can never change the card history at the same time. Each takes about a
# millisecond, so nobody waits long.


@app.get("/", include_in_schema=False)
async def home() -> RedirectResponse:
    """Send visitors of the main address to the page where they can try the API."""
    return RedirectResponse("/docs")


@app.get("/health")
async def health(scorer: CurrentScorer) -> dict[str, str]:
    """Say that the service is running and the model is loaded."""
    return {"status": "ok"}


@app.post("/score")
async def score(payment: Payment, scorer: CurrentScorer) -> Decision:
    """Score one payment and decide whether a person must check it."""
    result = scorer.score(payment.event_time, checked_row(payment, scorer))
    return Decision(
        transaction_id=payment.transaction_id,
        decision="review" if result.alert else "approve",
        fraud_probability=round(result.fraud_probability, 6),
        expected_loss=round(result.expected_loss, 2),
    )


@app.post("/explain")
async def explain(payment: Payment, scorer: CurrentScorer) -> Explanation:
    """Say which features raise the score most. Call it before ``/score``."""
    reasons = scorer.explain(payment.event_time, checked_row(payment, scorer))
    return Explanation(transaction_id=payment.transaction_id, reasons=reasons)


@app.get("/drift")
async def drift(scorer: CurrentScorer) -> dict[str, Any]:
    """Compare the latest payments with the reference month."""
    return scorer.monitor.report()
