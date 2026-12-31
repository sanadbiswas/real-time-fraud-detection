# Real-Time Fraud Detection

[![CI](https://github.com/sanadbiswas/real-time-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/sanadbiswas/real-time-fraud-detection/actions/workflows/ci.yml)

A model and an API that decide, for each online payment, whether a person should check it. The model learns from past payments, is tested on later ones, and raises an alert when the expected loss in dollars is larger than the cost of a check.

**Try it:** [live API](https://real-time-fraud-detection-oauz.onrender.com/docs). It runs on a free plan and sleeps when nobody uses it, so the first page can take about a minute.

## Results

One final test on the last 32 days: 92,427 payments, 3.5% of them fraud. The model, the features and the alert rule were frozen before.

| Rule | Cost per 1,000 payments |
|---|---|
| Approve everything | $6,143 |
| XGBoost, alert if the fraud probability is at least 0.5 | $4,750 |
| Check the largest amounts (same number of alerts) | $4,019 |
| **XGBoost, alert by expected dollar loss** | **$2,262** |

- It saves **$3,881 per 1,000 payments** compared with no model (95% interval $3,307 to $4,472), a 63% lower cost.
- It checks 8.9% of the payments and stops 64% of the frauds, which hold 80% of the fraud dollars. One alert in four is a fraud.
- PR-AUC is **0.553** (95% interval 0.512 to 0.590). A random guess scores 0.035. ROC-AUC is 0.911.
- The API answers in **2.1 ms (p95)**, measured with one client on the same machine. The free live service is slower.

The dollar amounts depend on two assumptions: a missed fraud costs the amount plus a $25 fee, and each alert costs $10. They also assume that a check always stops the fraud.

![Cost against the share of payments checked](reports/cost_curve.png)

### Choices made on the validation period

| Model | Features | PR-AUC | ROC-AUC |
|---|---|---|---|
| XGBoost, all features | 439 | 0.615 | 0.928 |
| **XGBoost, selected features** | **119** | **0.614** | **0.930** |
| Logistic regression, selected features | 119 | 0.399 | 0.826 |

The features were selected with my [target-permutation test](https://github.com/sanadbiswas/xgboost-feature-significance): 73% fewer inputs with almost the same PR-AUC.

**A random split would have looked much better and been wrong:** PR-AUC 0.79 instead of 0.61 with the same model settings. With a random split, the model trains on payments from the same cards and days that it is tested on.

## How it works

```text
payment ──> card history ──> encoder ──> XGBoost ──> expected loss ──> approve / review
                │                                        │
          same code in training                    drift check
```

| Part | File |
|---|---|
| Time split | `src/fraud_detection/data.py` |
| Features from each card's past payments | `src/fraud_detection/history.py` |
| Permutation test for features | `src/fraud_detection/selection.py` |
| Tuning, model comparison | `tune.py`, `train.py` |
| Dollar-cost alert rule | `costs.py` |
| Final test, runs only once | `evaluate.py` |
| Drift check (PSI) | `drift.py` |
| API | `scorer.py`, `schemas.py`, `api.py` |

The API and the training use the same code for the history features. On the first 20,000 payments, the scores from the API path and from the training table were identical.

## Run the API

```bash
docker build -t fraud-api .
docker run --rm -p 8000:8000 fraud-api
```

```bash
curl http://localhost:8000/score -H "Content-Type: application/json" -d '{
  "transaction_id": "demo-1", "event_time": 1798700000, "amount": 250,
  "card": 9500, "address": 204, "card_age_days": 0,
  "details": {"ProductCD": "C", "card6": "credit"}}'
```

```json
{"transaction_id":"demo-1","decision":"review","fraud_probability":0.09695,"expected_loss":26.66}
```

The payment has a fraud probability of only 10%, but at $250 the expected loss is $27, so it is worth a $10 check. Send the same payment again and the probability rises to 14%, because the API now remembers the first one. `/explain` names the features behind a score, `/drift` compares live payments with a normal month, and `/docs` shows a page to try everything.

## Run the training

The [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) data has 590,540 card payments over six months. It is not included here. Accept the rules on Kaggle and put `train_transaction.csv.zip` and `train_identity.csv.zip` into `data/`. They do not need to be unpacked. Without a Kaggle account, `python scripts/make_sample_data.py` writes made-up payments with the same shape.

```bash
pip install -r requirements-dev.txt
pip install -e .
python -m fraud_detection.selection   # 201 model fits
python -m fraud_detection.tune        # 25 trials
python -m fraud_detection.train
python -m pytest
```

## Limits

- The card history is in the memory of one process. It is empty after a restart. Several servers would need a shared store such as Redis.
- The data has no card number. Cards are recognised by their group, address and first day, which is good but not perfect.
- The model trains on labels up to the day before validation. In real life, fraud reports arrive weeks later.
- PR-AUC changed from week to week in the test (0.48 to 0.61) while the drift check stayed quiet. Drift in the inputs is an early warning, not a replacement for checking against real labels.
