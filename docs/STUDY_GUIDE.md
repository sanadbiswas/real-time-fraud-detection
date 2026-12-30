# Study guide

Read this next to the code. Each part says what it does, why, and what an interviewer may ask.

## The project in 30 seconds

> I built a fraud detection service on 590,000 online payments. It trains on the past and is tested on later payments. An alert is raised by expected dollar loss, not by a fixed probability. The model runs behind a FastAPI service that remembers each card's recent payments, and it reports when live data drifts away from normal. On the last month of data it cut the cost of fraud and checks by 63% compared with no model, under stated cost assumptions.

## The numbers to remember

| Number | Meaning |
|---|---|
| 590,540 and 3.5% | payments in the data, share of fraud |
| 439 → 119 | features before and after your permutation test |
| 0.615 → 0.614 | validation PR-AUC with all and with the selected features |
| 0.553 | test PR-AUC (95% interval 0.512 to 0.590) |
| $6,143 → $2,262 | cost per 1,000 payments without a model and with it |
| $4,019 | the same number of checks, spent on the largest amounts |
| 0.79 or 0.61 | PR-AUC with a random split or a time split |
| 2.1 ms | p95 answer time, one client on the same machine |

**Why is the test PR-AUC lower than validation (0.553 and 0.614)?** The test month is further from the training data, and fraud changes with time. Validation is also a bit optimistic, because the alert rule was chosen there. Report the test number.

**Did the smaller model score faster?** We did not see a reliable difference, so do not claim it. The gain is fewer inputs to collect and to monitor.

## The path of the code

| Step | File | Command |
|---|---|---|
| 1. Load, add history features, split by time | `data.py`, `history.py` | runs inside the next steps |
| 2. Choose features | `selection.py` | `python -m fraud_detection.selection` |
| 3. Tune | `tune.py` | `python -m fraud_detection.tune` |
| 4. Compare models, choose the alert rule | `train.py`, `model.py`, `costs.py` | `python -m fraud_detection.train` |
| 5. Final test, once | `evaluate.py` | `python -m fraud_detection.evaluate` |
| 6. Serve | `scorer.py`, `schemas.py`, `api.py` | `python -m uvicorn fraud_detection.api:app` |
| 7. Watch for drift | `drift.py` | `GET /drift` |

## 1. Time split (`data.py`)

| Period | Days | Used for |
|---|---|---|
| fit | 0–90 | feature selection, fitting during tuning |
| tune | 90–120 | choosing settings and the number of trees |
| validation | 120–150 | comparing models, choosing the alert rule |
| test | 150–182 | one final score |

**Why not a random split?** One stolen card causes many payments. A random split puts some in training and the rest in test, so the model recognises the card and the result looks too good. In production, the model only ever sees the future. `scripts/random_vs_time_split.py` measures the difference: 0.79 with a random split and 0.61 with a time split.

**What is still optimistic?** In real life a fraud label arrives weeks later, when the customer complains. The model here trains up to the day before validation starts. Leaving a gap would be more realistic.

## 2. Card history (`history.py`)

Six features describe the card's past: payments in the last hour, day and week, dollars in the last day, seconds since the last payment, and this amount compared with the card's average.

**How do you avoid leakage?** `features` is always called before `add`, so a payment never counts itself or anything later.

**What is training-serving skew?** A feature computed one way in training and another way in production. Here both use the same class. The test `test_api_scores_equal_training_scores` sends 1,000 made-up payments one by one and checks that the scores equal the table version. The same check on 20,000 real payments gave no difference.

**How do you know which card it is?** The data has no card number. `card1`, the address and the day the card was first seen identify it well, but not perfectly. The meaning of `D1` (days since first seen) is a common reading by Kaggle users, not an official definition.

**What happens with several servers, or after a restart?** The history is in memory, so it would be lost or split. The fix is a shared store such as Redis, behind the same two methods. This is the main limit of the project, so mention it before they ask.

## 3. Encoding (`features.py`)

Text categories become numbers: 0 for the most frequent one, then 1, 2 and so on. Rare and new categories share the code -1. Missing stays missing, because XGBoost learns where to send missing values. The codes are learned on training rows only.

`transform_one` avoids pandas, because building a table for one row takes longer than the model.

## 4. Feature selection (`selection.py`)

This is your own permutation test. Fit the model, record each feature's total gain, shuffle the labels, refit, and repeat 200 times. A feature stays if at most 10% of the shuffled gains beat the real one.

**Result:** 119 of 439 features stay, including two of the history features (payments in the last day, and seconds since the last one).

**Why does it matter here?** Fewer features mean fewer lookups per payment, fewer things that can break, and fewer things to monitor.

**What does the p-value not say?** It does not test whether a feature adds something beyond the others. Two copies of a good feature both pass.

**Why a sample of 100,000 rows?** The test fits 201 models.

## 5. Rare fraud (`model.py`)

**Why PR-AUC and not accuracy or ROC-AUC?** About 3.5% of payments are fraud. Approving everything is 96.5% accurate and useless. ROC-AUC looks high because there are so many good payments. PR-AUC looks only at the alerts and the frauds. A random guess scores about 0.035.

**Why no SMOTE or class weights?** They push the predicted probabilities far above the real fraud rate. The dollar rule multiplies the probability by the amount, so the probability must be right. The threshold handles the rare class.

## 6. Dollar cost (`costs.py`)

| Outcome | Cost |
|---|---|
| Missed fraud | amount + $25 chargeback fee |
| Any alert | $10 for the analyst and the annoyed customer |

These two numbers are **assumptions**. Say so. `train.py` repeats the choice with $5 and $20 per alert.

Two rules compete on the validation period:

- **probability:** alert if the fraud probability is above one cutoff
- **expected loss:** alert if `probability × (amount + 25)` is above a dollar cutoff

**Why should expected loss win?** Checking a payment is worth it when the expected loss is more than the $10 check. With perfect probabilities the best cutoff is exactly $10. We found $7.85. The model predicts a little too low on the validation month (2.7% on average, while 3.4% were fraud), and the lower cutoff corrects for that.

**Does expected loss really win?** Yes. On the validation month it cost $2,012 per 1,000 payments, and the best probability cutoff cost $2,349.

**How are all thresholds tried quickly?** Sort by score, then one running sum. Each step down adds one alert and removes the loss if it is a fraud. The test compares this with a brute-force search.

## 7. Final test (`evaluate.py`)

The test period is scored once, and the script refuses to run again. The 95% intervals resample whole days, because payments of one day are related. Two baselines give the numbers meaning: approve everything, and check the largest amounts with the same number of alerts.

## 8. API (`api.py`, `schemas.py`, `scorer.py`)

| Address | What it does |
|---|---|
| `POST /score` | decision, probability and expected loss; updates the card history |
| `POST /explain` | the features that raise the score most (SHAP); changes nothing |
| `GET /drift` | compares the last 5,000 payments with a normal month |
| `GET /health` | says that the service is ready |

**Why refuse unknown names?** A misspelled column would silently become a missing value, and the score would be wrong without any error.

**Why `async def`?** Scoring is fast (the whole request takes about 2 ms). The endpoints run one at a time in one thread, so two payments cannot change the history at the same moment.

**What is p95?** 95% of the requests are faster than this. Averages hide the slow ones.

## 9. Drift (`drift.py`)

True labels arrive weeks late, but a change in the inputs is visible at once. PSI compares the share of payments per bin with the validation month. Below 0.10 is stable, above 0.25 is a large change. These limits are rules of thumb, not tests.

**When does it say retrain?** When the PSI of the score is above 0.25, or more than 20% of the features drifted.

**Does drift prove that the model got worse?** No. It says look now. Only labels prove it.

**What happened in the test month?** The drift check stayed on stable every week, but PR-AUC moved between 0.48 and 0.61. So a quiet drift check does not prove that the model is fine.

## 10. Tests, CI and Docker

The tests run the full pipeline on made-up data in a temporary folder, so GitHub Actions needs no Kaggle account and no private data. CI also builds the Docker image, starts it and sends one payment.

## What would you improve?

1. Move the card history to Redis, so several servers can share it.
2. Leave a gap for late labels, and retrain on a schedule.
3. Replace the assumed costs with real ones.
4. Run a new model in the shadow of the old one before it makes decisions.
