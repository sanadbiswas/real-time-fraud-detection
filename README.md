# Real-Time Fraud Detection

A model and an API that decide, for each online payment, whether a person should check it. The alert rule will be chosen by dollar cost.

**Status:** in progress. Results will be added when the final test has run.

## Data

The [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) data: about 590,000 card payments over six months. Kaggle's rules do not allow sharing it here. Download `train_transaction.csv` and `train_identity.csv` into `data/` as the zip files `train_transaction.csv.zip` and `train_identity.csv.zip`. They do not need to be unpacked.

Without a Kaggle account, `python scripts/make_sample_data.py` writes made-up payments with the same shape.

## Setup

```bash
pip install -r requirements-dev.txt
pip install -e .
python -m pytest
```
