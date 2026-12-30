"""Shared test setup. pytest finds this file by its name."""

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fraud_detection import evaluate, selection, train, tune
from fraud_detection.api import app, get_scorer

sys.path.append(str(Path(__file__).parents[1] / "scripts"))
from make_sample_data import make_sample


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    """Run the whole pipeline on made-up data in a temporary folder.

    The paths in ``config`` are relative, so changing the folder is enough to keep the
    real data, model and reports untouched.
    """
    folder = tmp_path_factory.mktemp("project")
    before = Path.cwd()
    os.chdir(folder)
    make_sample()
    selection.main(n_permutations=10)
    tune.main(n_trials=2)
    train.main()
    evaluate.main()
    get_scorer.cache_clear()
    yield folder
    os.chdir(before)


@pytest.fixture
def client(project):
    """Return an API client with an empty card history."""
    get_scorer.cache_clear()
    return TestClient(app)


@pytest.fixture
def payment():
    """Return a valid made-up payment."""
    return {
        "transaction_id": "t1",
        "event_time": 17_280_000,
        "amount": 120.0,
        "card": 1_010,
        "address": 110,
        "card_age_days": 40,
        "details": {"ProductCD": "W", "V1": 0.0},
    }
