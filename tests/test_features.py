"""The encoder must handle new and missing values, the same way in both paths."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection.features import Encoder


@pytest.fixture
def encoder():
    """Return an encoder that knows two frequent categories."""
    names = ["a"] * 200 + ["b"] * 100 + ["rare"]
    return Encoder.fit(pd.DataFrame({"x": names, "amount": 1.0}))


def test_new_and_missing_categories(encoder):
    new = pd.DataFrame({"x": ["a", "b", "rare", "new", None], "amount": 1.0})
    codes = encoder.transform(new)["x"].tolist()
    assert codes[:4] == [0, 1, -1, -1]
    assert np.isnan(codes[4])


def test_one_payment_equals_the_table(encoder):
    new = pd.DataFrame({"x": ["a", "new", None], "amount": [1.5, np.nan, 3.0]})
    table = encoder.transform(new).to_numpy()
    one_by_one = [encoder.transform_one(row) for row in new.to_dict("records")]
    np.testing.assert_array_equal(np.vstack(one_by_one), table)


def test_save_and_load(encoder, tmp_path):
    encoder.save(tmp_path / "encoder.json")
    assert vars(Encoder.load(tmp_path / "encoder.json")) == vars(encoder)
