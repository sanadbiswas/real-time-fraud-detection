"""Turn raw payments into the numbers that the model reads.

``Encoder`` has two paths that must give the same numbers: ``transform`` for a whole
table (training) and ``transform_one`` for a single payment (the API, where building
a pandas table would take longer than the model itself).
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from fraud_detection.config import MIN_CATEGORY_COUNT
from fraud_detection.history import _missing

if TYPE_CHECKING:  # pandas is needed in training only, so the API does not import it
    import pandas as pd

RARE_CODE = -1.0


class Encoder:
    """Pick the model's columns and replace text categories by numbers."""

    def __init__(
        self,
        feature_names: list[str],
        input_names: list[str],
        codes: dict[str, dict[str, float]],
    ) -> None:
        self.feature_names = feature_names  # what the model reads, in this order
        self.input_names = input_names  # every column that exists in the data
        self.codes = codes  # category -> number, for each text column

    @classmethod
    def fit(cls, frame: "pd.DataFrame") -> Self:
        """Learn the category codes: 0 for the most frequent category, then 1, 2...

        Rare categories, and categories that first appear after training, share one
        code. Fit this on training rows only.
        """
        codes = {}
        for name in frame.select_dtypes(exclude="number").columns:
            counts = frame[name].value_counts()
            frequent = counts[counts >= MIN_CATEGORY_COUNT].index
            codes[name] = {value: float(i) for i, value in enumerate(frequent)}
        return cls(list(frame.columns), list(frame.columns), codes)

    def select(self, feature_names: list[str]) -> Self:
        """Return an encoder that gives the model fewer columns."""
        return type(self)(feature_names, self.input_names, self.codes)

    def transform(self, frame: "pd.DataFrame") -> "pd.DataFrame":
        """Encode a table."""
        columns = {}
        for name in self.feature_names:
            column = frame[name]
            if name in self.codes:
                encoded = column.map(self.codes[name]).astype("float32")
                # Not missing, but not in the list: a rare or new category.
                column = encoded.mask(encoded.isna() & column.notna(), RARE_CODE)
            columns[name] = column.astype("float32")
        return type(frame)(columns)

    def transform_one(self, row: Mapping[str, Any]) -> np.ndarray:
        """Encode one payment. Missing names become NaN, which XGBoost accepts."""
        values = np.full((1, len(self.feature_names)), np.nan, dtype=np.float32)
        for i, name in enumerate(self.feature_names):
            value = row.get(name)
            if _missing(value):
                continue
            codes = self.codes.get(name)
            values[0, i] = value if codes is None else codes.get(value, RARE_CODE)
        return values

    def save(self, path: Path) -> None:
        """Write the encoder as readable JSON."""
        path.write_text(json.dumps(vars(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read an encoder that ``save`` wrote."""
        return cls(**json.loads(path.read_text()))
