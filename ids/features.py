"""Feature encoding: one-hot for the three categorical columns, numeric passthrough.

The vocabulary is learned from the training set only. Categories that appear only
in the test set (NSL-KDD has a few) map to an all-zero block, the same behaviour as
scikit-learn's OneHotEncoder(handle_unknown="ignore"). Tree models are invariant to
monotonic scaling, so numeric columns are left as they are.
"""

from __future__ import annotations

import json

import numpy as np

from .data import CATEGORICAL, NUMERIC


class Encoder:
    def __init__(self) -> None:
        self.vocab: list[list[str]] | None = None

    def fit(self, categorical: np.ndarray) -> "Encoder":
        self.vocab = [sorted(set(categorical[:, j])) for j in range(categorical.shape[1])]
        return self

    @property
    def feature_names(self) -> list[str]:
        assert self.vocab is not None, "fit() first"
        names = list(NUMERIC)
        for col, values in zip(CATEGORICAL, self.vocab):
            names += [f"{col}={v}" for v in values]
        return names

    def transform(self, numeric: np.ndarray, categorical: np.ndarray) -> np.ndarray:
        assert self.vocab is not None, "fit() first"
        n = numeric.shape[0]
        blocks = [np.asarray(numeric, dtype=np.float64)]
        for j, values in enumerate(self.vocab):
            index = {v: i for i, v in enumerate(values)}
            block = np.zeros((n, len(values)))
            for row, v in enumerate(categorical[:, j]):
                i = index.get(v)
                if i is not None:
                    block[row, i] = 1.0
            blocks.append(block)
        return np.hstack(blocks)

    def to_json(self) -> str:
        return json.dumps({"vocab": self.vocab})

    @classmethod
    def from_json(cls, text: str) -> "Encoder":
        enc = cls()
        enc.vocab = json.loads(text)["vocab"]
        return enc
