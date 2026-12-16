"""Random forest built from the from-scratch DecisionTree.

Each tree is grown on a bootstrap sample (n draws with replacement) and looks
at a random subset of sqrt(n_features) features at every split. Class
probabilities are the mean of the per-tree leaf distributions.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .tree import DecisionTree


def _grow(args):
    X, y, n_classes, params, seed = args
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(y), len(y))
    tree = DecisionTree(**params, random_state=int(rng.integers(2**31)))
    return tree.fit(X, y, n_classes=n_classes, sample_index=sample)


class RandomForest:
    def __init__(self, n_estimators: int = 50, max_depth: int | None = None,
                 min_samples_leaf: int = 1, max_features: str | int | None = "sqrt",
                 random_state: int = 0, n_jobs: int = 1) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _resolve_max_features(self, n_features: int) -> int | None:
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        return self.max_features

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int | None = None) -> "RandomForest":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(n_classes if n_classes is not None else y.max() + 1)
        params = dict(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                      max_features=self._resolve_max_features(X.shape[1]))
        seeds = np.random.SeedSequence(self.random_state).generate_state(self.n_estimators)
        jobs = [(X, y, self.n_classes_, params, int(s)) for s in seeds]
        if self.n_jobs > 1:
            with ProcessPoolExecutor(self.n_jobs) as pool:
                self.trees_ = list(pool.map(_grow, jobs))
        else:
            self.trees_ = [_grow(j) for j in jobs]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    @property
    def feature_importances_(self) -> np.ndarray:
        imp = np.mean([t.feature_importances_ for t in self.trees_], axis=0)
        return imp / imp.sum() if imp.sum() > 0 else imp

    # ------------------------------------------------------ serialisation
    def save(self, path: Path) -> None:
        arrays = {}
        for i, tree in enumerate(self.trees_):
            for name, arr in tree.to_arrays().items():
                arrays[f"t{i}_{name}"] = arr
        arrays["meta"] = np.frombuffer(json.dumps({
            "n_estimators": len(self.trees_), "n_classes": self.n_classes_,
            "max_depth": self.max_depth, "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features, "random_state": self.random_state,
        }).encode(), dtype=np.uint8)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "RandomForest":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["meta"].tobytes().decode())
            forest = cls(meta["n_estimators"], meta["max_depth"], meta["min_samples_leaf"],
                         meta["max_features"], meta["random_state"])
            forest.n_classes_ = meta["n_classes"]
            forest.trees_ = [
                DecisionTree.from_arrays({n: z[f"t{i}_{n}"] for n in DecisionTree.ARRAYS})
                for i in range(meta["n_estimators"])
            ]
        return forest
