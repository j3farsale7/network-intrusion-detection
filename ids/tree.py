"""CART decision tree classifier written from scratch with NumPy.

The split rules follow the CART algorithm as implemented by scikit-learn's
best splitter, so that for the same data and no ties the two produce the same
tree. That lets the test suite use scikit-learn as an independent reference:

* Gini impurity. The best split maximises sum_k L_k^2/n_L + sum_k R_k^2/n_R,
  which is equivalent to minimising the weighted child impurity.
* Candidate thresholds are midpoints between consecutive distinct sorted values
  (values closer than 1e-7 are treated as equal). Samples with x <= t go left.
* A node becomes a leaf when depth == max_depth, n < min_samples_split,
  n < 2 * min_samples_leaf, it is pure, or no valid split exists.
* With max_features < n_features, features are visited in a random order,
  constant features are skipped, and the search stops after max_features
  non-constant features have been evaluated.
* Nodes are numbered in depth-first pre-order (left child first).
"""

from __future__ import annotations

import numpy as np

FEATURE_THRESHOLD = 1e-7
EPSILON = np.finfo(np.float64).eps
LEAF = -1


class DecisionTree:
    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, max_features: int | None = None,
                 random_state: int | None = None) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int | None = None,
            sample_index: np.ndarray | None = None) -> "DecisionTree":
        """Grow the tree. sample_index (with repeats) selects a bootstrap sample."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(n_classes if n_classes is not None else y.max() + 1)
        self.n_features_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        max_depth = np.inf if self.max_depth is None else self.max_depth
        mf = self.n_features_ if self.max_features is None else min(self.max_features, self.n_features_)
        onehot = np.eye(self.n_classes_)[y]
        root_idx = np.arange(len(y)) if sample_index is None else np.asarray(sample_index)

        feature, threshold, left, right = [], [], [], []
        value, impurity, n_samples, gain = [], [], [], []

        stack = [(LEAF, False, root_idx, 0)]
        while stack:
            parent, is_left, idx, depth = stack.pop()
            n = len(idx)
            p = onehot[idx].sum(axis=0) / n
            node = len(feature)
            feature.append(LEAF)
            threshold.append(-2.0)
            left.append(LEAF)
            right.append(LEAF)
            value.append(p)
            imp = 1.0 - float(np.sum(p * p))
            impurity.append(imp)
            n_samples.append(n)
            gain.append(0.0)
            if parent != LEAF:
                if is_left:
                    left[parent] = node
                else:
                    right[parent] = node

            if (depth >= max_depth or n < self.min_samples_split
                    or n < 2 * self.min_samples_leaf or imp <= EPSILON):
                continue
            split = self._best_split(X, onehot, idx, mf, rng)
            if split is None:
                continue
            f, t, child_imp = split
            go_left = X[idx, f] <= t
            if go_left.all() or not go_left.any():
                continue  # defensive: a split must send samples both ways
            feature[node], threshold[node] = f, t
            gain[node] = n * imp - child_imp
            stack.append((node, False, idx[~go_left], depth + 1))
            stack.append((node, True, idx[go_left], depth + 1))

        self.feature_ = np.asarray(feature, dtype=np.int64)
        self.threshold_ = np.asarray(threshold, dtype=np.float64)
        self.left_ = np.asarray(left, dtype=np.int64)
        self.right_ = np.asarray(right, dtype=np.int64)
        self.value_ = np.asarray(value, dtype=np.float64).reshape(-1, self.n_classes_)
        self.impurity_ = np.asarray(impurity, dtype=np.float64)
        self.n_samples_ = np.asarray(n_samples, dtype=np.int64)
        imp_dec = np.zeros(self.n_features_)
        g = np.asarray(gain)
        internal = self.feature_ != LEAF
        np.add.at(imp_dec, self.feature_[internal], g[internal])
        total = imp_dec.sum()
        self.feature_importances_ = imp_dec / total if total > 0 else imp_dec
        return self

    def _best_split(self, X, onehot, idx, max_features, rng):
        """Return (feature, threshold, weighted child impurity) or None."""
        n = len(idx)
        min_leaf = self.min_samples_leaf
        order_of_features = (np.arange(self.n_features_) if max_features >= self.n_features_
                             else rng.permutation(self.n_features_))
        best_proxy = -np.inf
        best = None
        visited = 0
        y_node = onehot[idx]
        total = y_node.sum(axis=0)
        for f in order_of_features:
            if visited >= max_features:
                break
            x = X[idx, f]
            order = np.argsort(x, kind="stable")
            xs = x[order]
            if xs[-1] <= xs[0] + FEATURE_THRESHOLD:
                continue  # constant in this node, does not count as visited
            visited += 1
            cum = np.cumsum(y_node[order], axis=0)[:-1]       # left counts for split after i
            n_left = np.arange(1, n, dtype=np.float64)
            n_right = n - n_left
            valid = xs[1:] > xs[:-1] + FEATURE_THRESHOLD
            valid &= (n_left >= min_leaf) & (n_right >= min_leaf)
            if not valid.any():
                continue
            right_counts = total - cum
            proxy = (cum * cum).sum(axis=1) / n_left + (right_counts * right_counts).sum(axis=1) / n_right
            proxy = np.where(valid, proxy, -np.inf)
            i = int(np.argmax(proxy))
            if proxy[i] > best_proxy:
                best_proxy = proxy[i]
                t = xs[i] / 2.0 + xs[i + 1] / 2.0
                if t == xs[i + 1] or not np.isfinite(t):
                    t = xs[i]
                child_imp = n - best_proxy  # sum over children of n_c * gini_c
                best = (int(f), float(t), float(child_imp))
        return best

    # -------------------------------------------------------------- predict
    def apply(self, X: np.ndarray) -> np.ndarray:
        """Index of the leaf each sample lands in."""
        X = np.asarray(X, dtype=np.float64)
        node = np.zeros(X.shape[0], dtype=np.int64)
        rows = np.arange(X.shape[0])
        active = self.feature_[node] != LEAF
        while active.any():
            r = rows[active]
            nd = node[r]
            go_left = X[r, self.feature_[nd]] <= self.threshold_[nd]
            node[r] = np.where(go_left, self.left_[nd], self.right_[nd])
            active[r] = self.feature_[node[r]] != LEAF
        return node

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.value_[self.apply(X)]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    @property
    def node_count(self) -> int:
        return len(self.feature_)

    @property
    def depth(self) -> int:
        d = np.zeros(self.node_count, dtype=np.int64)
        for i in range(self.node_count):
            if self.feature_[i] != LEAF:
                d[self.left_[i]] = d[self.right_[i]] = d[i] + 1
        return int(d.max())

    # ------------------------------------------------------ serialisation
    ARRAYS = ("feature_", "threshold_", "left_", "right_", "value_", "impurity_",
              "n_samples_", "feature_importances_")

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in self.ARRAYS}

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> "DecisionTree":
        tree = cls()
        for name in cls.ARRAYS:
            setattr(tree, name, np.asarray(arrays[name]))
        tree.n_classes_ = tree.value_.shape[1]
        tree.n_features_ = len(tree.feature_importances_)
        return tree
