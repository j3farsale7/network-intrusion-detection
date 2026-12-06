import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from ids.forest import RandomForest, _grow


def blobs(seed, n=800, d=8, k=3, noise=0.2):
    r = np.random.default_rng(seed)
    centres = r.normal(scale=2.0, size=(k, d))
    y = r.integers(0, k, n)
    X = centres[y] + r.normal(size=(n, d))
    flip = r.random(n) < noise
    y[flip] = r.integers(0, k, flip.sum())
    return X, y


def test_probabilities_are_distributions():
    X, y = blobs(0)
    p = RandomForest(n_estimators=10).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert (p >= 0).all()


def test_same_seed_same_forest():
    X, y = blobs(1)
    a = RandomForest(n_estimators=5, random_state=3).fit(X, y)
    b = RandomForest(n_estimators=5, random_state=3, n_jobs=2).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


def test_bootstrap_draws_with_replacement():
    X, y = blobs(2, n=500)
    params = dict(max_depth=None, min_samples_leaf=1, max_features=2)
    roots = [_grow((X, y, 3, params, s)).value_[0] for s in range(10)]
    full = np.bincount(y, minlength=3) / len(y)
    # A bootstrap sample has the same size but a different class mix.
    assert all(_grow((X, y, 3, params, s)).n_samples_[0] == len(y) for s in range(3))
    assert sum(not np.allclose(r, full) for r in roots) >= 8


def test_trees_differ():
    X, y = blobs(3)
    f = RandomForest(n_estimators=4).fit(X, y)
    roots = {(t.feature_[0], t.threshold_[0]) for t in f.trees_}
    assert len(roots) > 1


@pytest.mark.parametrize("seed", range(5))
def test_accuracy_close_to_scikit_learn(seed):
    X, y = blobs(seed)
    X, Xt, y, yt = X[:600], X[600:], y[:600], y[600:]
    mine = (RandomForest(n_estimators=40, random_state=seed).fit(X, y).predict(Xt) == yt).mean()
    ref = (RandomForestClassifier(n_estimators=40, random_state=seed).fit(X, y).predict(Xt) == yt).mean()
    assert abs(mine - ref) < 0.05


def test_better_than_single_tree_on_noisy_data():
    X, y = blobs(7, n=2000, noise=0.3)
    from ids.tree import DecisionTree
    tree = (DecisionTree().fit(X[:1500], y[:1500]).predict(X[1500:]) == y[1500:]).mean()
    forest = (RandomForest(n_estimators=30).fit(X[:1500], y[:1500]).predict(X[1500:]) == y[1500:]).mean()
    assert forest > tree


def test_save_load_round_trip(tmp_path):
    X, y = blobs(4)
    f = RandomForest(n_estimators=6, max_depth=7).fit(X, y)
    f.save(tmp_path / "m.npz")
    g = RandomForest.load(tmp_path / "m.npz")
    np.testing.assert_array_equal(f.predict_proba(X), g.predict_proba(X))
    np.testing.assert_allclose(f.feature_importances_, g.feature_importances_)
    assert g.max_depth == 7


def test_importances_point_at_informative_feature():
    r = np.random.default_rng(5)
    X = r.normal(size=(1000, 6))
    y = (X[:, 4] > 0).astype(int)
    imp = RandomForest(n_estimators=20).fit(X, y).feature_importances_
    assert imp.argmax() == 4
    assert imp.sum() == pytest.approx(1.0)
