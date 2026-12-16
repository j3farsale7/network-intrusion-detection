"""The from-scratch tree is checked node by node against scikit-learn.

scikit-learn visits features in a random order, so when two splits are exactly
as good (a tie) the two libraries may pick different ones. The comparison walks
both trees together and, where the splits differ, proves that the split chosen
by each library scores exactly the same on the node's samples. Everything below
a proven tie is skipped; everything else must match exactly.
"""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from ids.tree import LEAF, DecisionTree


def random_problem(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(20, 400))
    d = int(r.integers(1, 8))
    k = int(r.integers(2, 5))
    X = r.normal(size=(n, d))
    if seed % 3 == 0:
        X = np.round(X, 1)                       # many repeated values
    if seed % 4 == 0:
        X[:, 0] = 0.0                            # a constant feature
    centres = r.normal(scale=1.5, size=(k, d))
    y = np.argmin(((X[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
    flip = r.random(n) < 0.15
    y[flip] = r.integers(0, k, flip.sum())
    # scikit-learn stores features as float32; use values that survive the cast.
    X = X.astype(np.float32).astype(np.float64)
    params = dict(max_depth=[None, 3, 6, 10][seed % 4],
                  min_samples_leaf=[1, 2, 5][seed % 3],
                  min_samples_split=[2, 2, 10][seed % 3])
    return X, y, k, params


def proxy(Xn, yn, k, f, t):
    left = Xn[:, f] <= t
    cl = np.bincount(yn[left], minlength=k).astype(float)
    cr = np.bincount(yn[~left], minlength=k).astype(float)
    return (cl @ cl) / left.sum() + (cr @ cr) / (~left).sum()


def compare(mine, ref, X, y, k):
    """Return (matched nodes, tie nodes). Fails on any unexplained difference."""
    t = ref.tree_
    matched = ties = 0
    stack = [(0, 0, np.arange(len(y)))]
    while stack:
        a, b, idx = stack.pop()
        assert mine.n_samples_[a] == t.n_node_samples[b]
        assert mine.impurity_[a] == pytest.approx(t.impurity[b], abs=1e-12)
        ref_value = t.value[b] / t.value[b].sum()
        full = np.zeros(k)
        full[ref.classes_] = ref_value
        np.testing.assert_allclose(mine.value_[a], full, atol=1e-12)
        a_leaf = mine.feature_[a] == LEAF
        b_leaf = t.children_left[b] == -1
        assert a_leaf == b_leaf, f"leaf mismatch at node {a}"
        if a_leaf:
            matched += 1
            continue
        fa, ta = mine.feature_[a], mine.threshold_[a]
        fb, tb = t.feature[b], t.threshold[b]
        if fa != fb or abs(ta - tb) > 1e-6:
            pa = proxy(X[idx], y[idx], k, fa, ta)
            pb = proxy(X[idx], y[idx], k, fb, tb)
            assert pa == pytest.approx(pb, rel=1e-12), \
                f"different split at node {a} that is not a tie ({pa} vs {pb})"
            ties += 1
            continue
        matched += 1
        go = X[idx, fa] <= ta
        stack.append((mine.right_[a], t.children_right[b], idx[~go]))
        stack.append((mine.left_[a], t.children_left[b], idx[go]))
    return matched, ties


def fit_both(X, y, k, params):
    mine = DecisionTree(**params).fit(X, y, n_classes=k)
    ref = DecisionTreeClassifier(**params, random_state=0).fit(X, y)
    return mine, ref


@pytest.mark.parametrize("seed", range(300))
def test_tree_matches_scikit_learn(seed):
    X, y, k, params = random_problem(seed)
    mine, ref = fit_both(X, y, k, params)
    matched, ties = compare(mine, ref, X, y, k)
    assert matched + ties > 0


def test_ties_are_rare():
    """Ties must stay the exception, otherwise the comparison proves little."""
    total_matched = total_ties = 0
    for seed in range(300):
        X, y, k, params = random_problem(seed)
        m, t = compare(*fit_both(X, y, k, params), X, y, k)
        total_matched += m
        total_ties += t
    assert total_ties < 0.10 * (total_matched + total_ties)


def test_predictions_identical_on_tie_free_trees():
    """Where no tie occurred the trees are the same, so predictions on fresh
    query points must be identical. Most random problems are tie free."""
    tie_free = 0
    for seed in range(300):
        X, y, k, params = random_problem(seed)
        mine, ref = fit_both(X, y, k, params)
        _, ties = compare(mine, ref, X, y, k)
        if ties:
            continue
        tie_free += 1
        Xq = np.random.default_rng(seed + 1000).normal(size=(500, X.shape[1]))
        Xq = Xq.astype(np.float32).astype(np.float64)
        np.testing.assert_array_equal(mine.predict(Xq), ref.predict(Xq))
        np.testing.assert_allclose(mine.predict_proba(Xq)[:, ref.classes_],
                                   ref.predict_proba(Xq), atol=1e-12)
    assert tie_free > 100


@pytest.mark.parametrize("seed", range(20))
def test_importances_match_when_no_ties(seed):
    X, y, k, params = random_problem(seed)
    mine, ref = fit_both(X, y, k, params)
    _, ties = compare(mine, ref, X, y, k)
    if ties == 0:
        np.testing.assert_allclose(mine.feature_importances_, ref.feature_importances_, atol=1e-9)


def test_stopping_rules():
    r = np.random.default_rng(1)
    X = r.normal(size=(600, 4))
    y = (X[:, 0] + 0.5 * r.normal(size=600) > 0).astype(int)
    tree = DecisionTree(max_depth=4, min_samples_leaf=7).fit(X, y)
    leaves = tree.feature_ == LEAF
    assert tree.depth <= 4
    assert tree.n_samples_[leaves].min() >= 7
    assert tree.n_samples_[0] == 600


def test_pure_data_gives_single_leaf():
    X = np.arange(10.0).reshape(-1, 1)
    tree = DecisionTree().fit(X, np.zeros(10, dtype=int), n_classes=2)
    assert tree.node_count == 1
    np.testing.assert_array_equal(tree.predict(X), 0)


def test_sample_index_equals_repeated_rows():
    r = np.random.default_rng(3)
    X = r.normal(size=(200, 3))
    y = (X[:, 1] > 0.2).astype(int)
    sample = r.integers(0, 200, 200)
    a = DecisionTree(min_samples_leaf=3).fit(X, y, sample_index=sample)
    b = DecisionTree(min_samples_leaf=3).fit(X[sample], y[sample])
    np.testing.assert_array_equal(a.feature_, b.feature_)
    np.testing.assert_array_equal(a.threshold_, b.threshold_)


def test_max_features_limits_search():
    """With max_features=1 and a fixed seed, only one feature is tried per node."""
    r = np.random.default_rng(5)
    X = r.normal(size=(300, 6))
    y = (X[:, 2] > 0).astype(int)
    full = DecisionTree(max_depth=1).fit(X, y)
    assert full.feature_[0] == 2
    roots = {DecisionTree(max_depth=1, max_features=1, random_state=s).fit(X, y).feature_[0]
             for s in range(30)}
    assert len(roots) > 1


def test_value_equal_to_threshold_goes_left():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTree().fit(X, y)
    assert tree.threshold_[0] == 1.5
    np.testing.assert_array_equal(tree.predict(np.array([[1.5], [1.5000001]])), [0, 1])


def test_constant_features_do_not_use_up_the_feature_budget():
    """As in scikit-learn, constant features are skipped and the search keeps
    drawing until max_features non-constant features have been tried."""
    r = np.random.default_rng(9)
    X = np.zeros((200, 6))
    X[:, 3] = r.normal(size=200)
    y = (X[:, 3] > 0).astype(int)
    for seed in range(20):
        tree = DecisionTree(max_depth=1, max_features=1, random_state=seed).fit(X, y)
        assert tree.feature_[0] == 3
    ref = DecisionTreeClassifier(max_depth=1, max_features=1, random_state=0).fit(X, y)
    assert ref.tree_.feature[0] == 3
