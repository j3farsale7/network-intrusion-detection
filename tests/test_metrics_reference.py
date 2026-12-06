"""Metric functions against scikit-learn on random inputs."""

import numpy as np
import pytest
from sklearn import metrics as skm

from ids import metrics


@pytest.mark.parametrize("seed", range(100))
def test_multiclass_metrics(seed):
    r = np.random.default_rng(seed)
    k = int(r.integers(2, 6))
    n = int(r.integers(5, 500))
    y = r.integers(0, k, n)
    p = np.where(r.random(n) < 0.6, y, r.integers(0, k, n))
    cm = metrics.confusion_matrix(y, p, k)
    np.testing.assert_array_equal(cm, skm.confusion_matrix(y, p, labels=range(k)))
    pc = metrics.per_class(cm)
    prec, rec, f1, sup = skm.precision_recall_fscore_support(
        y, p, labels=range(k), zero_division=0)
    np.testing.assert_allclose(pc["precision"], prec, atol=1e-12)
    np.testing.assert_allclose(pc["recall"], rec, atol=1e-12)
    np.testing.assert_allclose(pc["f1"], f1, atol=1e-12)
    np.testing.assert_array_equal(pc["support"], sup)
    s = metrics.summary(y, p, k)
    assert s["accuracy"] == pytest.approx(skm.accuracy_score(y, p))
    assert s["macro_f1"] == pytest.approx(skm.f1_score(y, p, labels=range(k), average="macro", zero_division=0))
    assert s["weighted_f1"] == pytest.approx(skm.f1_score(y, p, labels=range(k), average="weighted", zero_division=0))


@pytest.mark.parametrize("seed", range(100))
def test_roc_with_ties(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(10, 400))
    y = r.integers(0, 2, n)
    y[0], y[1] = 0, 1
    score = np.round(r.random(n) * 0.6 + 0.3 * y, int(r.integers(1, 3)))  # heavy ties
    fpr, tpr, thr = metrics.roc_curve(y, score)
    sfpr, stpr, sthr = skm.roc_curve(y, score, drop_intermediate=False)
    np.testing.assert_allclose(fpr, sfpr, atol=1e-12)
    np.testing.assert_allclose(tpr, stpr, atol=1e-12)
    np.testing.assert_allclose(thr[1:], sthr[1:])
    assert metrics.roc_auc(y, score) == pytest.approx(skm.roc_auc_score(y, score), abs=1e-12)


def test_auc_order_invariance():
    """Tied scores must not depend on sample order."""
    y = np.array([1, 0, 1, 0, 1, 0])
    s = np.array([0.5, 0.5, 0.5, 0.5, 0.9, 0.1])
    perm = np.array([1, 0, 3, 2, 5, 4])
    assert metrics.roc_auc(y, s) == metrics.roc_auc(y[perm], s[perm])


def test_binary_rates_hand_example():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    p = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    r = metrics.binary_rates(y, p)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (3, 1, 1, 5)
    assert r["detection_rate"] == pytest.approx(0.75)
    assert r["false_alarm_rate"] == pytest.approx(1 / 6)
    assert r["precision"] == pytest.approx(0.75)
    assert r["f1"] == pytest.approx(0.75)
    assert r["accuracy"] == pytest.approx(0.8)
