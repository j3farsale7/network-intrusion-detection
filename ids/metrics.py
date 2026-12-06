"""Classification metrics written from scratch (checked against scikit-learn in tests)."""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    """Rows are the true class, columns the predicted class."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def _safe_div(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.divide(a, b, out=np.zeros_like(a), where=b != 0)


def per_class(cm: np.ndarray) -> dict[str, np.ndarray]:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1,
            "support": cm.sum(axis=1)}


def summary(y_true, y_pred, n_classes: int) -> dict:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    pc = per_class(cm)
    support = pc["support"].astype(np.float64)
    weights = support / support.sum()
    return {
        "accuracy": float(np.trace(cm) / cm.sum()),
        "macro_precision": float(pc["precision"].mean()),
        "macro_recall": float(pc["recall"].mean()),
        "macro_f1": float(pc["f1"].mean()),
        "weighted_f1": float((pc["f1"] * weights).sum()),
        "confusion_matrix": cm.tolist(),
        "per_class": {k: v.tolist() for k, v in pc.items()},
    }


def binary_rates(y_true, y_pred) -> dict:
    """Detection-style rates for attack (1) vs normal (0)."""
    cm = confusion_matrix(y_true, y_pred, 2)
    tn, fp, fn, tp = cm.ravel()
    return {
        "detection_rate": float(_safe_div(tp, tp + fn)),      # recall on attacks
        "false_alarm_rate": float(_safe_div(fp, fp + tn)),    # normal flagged as attack
        "precision": float(_safe_div(tp, tp + fp)),
        "accuracy": float((tp + tn) / cm.sum()),
        "f1": float(_safe_div(2 * tp, 2 * tp + fp + fn)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def roc_curve(y_true, score) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """False positive rate, true positive rate and thresholds (score >= t is positive).

    Tied scores are handled as a single step, so the curve is the same whatever
    order the tied samples come in.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    y = y_true[order]
    last_of_run = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[last_of_run]
    fps = (last_of_run + 1) - tps
    P, N = y.sum(), len(y) - y.sum()
    tpr = np.r_[0.0, tps / P]
    fpr = np.r_[0.0, fps / N]
    thresholds = np.r_[np.inf, s[last_of_run]]
    return fpr, tpr, thresholds


def auc(x, y) -> float:
    """Area under a curve by the trapezoid rule."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))


def roc_auc(y_true, score) -> float:
    fpr, tpr, _ = roc_curve(y_true, score)
    return auc(fpr, tpr)
