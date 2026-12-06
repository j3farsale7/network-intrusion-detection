"""Shared steps: load and encode data, train, evaluate, save results."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import metrics
from .data import CLASSES, Dataset, load_split
from .features import Encoder
from .forest import RandomForest
from .tree import DecisionTree

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def encoded(data_dir: Path = DATA_DIR, sample: int | None = None, seed: int = 0):
    train, test = load_split(data_dir)
    if sample is not None and sample < len(train):
        keep = np.random.default_rng(seed).choice(len(train), sample, replace=False)
        train = train.subset(np.sort(keep))
    enc = Encoder().fit(train.categorical)
    return (train, test, enc,
            enc.transform(train.numeric, train.categorical),
            enc.transform(test.numeric, test.categorical))


def attack_score(proba: np.ndarray) -> np.ndarray:
    """Probability that a flow is any kind of attack: 1 - P(normal)."""
    return 1.0 - proba[:, 0]


def train(trees: int, sample: int | None, jobs: int, seed: int = 0) -> None:
    train_set, _, enc, Xtr, _ = encoded(sample=sample, seed=seed)
    print(f"training random forest: {trees} trees on {len(train_set)} flows, "
          f"{Xtr.shape[1]} features, {jobs} worker(s)")
    t0 = time.perf_counter()
    forest = RandomForest(n_estimators=trees, random_state=seed, n_jobs=jobs).fit(
        Xtr, train_set.category, n_classes=len(CLASSES))
    took = time.perf_counter() - t0
    MODEL_DIR.mkdir(exist_ok=True)
    forest.save(MODEL_DIR / "forest.npz")
    (MODEL_DIR / "encoder.json").write_text(enc.to_json())
    nodes = sum(t.node_count for t in forest.trees_)
    print(f"done in {took:.1f} s, {nodes} nodes in total")
    print(f"saved {MODEL_DIR / 'forest.npz'} and {MODEL_DIR / 'encoder.json'}")


def load_model() -> tuple[RandomForest, Encoder]:
    forest = RandomForest.load(MODEL_DIR / "forest.npz")
    enc = Encoder.from_json((MODEL_DIR / "encoder.json").read_text())
    return forest, enc


def _report(y_cat: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    y_bin = (y_cat != 0).astype(np.int64)
    score = attack_score(proba)
    out = {
        "n": int(len(y_cat)),
        "multiclass": metrics.summary(y_cat, proba.argmax(axis=1), len(CLASSES)),
        "binary": metrics.binary_rates(y_bin, (score >= threshold).astype(np.int64)),
        "roc_auc": metrics.roc_auc(y_bin, score),
    }
    return out


def _timed(fn):
    t0 = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - t0


def evaluate(sample: int | None, jobs: int, compare: bool, seed: int = 0) -> dict:
    train_set, test, enc, Xtr, Xte = encoded(sample=sample, seed=seed)
    forest, _ = load_model()
    results: dict = {"config": {"trees": len(forest.trees_), "train_flows": len(train_set),
                                "test_flows": len(test), "features": Xtr.shape[1]}}

    proba, t_pred = _timed(lambda: forest.predict_proba(Xte))
    results["inference_us_per_flow"] = 1e6 * t_pred / len(test)
    results["test_plus"] = _report(test.category, proba)
    hard = test.difficulty < 21
    results["test_21"] = _report(test.category[hard], proba[hard])

    # Attack types that never appear in training (the main reason KDDTest+ is hard).
    seen = set(train_set.attack)
    score = attack_score(proba)
    flagged = score >= 0.5
    novel = np.array([a not in seen for a in test.attack])
    attacks = test.is_attack == 1
    results["novelty"] = {
        "known_attacks": int((attacks & ~novel).sum()),
        "novel_attacks": int((attacks & novel).sum()),
        "detection_known": float(flagged[attacks & ~novel].mean()),
        "detection_novel": float(flagged[attacks & novel].mean()),
        "novel_types": sorted({a for a in test.attack[novel]}),
    }
    per_type = {}
    for name in sorted(set(test.attack)):
        if name == "normal":
            continue
        m = test.attack == name
        per_type[name] = {"n": int(m.sum()), "detected": float(flagged[m].mean()),
                          "novel": name not in seen}
    results["per_attack_type"] = per_type

    # Operating points: how the alert threshold trades detections for false alarms.
    # These are read off the test set to show the trade-off; the model itself was
    # trained and its default threshold (0.5) fixed without looking at test data.
    results["operating_points"] = []
    for t in (0.5, 0.4, 0.3, 0.2, 0.1, 0.05):
        b = metrics.binary_rates(test.is_attack, (score >= t).astype(np.int64))
        results["operating_points"].append({"threshold": t, **b})

    # ROC curve, thinned for plotting.
    fpr, tpr, thr = metrics.roc_curve(test.is_attack, score)
    keep = np.unique(np.r_[0, np.linspace(0, len(fpr) - 1, 400).astype(int), len(fpr) - 1])
    results["roc"] = {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist(),
                      "thr": [float(t) if np.isfinite(t) else 1.0 for t in thr[keep]]}
    imp = forest.feature_importances_
    top = np.argsort(-imp)[:15]
    results["importance"] = [[enc.feature_names[i], float(imp[i])] for i in top]

    # In-distribution check: hold out 20% of the training file.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_set))
    cut = int(0.8 * len(perm))
    a, b = perm[:cut], perm[cut:]
    holdout_forest = RandomForest(n_estimators=len(forest.trees_), random_state=seed,
                                  n_jobs=jobs).fit(Xtr[a], train_set.category[a], len(CLASSES))
    results["holdout"] = _report(train_set.category[b], holdout_forest.predict_proba(Xtr[b]))

    if compare:
        results["comparison"] = compare_with_reference(Xtr, train_set.category, Xte, test,
                                                       len(forest.trees_), jobs, seed)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    (RESULTS_DIR / "results.md").write_text(markdown_tables(results))
    return results


def compare_with_reference(Xtr, ytr, Xte, test: Dataset, trees: int, jobs: int, seed: int) -> list:
    """Train this project's models and scikit-learn's on the same data."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    rows = []
    candidates = [
        ("Decision tree (this project)", lambda: DecisionTree().fit(Xtr, ytr, len(CLASSES))),
        ("Decision tree (scikit-learn)", lambda: DecisionTreeClassifier(random_state=seed).fit(Xtr, ytr)),
        (f"Random forest, {trees} trees (this project)",
         lambda: RandomForest(n_estimators=trees, random_state=seed, n_jobs=jobs).fit(Xtr, ytr, len(CLASSES))),
        (f"Random forest, {trees} trees (scikit-learn)",
         lambda: RandomForestClassifier(n_estimators=trees, random_state=seed, n_jobs=jobs).fit(Xtr, ytr)),
    ]
    for name, build in candidates:
        model, t_fit = _timed(build)
        proba, t_pred = _timed(lambda: model.predict_proba(Xte))
        rep = _report(test.category, proba)
        rows.append({"model": name, "fit_s": t_fit, "predict_us": 1e6 * t_pred / len(Xte),
                     "accuracy": rep["multiclass"]["accuracy"],
                     "macro_f1": rep["multiclass"]["macro_f1"],
                     "detection_rate": rep["binary"]["detection_rate"],
                     "false_alarm_rate": rep["binary"]["false_alarm_rate"],
                     "roc_auc": rep["roc_auc"]})
        print(f"  {name}: fit {t_fit:.1f} s, accuracy {rows[-1]['accuracy']:.4f}")
    return rows


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def markdown_tables(r: dict) -> str:
    lines = ["# Results", "",
             f"Model: random forest with {r['config']['trees']} trees, trained on "
             f"{r['config']['train_flows']} flows ({r['config']['features']} features).", ""]
    lines += ["## Headline (attack vs normal, threshold 0.5)", "",
              "| Test set | Flows | Accuracy | Detection rate | False alarm rate | Precision | ROC AUC |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for key, label in [("holdout", "20% hold-out of KDDTrain+"), ("test_plus", "KDDTest+"),
                       ("test_21", "KDDTest-21 (hard subset)")]:
        b = r[key]["binary"]
        lines.append(f"| {label} | {r[key]['n']} | {pct(b['accuracy'])} | {pct(b['detection_rate'])} | "
                     f"{pct(b['false_alarm_rate'])} | {pct(b['precision'])} | {r[key]['roc_auc']:.4f} |")
    lines += ["", "## Five-class results on KDDTest+", "",
              "| Class | Support | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|"]
    pc = r["test_plus"]["multiclass"]["per_class"]
    for i, c in enumerate(CLASSES):
        lines.append(f"| {c} | {pc['support'][i]} | {pct(pc['precision'][i])} | "
                     f"{pct(pc['recall'][i])} | {pct(pc['f1'][i])} |")
    m = r["test_plus"]["multiclass"]
    lines += [f"| macro average | | {pct(m['macro_precision'])} | {pct(m['macro_recall'])} | {pct(m['macro_f1'])} |",
              "", f"Five-class accuracy: {pct(m['accuracy'])}.", "",
              "Confusion matrix (rows are the true class, columns the predicted class):", "",
              "| true / predicted | " + " | ".join(CLASSES) + " |",
              "|---|" + "---:|" * len(CLASSES)]
    for i, c in enumerate(CLASSES):
        lines.append(f"| {c} | " + " | ".join(str(v) for v in m["confusion_matrix"][i]) + " |")
    nv = r["novelty"]
    lines += ["", "## Known versus novel attack types (KDDTest+)", "",
              "| Attack group | Flows | Detected |", "|---|---:|---:|",
              f"| Types also present in training | {nv['known_attacks']} | {pct(nv['detection_known'])} |",
              f"| Types never seen in training | {nv['novel_attacks']} | {pct(nv['detection_novel'])} |",
              "", f"Novel types: {', '.join(nv['novel_types'])}.", ""]
    lines += ["## Alert threshold trade-off (KDDTest+)", "",
              "| Threshold | Detection rate | False alarm rate | Precision | Accuracy |",
              "|---:|---:|---:|---:|---:|"]
    for op in r["operating_points"]:
        lines.append(f"| {op['threshold']:.2f} | {pct(op['detection_rate'])} | {pct(op['false_alarm_rate'])} | "
                     f"{pct(op['precision'])} | {pct(op['accuracy'])} |")
    lines.append("")
    if "comparison" in r:
        lines += ["## Comparison with scikit-learn (KDDTest+)", "",
                  "| Model | Fit time | Predict time per flow | Accuracy | Macro F1 | Detection rate | False alarm rate | ROC AUC |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in r["comparison"]:
            lines.append(f"| {row['model']} | {row['fit_s']:.1f} s | {row['predict_us']:.1f} us | "
                         f"{pct(row['accuracy'])} | {pct(row['macro_f1'])} | {pct(row['detection_rate'])} | "
                         f"{pct(row['false_alarm_rate'])} | {row['roc_auc']:.4f} |")
        lines.append("")
    lines += [f"Inference cost of the saved model: {r['inference_us_per_flow']:.1f} us per flow "
              "(batch of the whole test set).", ""]
    return "\n".join(lines)
