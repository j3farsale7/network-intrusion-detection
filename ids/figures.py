"""SVG figures for the README, drawn from results/metrics.json (a real run)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

from .data import ATTACK_CATEGORY, CLASSES  # noqa: E402
from .pipeline import RESULTS_DIR, ROOT  # noqa: E402

DOCS = ROOT / "docs"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # one per class
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "svg.hashsalt": "ids", "font.size": 10, "font.family": "DejaVu Sans",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def _save(fig, name):
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / name, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    print(f"wrote docs/{name}")


def confusion(r):
    cm = np.array(r["test_plus"]["multiclass"]["confusion_matrix"], dtype=float)
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff"] + BLUES)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            colour = "#ffffff" if share[i, j] > 0.55 else INK
            ax.text(j, i, f"{100 * share[i, j]:.1f}%\n{int(cm[i, j])}", ha="center",
                    va="center", fontsize=8.5, color=colour)
    ax.set_xticks(range(5), CLASSES)
    ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Five-class confusion matrix on KDDTest+ (row %)")
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, "confusion_matrix.svg")


def roc(r):
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--", label="Chance")
    ax.plot(r["roc"]["fpr"], r["roc"]["tpr"], color=SERIES[0], lw=2,
            label=f"Random forest, AUC {r['test_plus']['roc_auc']:.3f}")
    for op in r["operating_points"]:
        if op["threshold"] in (0.5, 0.3, 0.1):
            ax.plot(op["false_alarm_rate"], op["detection_rate"], "o", ms=8,
                    color=SERIES[1], mec="#ffffff", mew=2, zorder=3)
            ax.annotate(f"threshold {op['threshold']:.1f}",
                        (op["false_alarm_rate"], op["detection_rate"]),
                        xytext=(10, -14), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlim(0, 0.4)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False alarm rate (normal flows flagged)")
    ax.set_ylabel("Detection rate (attacks flagged)")
    ax.set_title("Attack vs normal ROC on KDDTest+ (zoomed to FAR 0 to 40%)")
    ax.legend(loc="lower right")
    _save(fig, "roc.svg")


def by_attack(r):
    items = [(k, v) for k, v in r["per_attack_type"].items() if v["n"] >= 10]
    items.sort(key=lambda kv: kv[1]["detected"])
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(items) + 1.2))
    y = np.arange(len(items))
    colours = [SERIES[1] if v["novel"] else SERIES[0] for _, v in items]
    ax.barh(y, [100 * v["detected"] for _, v in items], color=colours, height=0.7)
    ax.set_yticks(y, [f"{k} ({ATTACK_CATEGORY[k]}, n={v['n']})" for k, v in items], fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Flows detected as attacks (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Detection rate by attack type, KDDTest+ (types with 10 or more flows)")
    for yi, (_, v) in zip(y, items):
        ax.text(100 * v["detected"] + 1, yi, f"{100 * v['detected']:.0f}%", va="center",
                fontsize=7.5, color=INK2)
    ax.set_xlim(0, 108)
    handles = [Patch(color=SERIES[0], label="Type present in training data"),
               Patch(color=SERIES[1], label="Type never seen in training")]
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    _save(fig, "detection_by_attack.svg")


def generalisation(r):
    sets = [("holdout", "20% hold-out\nof KDDTrain+"), ("test_plus", "KDDTest+"),
            ("test_21", "KDDTest-21")]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(len(sets))
    w = 0.36
    dr = [100 * r[k]["binary"]["detection_rate"] for k, _ in sets]
    far = [100 * r[k]["binary"]["false_alarm_rate"] for k, _ in sets]
    b1 = ax.bar(x - w / 2 - 0.01, dr, w, color=SERIES[0], label="Detection rate")
    b2 = ax.bar(x + w / 2 + 0.01, far, w, color=SERIES[1], label="False alarm rate")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%",
                    ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [s for _, s in sets])
    ax.set_ylim(0, 110)
    ax.set_ylabel("%")
    ax.grid(axis="x", visible=False)
    ax.set_title("Same training recipe, three test sets (threshold 0.5)")
    ax.legend(loc="upper right")
    _save(fig, "generalisation.svg")


def importance(r):
    names = [n for n, _ in r["importance"]][::-1]
    vals = [100 * v for _, v in r["importance"]][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh(range(len(vals)), vals, color=SERIES[0], height=0.7)
    ax.set_yticks(range(len(vals)), names, fontsize=8.5)
    ax.set_xlabel("Mean impurity decrease (% of total)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Top 15 features of the random forest")
    _save(fig, "feature_importance.svg")


def architecture():
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, fill="#eef5fd", edge=SERIES[0]):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fill, ec=edge, lw=1.4))
        ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=10,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=8, color=INK2,
                linespacing=1.4)

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
        if label:
            ax.text((x1 + x2) / 2 + 0.6, (y1 + y2) / 2 - 1.0, label, ha="left", va="top", fontsize=7.5, color=INK2)

    top = 25
    box(1, top, 16, 16, "NSL-KDD", "KDDTrain+ 125,973\nKDDTest+ 22,544\nSHA-256 pinned")
    box(22, top, 16, 16, "Parser and\nencoder", "\n41 features\none-hot 3 columns\n122 inputs")
    box(43, top, 17, 16, "Random forest", "from-scratch CART\n100 trees, sqrt features\nbootstrap samples")
    box(65, top, 15, 16, "Detector\nserver", "\nscores each flow\nstdlib HTTP\nServer-Sent Events")
    box(85, top, 14, 16, "Dashboard", "live charts\nalert feed\nthreshold slider")
    arrow(17.8, top + 8, 21.2, top + 8)
    arrow(38.8, top + 8, 42.2, top + 8)
    arrow(60.8, top + 8, 64.2, top + 8)
    arrow(80.8, top + 8, 84.2, top + 8)

    grey, ge = "#f4f4f4", "#9c9c9c"
    box(22, 2, 22, 15, "scikit-learn reference", "independent model:\nsame trees node by node,\nsame metrics on random data",
        fill=grey, edge=ge)
    box(49, 2, 22, 15, "Test suite", "550+ tests, random inputs,\nend-to-end server check",
        fill=grey, edge=ge)
    box(76, 2, 23, 15, "Bug injection", "20 planted bugs,\neach must fail a test", fill=grey, edge=ge)
    arrow(44.8, 9.5, 48.2, 9.5)
    arrow(75.2, 9.5, 71.8, 9.5)
    arrow(51.5, 17.6, 51.5, top - 0.6, "checks")
    _save(fig, "architecture.svg")


def draw_all():
    r = json.loads((RESULTS_DIR / "metrics.json").read_text())
    architecture()
    confusion(r)
    roc(r)
    by_attack(r)
    generalisation(r)
    importance(r)
