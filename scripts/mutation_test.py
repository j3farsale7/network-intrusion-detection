"""Bug injection: plant known bugs one at a time and check the tests catch each.

Each mutant copies the project to a temporary directory, applies one small
source edit, and runs the test suite. A mutant is "caught" when at least one
test fails. Results go to results/mutation.md.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 180

MUTANTS = [
    ("Gini uses p instead of p squared", "ids/tree.py",
     "imp = 1.0 - float(np.sum(p * p))", "imp = 1.0 - float(np.sum(p))"),
    ("Threshold at the left value, not the midpoint", "ids/tree.py",
     "t = xs[i] / 2.0 + xs[i + 1] / 2.0", "t = xs[i]"),
    ("Query equal to a threshold goes right", "ids/tree.py",
     "go_left = X[r, self.feature_[nd]] <= self.threshold_[nd]",
     "go_left = X[r, self.feature_[nd]] < self.threshold_[nd]"),
    ("Split score forgets the right child", "ids/tree.py",
     "proxy = (cum * cum).sum(axis=1) / n_left + (right_counts * right_counts).sum(axis=1) / n_right",
     "proxy = (cum * cum).sum(axis=1) / n_left"),
    ("min_samples_leaf off by one", "ids/tree.py",
     "valid &= (n_left >= min_leaf) & (n_right >= min_leaf)",
     "valid &= (n_left > min_leaf) & (n_right > min_leaf)"),
    ("Duplicate values not merged", "ids/tree.py",
     "valid = xs[1:] > xs[:-1] + FEATURE_THRESHOLD", "valid = xs[1:] >= xs[:-1]"),
    ("max_depth check off by one", "ids/tree.py",
     "if (depth >= max_depth or", "if (depth > max_depth or"),
    ("Constant features counted as visited", "ids/tree.py",
     "continue  # constant in this node, does not count as visited",
     "visited += 1; continue"),
    ("Children swapped at prediction", "ids/tree.py",
     "node[r] = np.where(go_left, self.left_[nd], self.right_[nd])",
     "node[r] = np.where(go_left, self.right_[nd], self.left_[nd])"),
    ("Bootstrap without replacement", "ids/forest.py",
     "sample = rng.integers(0, len(y), len(y))", "sample = rng.permutation(len(y))"),
    ("Forest uses only the first tree", "ids/forest.py",
     "return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)",
     "return self.trees_[0].predict_proba(X)"),
    ("Confusion matrix transposed", "ids/metrics.py",
     "np.add.at(cm, (y_true, y_pred), 1)", "np.add.at(cm, (y_pred, y_true), 1)"),
    ("Precision divides by actual positives", "ids/metrics.py",
     "precision = _safe_div(tp, tp + fp)", "precision = _safe_div(tp, tp + fn)"),
    ("ROC ignores tied scores", "ids/metrics.py",
     "last_of_run = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]",
     "last_of_run = np.arange(len(s))"),
    ("False alarm rate uses the wrong denominator", "ids/metrics.py",
     '"false_alarm_rate": float(_safe_div(fp, fp + tn)),',
     '"false_alarm_rate": float(_safe_div(fp, tp + fp)),'),
    ("Unknown category mapped to the first value", "ids/features.py",
     "i = index.get(v)", "i = index.get(v, 0)"),
    ("Encoder refits on the data it transforms", "ids/features.py",
     "        assert self.vocab is not None, \"fit() first\"\n        n = numeric.shape[0]",
     "        self.fit(categorical)\n        n = numeric.shape[0]"),
    ("Wrong attack category for neptune", "ids/data.py",
     '"neptune": "dos"', '"neptune": "probe"'),
    ("Server sends P(normal) instead of the attack score", "ids/server.py",
     "score = attack_score(proba)", "score = proba[:, 0]"),
    ("Server replay does not wrap around", "ids/server.py",
     "idx = (start + np.arange(count)) % len(self.test)",
     "idx = np.minimum(start + np.arange(count), len(self.test) - 1)"),
]


def run_mutant(src: str, old: str, new: str, path: str) -> tuple[bool, str, float]:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "proj"
        shutil.copytree(ROOT / "ids", work / "ids")
        shutil.copytree(ROOT / "tests", work / "tests")
        shutil.copytree(ROOT / "web", work / "web")
        target = work / path
        text = target.read_text()
        if text.count(old) != 1:
            raise SystemExit(f"mutant source not found exactly once in {path}: {old!r}")
        target.write_text(text.replace(old, new))
        t0 = time.perf_counter()
        try:
            proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                                   "tests"], cwd=work, capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return True, f"(suite hung, stopped after {TIMEOUT} s)", time.perf_counter() - t0
        took = time.perf_counter() - t0
        failed = [l.split("::")[0].replace("FAILED ", "") + "::" + l.split("::")[1].split(" ")[0]
                  for l in proc.stdout.splitlines() if l.startswith("FAILED")]
        return proc.returncode != 0, failed[0] if failed else "", took


def main() -> int:
    rows = []
    for name, path, old, new in MUTANTS:
        caught, test, took = run_mutant(name, old, new, path)
        rows.append((name, path, caught, test))
        print(f"{'CAUGHT ' if caught else 'MISSED '} {name}  ({took:.1f} s)  {test}")
    caught = sum(r[2] for r in rows)
    lines = ["# Bug injection results", "",
             f"{caught} of {len(rows)} injected bugs were caught by the test suite.", "",
             "| Injected bug | File | Caught | First failing test |", "|---|---|---|---|"]
    for name, path, ok, test in rows:
        lines.append(f"| {name} | {path} | {'yes' if ok else 'NO'} | {test.replace('tests/', '')} |")
    out = ROOT / "results" / "mutation.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"\n{caught}/{len(rows)} caught, wrote {out}")
    return 0 if caught == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
