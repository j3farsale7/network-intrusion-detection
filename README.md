# Network Intrusion Detection with a Live Dashboard

I started working on this project in April 2026.

A machine learning intrusion detection system for network traffic, trained on the
public NSL-KDD data set. The detector is a random forest that I wrote from scratch in
NumPy (CART trees, bootstrap sampling, random feature subsets). Its trees are checked
node by node against scikit-learn, which serves as an independent reference model. A
small Python server replays the test traffic through the model one flow at a time and
streams the verdicts to a browser dashboard with live charts, an alert feed and an
adjustable alert threshold.

![Dashboard](docs/dashboard.png)

## Headline results

Attack versus normal at the default threshold of 0.5, 100-tree forest
(full tables in [results/results.md](results/results.md)):

| Test set | Flows | Accuracy | Detection rate | False alarm rate | Precision | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| 20% hold-out of KDDTrain+ | 25195 | 99.90% | 99.83% | 0.03% | 99.97% | 0.9999 |
| KDDTest+ | 22544 | 78.61% | 64.47% | 2.71% | 96.92% | 0.9587 |
| KDDTest-21 (hard subset) | 11850 | 59.32% | 52.99% | 12.17% | 95.15% | 0.8156 |

* The from-scratch tree matches scikit-learn node by node on 300 random problems. Where
  the two pick different splits, the test proves that the two splits score exactly the
  same.
* 20 bugs were planted on purpose, one at a time, and the test suite caught all 20
  ([results/mutation.md](results/mutation.md)).
* At a threshold of 0.3 the same model catches 74.3% of KDDTest+ attacks with a 3.3%
  false alarm rate (see the trade-off table below).
* The gap between 99.8% and 64.5% detection is the main finding. KDDTest+ contains 17
  attack types that never appear in training, and only 33.7% of those flows are
  detected, against 77.2% for attack types the model has seen.

## Contents

1. [Architecture](#architecture)
2. [How it works](#how-it-works)
3. [Design decisions and trade-offs](#design-decisions-and-trade-offs)
4. [Verification](#verification)
5. [Results](#results)
6. [Running it yourself](#running-it-yourself)
7. [Limitations and future work](#limitations-and-future-work)
8. [Licence](#licence)

## Architecture

![Architecture](docs/architecture.svg)

| Path | What it does |
|---|---|
| `ids/data.py` | Downloads NSL-KDD, checks SHA-256 hashes, parses the 41 features, maps 39 attack names to 4 categories |
| `ids/features.py` | One-hot encodes protocol, service and flag (vocabulary from training data only) |
| `ids/tree.py` | CART decision tree: Gini impurity, exhaustive best split, depth-first growth, vectorised prediction |
| `ids/forest.py` | Random forest: bootstrap samples, sqrt(n) features per split, parallel training, `.npz` save and load |
| `ids/metrics.py` | Confusion matrix, precision, recall, F1, detection and false alarm rates, ROC curve and AUC |
| `ids/pipeline.py` | Train, evaluate on three test sets, compare with scikit-learn, write `results/` |
| `ids/server.py` | Standard library HTTP server, scores flows on demand, streams them with Server-Sent Events |
| `ids/figures.py` | Draws the SVG figures in `docs/` from `results/metrics.json` |
| `web/` | Dashboard (plain HTML, CSS and JavaScript, no frameworks) |
| `tests/` | 555 tests: reference comparisons on random data, unit tests, end-to-end server test |
| `scripts/mutation_test.py` | Bug injection runner |

## How it works

**Data.** NSL-KDD (Tavallaee et al., 2009) is a cleaned version of the KDD Cup 1999
intrusion data. Each record summarises one network connection with 41 features: basic
TCP/IP fields (duration, protocol, service, flag, bytes each way), content features
(failed logins, root shells, file creations) and traffic statistics over a time and a
host window (for example, how many connections went to the same host in the last two
seconds). Each record is labelled normal or with one of 39 attacks, grouped into four
categories: denial of service (dos), probing (probe), remote to local (r2l) and user to
root (u2r). The official split is KDDTrain+ (125,973 flows) and KDDTest+ (22,544
flows). KDDTest-21 is the 11,850 test flows that at least one of the original
authors' 21 reference classifiers got wrong.

**Features.** The 38 numeric features are used as they are, because trees only compare
values against thresholds and are unaffected by scaling. The three text features are
one-hot encoded, giving 122 inputs. The vocabulary comes from training data only. A
service that appears only in the test file becomes an all-zero block.

**Decision tree.** At each node the tree sorts the node's samples by each candidate
feature, computes the class counts on each side of every possible cut with a single
cumulative sum, and picks the cut that maximises
`sum_k L_k^2 / n_L + sum_k R_k^2 / n_R`, which is the same as minimising the weighted
Gini impurity of the two children. Thresholds sit halfway between consecutive distinct
values. Growth stops at pure nodes, at `max_depth`, or when a child would be smaller than
`min_samples_leaf`. Prediction walks all samples down the tree at once with NumPy
indexing, one level per step.

**Random forest.** Each of the 100 trees is grown on a bootstrap sample (125,973 draws
with replacement) and considers a random subset of 11 features (the square root of 122)
at every split. The forest's class probabilities are the average of the trees' leaf
distributions. The attack score is `1 - P(normal)`, and a flow raises an alert when the
score reaches the threshold.

**Live detection.** `python -m ids serve` loads the saved model and the test file. When
the dashboard opens `/api/stream?speed=50`, the server takes the next batch of flows
every 100 ms, scores them with the forest at that moment, and sends one Server-Sent
Event per batch. The browser keeps every verdict, so moving the threshold slider
recomputes the detection rate, false alarm rate, precision, category counts and alert
feed over all flows seen so far. If no server is reachable (for example on GitHub
Pages), the page loads `web/replay.json`, which holds 4,000 flows scored in advance,
and plays them in a loop.

## Design decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Write the tree and forest from scratch | Shows the algorithm, not a library call, and gives full control over split rules and serialisation | 14 to 28 times slower to train than scikit-learn's compiled code (table below) |
| Follow scikit-learn's split rules exactly | Makes an independent, widely used implementation usable as a node-by-node reference model | Inherits its conventions (midpoint thresholds, 1e-7 equality tolerance) |
| Random forest rather than a neural network | Strong on tabular data, needs no feature scaling, gives probabilities and feature importances, trains in about 90 s on a laptop | Larger model (63,170 nodes) and slower per-flow scoring than a linear model |
| Report the hold-out, KDDTest+ and KDDTest-21 side by side | A random split of the training file hides the hard part of this problem: new attack types | Headline numbers look worse than the 99% often quoted |
| Default threshold 0.5, chosen before seeing test data | Keeps the test set honest | Not the best operating point; the slider and trade-off table show the alternatives |
| Standard library HTTP server and Server-Sent Events | No web framework to install; SSE is one-way, which is all a feed needs, and browsers reconnect on their own | One thread per viewer; fine for a demo, not for many users |
| Plain JavaScript and SVG in the dashboard | No build step, loads from any static host, easy to read | More hand-written chart code than a charting library |
| Static replay mode | The dashboard can be hosted for free on GitHub Pages | Replay scores are computed in advance, not live |

## Verification

The bar for this project is that every computation is checked against something
independent, on random inputs, and that the checks are themselves proven to catch
mistakes.

**Reference model.** scikit-learn plays the role of the golden model:

| Check | Inputs | What must agree |
|---|---|---|
| Tree structure | 300 random problems: 1 to 7 features, 2 to 4 classes, 20 to 400 samples, label noise, repeated values, constant features, four depth limits, three leaf sizes | Every node's sample count, impurity, class distribution, split feature and threshold. Where the two libraries pick different splits, both splits must score exactly the same (a tie). |
| Ties stay rare | Same 300 problems | Proven ties are under 10% of compared nodes (measured: 6%) |
| Predictions | Every tie-free problem (more than 100 of them), 500 fresh query points each | Identical classes and probabilities |
| Feature importances | Tie-free problems | Equal to 1e-9 |
| Metrics | 100 random label sets of 2 to 5 classes; 100 random score sets with heavy ties | Confusion matrix, per-class precision, recall, F1, macro and weighted F1, accuracy, the whole ROC curve and AUC |
| One-hot encoding | Random categorical data including unseen values | Bit-identical to `OneHotEncoder(handle_unknown="ignore")` |
| Forest | 5 random problems | Accuracy within 5 points of scikit-learn's forest |

Why ties need care: scikit-learn visits features in a random order, so when two
features split a node equally well its choice depends on its random state. The
comparison walks both trees together and, at any node where they differ, recomputes
both splits on that node's samples and requires the same score. Only then does it skip
the two subtrees.

**Other tests.** Parsing of real NSL-KDD rows, schema and label mapping, stopping
rules, bootstrap sampling, determinism under parallel training, save and load, the
order of tied scores, a value exactly at a threshold, and an end-to-end server test
that starts the HTTP server, reads the event stream and checks every streamed score
against the model.

**Bug injection.** `make mutation` copies the project to a temporary folder, plants one
bug, runs the tests, and repeats for 20 bugs:

| Planted bug | Caught by |
|---|---|
| Gini uses p instead of p squared | `test_forest.py::test_trees_differ` |
| Threshold at the left value, not the midpoint | `test_tree_reference.py::test_ties_are_rare` |
| Query equal to a threshold goes right | `test_tree_reference.py::test_value_equal_to_threshold_goes_left` |
| Split score forgets the right child | `test_forest.py::test_accuracy_close_to_scikit_learn[1]` |
| min_samples_leaf off by one | `test_tree_reference.py::test_tree_matches_scikit_learn[0]` |
| Duplicate values not merged | `test_tree_reference.py::test_tree_matches_scikit_learn[0]` |
| max_depth check off by one | `test_tree_reference.py::test_tree_matches_scikit_learn[1]` |
| Constant features counted as visited | `test_tree_reference.py::test_constant_features_do_not_use_up_the_feature_budget` |
| Children swapped at prediction | `test_forest.py::test_accuracy_close_to_scikit_learn[0]` |
| Bootstrap without replacement | `test_forest.py::test_bootstrap_draws_with_replacement` |
| Forest uses only the first tree | `test_forest.py::test_accuracy_close_to_scikit_learn[0]` |
| Confusion matrix transposed | `test_metrics_reference.py::test_multiclass_metrics[0]` |
| Precision divides by actual positives | `test_metrics_reference.py::test_multiclass_metrics[0]` |
| ROC ignores tied scores | `test_metrics_reference.py::test_roc_with_ties[0]` |
| False alarm rate uses the wrong denominator | `test_metrics_reference.py::test_binary_rates_hand_example` |
| Unknown category mapped to the first value | `test_features.py::test_matches_scikit_learn_one_hot` |
| Encoder refits on the data it transforms | `test_features.py::test_matches_scikit_learn_one_hot` |
| Wrong attack category for neptune | `test_data.py::test_parse_shapes_and_labels` |
| Server sends P(normal) instead of the attack score | `test_server.py::test_stream_scores_match_model` |
| Server replay does not wrap around | `test_server.py::test_stream_scores_match_model` |

The first run of this table caught 18 of 20. "Constant features counted as visited"
was missed because no test used a feature budget smaller than the feature count, and
"query equal to a threshold" was planted where it could not matter (no training value
ever equals a midpoint threshold). Both gaps now have a test.

**CI.** GitHub Actions runs the tests on Python 3.10 and 3.12, downloads the data, runs
a reduced pipeline (`make quick`) and redraws the figures. A second job runs the bug
injection and fails unless all 20 bugs are caught.

## Results

All numbers below come from `make all` on a 4-core machine and are reproduced in
[results/results.md](results/results.md) and `results/metrics.json`.

### Five classes on KDDTest+

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| normal | 9711 | 66.56% | 97.33% | 79.06% |
| dos | 7458 | 96.42% | 82.98% | 89.20% |
| probe | 2421 | 85.90% | 61.92% | 71.96% |
| r2l | 2754 | 97.70% | 6.17% | 11.61% |
| u2r | 200 | 66.67% | 2.00% | 3.88% |
| macro average | | 82.65% | 50.08% | 51.14% |

Five-class accuracy is 76.80%.

![Confusion matrix](docs/confusion_matrix.svg)

The model is very good at flooding and scanning attacks, which have clear traffic
signatures, and poor at r2l and u2r. Those attacks look like ordinary sessions in the
connection-level features: a password guess or a buffer overflow is mostly in the
payload, which NSL-KDD only summarises in a few counters. Most r2l and u2r flows are
classed as normal.

### Known versus novel attack types

| Attack group (KDDTest+) | Flows | Detected |
|---|---:|---:|
| Types also present in training | 9083 | 77.17% |
| Types never seen in training | 3750 | 33.73% |

![Detection by attack type](docs/detection_by_attack.svg)

Novel types that resemble known ones are still caught (saint is a scanner like satan,
99% detected). Types with a new mechanism are not (mailbomb, snmpguess, snmpgetattack
and processtable at 0 to 4%). Even the known type guess_passwd is missed completely: its
test flows differ from the training examples of the same attack, a well-known property
of this data set.

![Generalisation](docs/generalisation.svg)

The same training recipe scores 99.8% detection on a random 20% hold-out of the training
file and 64.5% on KDDTest+. A random split only measures how well the model has learned
attacks it has already seen.

### Alert threshold trade-off

| Threshold | Detection rate | False alarm rate | Precision | Accuracy |
|---:|---:|---:|---:|---:|
| 0.50 | 64.47% | 2.71% | 96.92% | 78.61% |
| 0.40 | 67.77% | 2.87% | 96.89% | 80.42% |
| 0.30 | 74.27% | 3.33% | 96.72% | 83.92% |
| 0.20 | 78.31% | 7.54% | 93.21% | 84.41% |
| 0.10 | 87.17% | 9.32% | 92.52% | 88.68% |
| 0.05 | 91.68% | 10.17% | 92.25% | 90.88% |

![ROC curve](docs/roc.svg)

The ranking is much better than the 0.5 cut-off suggests (ROC AUC 0.959): many attacks
get a small but non-zero attack score. These operating points are read off the test
set to show the trade-off. Choosing a threshold from them and then reporting its score
as the result would be tuning on test data, so the headline keeps 0.5.

### Comparison with scikit-learn

| Model (KDDTest+) | Fit time | Predict time per flow | Accuracy | Macro F1 | Detection rate | False alarm rate | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decision tree (this project) | 26.2 s | 0.7 us | 76.53% | 52.76% | 63.75% | 2.79% | 0.8048 |
| Decision tree (scikit-learn) | 1.8 s | 0.3 us | 75.91% | 51.96% | 63.24% | 3.64% | 0.7980 |
| Random forest, 100 trees (this project) | 88.6 s | 54.7 us | 76.80% | 51.14% | 64.47% | 2.71% | 0.9587 |
| Random forest, 100 trees (scikit-learn) | 3.2 s | 3.4 us | 74.13% | 49.14% | 62.12% | 2.68% | 0.9562 |

Accuracy is on par (the forests differ only in their random draws). Speed is not:
scikit-learn's tree builder is compiled Cython, mine is NumPy driven from Python. The
forest is the better detector even though its accuracy is close to a single tree's: its
averaged probabilities rank flows far better (AUC 0.959 against 0.805), which is what
makes the threshold useful.

![Feature importance](docs/feature_importance.svg)

## Running it yourself

Everything runs on a laptop with free tools. Training takes about 1.5 minutes on 4
cores and the full `make all` about 5 minutes.

### 1. Install the tools

**Windows (WSL).** Open PowerShell and run `wsl --install` if you do not have WSL yet,
then open the Ubuntu terminal:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip make git
```

**Ubuntu or Debian.** The same `apt install` line.

**macOS.** Install the Xcode command line tools (`xcode-select --install`, which gives
`make` and `git`) and Python 3.10 or newer from python.org or Homebrew
(`brew install python`).

### 2. Get the code and the Python packages

```bash
git clone https://github.com/j3farsale7/network-intrusion-detection.git
cd network-intrusion-detection
make setup
source .venv/bin/activate
```

If you have the folder on Windows already, open it from WSL instead of cloning, for
example `cd "/mnt/c/Users/<you>/Desktop/New Projects/Networking/network-intrusion-detection"`.

`make setup` creates a virtual environment in `.venv` and installs NumPy and Matplotlib
(needed to run) plus scikit-learn and pytest (needed for the reference checks and
tests). Run `source .venv/bin/activate` again in every new terminal.

### 3. Run the whole pipeline

```bash
make all
```

This downloads the data, trains, evaluates, draws the figures, exports the replay file
and runs the tests. You can also run the steps one at a time:

```bash
make data        # download NSL-KDD into data/ and verify the SHA-256 hashes
make train       # about 90 s: train the 100-tree forest into models/
make evaluate    # about 3.5 min: three test sets plus the scikit-learn comparison
make figures     # redraw docs/*.svg from results/metrics.json
make replay      # write web/replay.json for the static demo
make test        # 555 tests, about 20 s
```

Sample output of `make train`:

```
python3 -m ids train --trees 100 --jobs 4
training random forest: 100 trees on 125973 flows, 122 features, 4 worker(s)
done in 91.5 s, 63170 nodes in total
saved .../models/forest.npz and .../models/encoder.json
```

`make evaluate` prints the same tables as [results/results.md](results/results.md). How
to read them:

* **Detection rate** is the share of attack flows that raised an alert (recall on
  attacks). **False alarm rate** is the share of normal flows that raised an alert.
  **Precision** is the share of alerts that were real attacks.
* **ROC AUC** measures how well the score ranks attacks above normal traffic at every
  threshold at once (1.0 is perfect, 0.5 is chance).
* In the confusion matrix, rows are what the flow really was and columns what the model
  said. A large first column means attacks being waved through as normal.

The forest is trained with fixed random seeds, so you should get the same model (63,170
nodes) and the same accuracy figures. Only timings depend on your machine.

### 4. Open the live dashboard

```bash
make serve
```

Then open <http://127.0.0.1:8000> in a browser (from WSL, open it in your normal
Windows browser). The badge in the top right says **live** when the page is talking to
the server. Things to try:

* Move the **alert threshold** slider to 0.3 and watch the detection rate jump while
  the false alarm rate barely moves. Push it to 0.05 and the false alarms climb.
* Tick **also show missed attacks** in the alert feed to see what slips through. Most
  misses are r2l attacks such as guess_passwd and warezmaster.
* Raise the **speed** to 1000 flows/s to get through the test set quickly; the
  confusion matrix converges towards the table above.
* Hover over any bar, histogram bin or matrix cell for exact numbers.

Stop the server with Ctrl+C. Use `make serve PORT=8080` if port 8000 is taken.

### 5. Static demo (no server)

`make site` copies the dashboard and `web/replay.json` into `site/`. Open it with any
static web server, for example `python3 -m http.server -d site 8001`, and the badge
says **replay**. To publish it on GitHub Pages, go to the repository Settings, Pages,
set Source to GitHub Actions, then run the "Dashboard demo on GitHub Pages" workflow
from the Actions tab.

### 6. Bug injection

```bash
make mutation
```

Takes 2 to 3 minutes. Each line says CAUGHT or MISSED with the first failing test, and
the summary is written to `results/mutation.md`. The command fails if any bug is missed.

### 7. Extending it

* **Another model.** Anything with `fit(X, y, n_classes)` and `predict_proba(X)` can be
  added to `compare_with_reference` in `ids/pipeline.py` and saved like the forest.
* **More trees or a quick run.** `make train TREES=300`, or
  `python -m ids train --trees 10 --sample 20000` for a fast experiment (then
  `python -m ids evaluate --sample 20000`).
* **Another data set.** Write a loader that returns `ids.data.Dataset` (numeric matrix,
  categorical columns, labels); the encoder, model, metrics and dashboard work unchanged
  if the class list stays the same.
* **A new planted bug.** Add a line to `MUTANTS` in `scripts/mutation_test.py` with the
  file, the original code and the broken code.
* **Dashboard screenshot.** `scripts/screenshot.py` captures `docs/dashboard.png` from a
  running server (needs `pip install playwright`).

## Limitations and future work

* **NSL-KDD is old.** The traffic was generated in 1998 and lacks modern protocols,
  encryption and attack styles. It is still the standard benchmark for comparing methods
  on the novel-attack problem, which is why it is used here. Moving to CIC-IDS2017 or
  UNSW-NB15 (flow features from real packet captures) is the obvious next step.
* **No packet capture.** The server replays labelled records rather than sniffing live
  traffic. A front end that turns packets into the same features (for example with
  Zeek, inside a Mininet network running real attacks) would close that loop.
* **Novel attacks.** A supervised classifier only recognises what it has seen. An anomaly
  detector trained on normal traffic only (isolation forest or an autoencoder), combined
  with the forest, should raise detection of new attack types.
* **r2l and u2r.** These classes are rare and look normal at the connection level. Class
  weights or cost-sensitive training would trade some false alarms for more of them.
* **Speed.** Training is 14 to 28 times slower than compiled code, and forest scoring 16 times slower.
  Precomputing sort orders per feature, or histogram-based splits, would close much of
  the gap.
* **Server scale.** One thread per viewer and no authentication; fine for a local demo.

## Licence

MIT, see [LICENSE](LICENSE). NSL-KDD is published by the Canadian Institute for
Cybersecurity, University of New Brunswick; it is downloaded at run time and not
included in this repository.
