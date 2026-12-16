# Network intrusion detection on NSL-KDD with a live dashboard.
# Run "make help" for the list of targets.

PYTHON ?= python3
TREES  ?= 100
JOBS   ?= 4
PORT   ?= 8000

DATA  = data/KDDTrain+.txt data/KDDTest+.txt
MODEL = models/forest.npz

.PHONY: help setup data train evaluate figures replay serve test mutation quick all site clean distclean

help:
	@echo "make setup      create .venv and install the Python packages"
	@echo "make data       download NSL-KDD (checksums verified)"
	@echo "make train      train the random forest ($(TREES) trees) into models/"
	@echo "make evaluate   score the test sets, compare with scikit-learn, write results/"
	@echo "make figures    redraw the SVG figures in docs/ from results/metrics.json"
	@echo "make replay     write web/replay.json for the static (no server) demo"
	@echo "make serve      run the live dashboard on http://127.0.0.1:$(PORT)"
	@echo "make test       run the test suite"
	@echo "make mutation   plant 20 known bugs and check the tests catch each one"
	@echo "make all        data, train, evaluate, figures, replay, test"
	@echo "make quick      small fast pipeline run (10 trees, 20000 flows), used by CI"
	@echo "make site       copy the static dashboard to site/ for GitHub Pages"
	@echo "make clean      remove caches; make distclean also removes data and models"

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements-dev.txt
	@echo "Now run: source .venv/bin/activate"

$(DATA):
	$(PYTHON) -m ids download

data: $(DATA)

$(MODEL): $(DATA)
	$(PYTHON) -m ids train --trees $(TREES) --jobs $(JOBS)

train: $(DATA)
	$(PYTHON) -m ids train --trees $(TREES) --jobs $(JOBS)

evaluate: $(MODEL)
	$(PYTHON) -m ids evaluate --jobs $(JOBS)

figures:
	$(PYTHON) -m ids figures

replay: $(MODEL)
	$(PYTHON) -m ids export-replay

serve: $(MODEL)
	$(PYTHON) -m ids serve --port $(PORT)

test:
	$(PYTHON) -m pytest -q tests

mutation:
	$(PYTHON) scripts/mutation_test.py

all: data train evaluate figures replay test

quick: $(DATA)
	$(PYTHON) -m ids train --trees 10 --sample 20000 --jobs $(JOBS)
	$(PYTHON) -m ids evaluate --sample 20000 --jobs $(JOBS) --no-compare
	$(PYTHON) -m ids export-replay --flows 500

site:
	rm -rf site
	mkdir -p site
	cp web/index.html web/style.css web/app.js web/replay.json site/
	@echo "site/ is ready for static hosting"

clean:
	rm -rf .pytest_cache site
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

distclean: clean
	rm -rf data models .venv
