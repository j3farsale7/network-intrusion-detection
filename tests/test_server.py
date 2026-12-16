"""End-to-end check of the live server on a synthetic data set."""

import json
import threading
import urllib.request

import numpy as np
import pytest

from ids.data import CLASSES
from ids.features import Encoder
from ids.forest import RandomForest
from ids.server import Replay, serve

from helpers import synthetic


@pytest.fixture(scope="module")
def running():
    train, test = synthetic(600, 0), synthetic(120, 1)
    enc = Encoder().fit(train.categorical)
    forest = RandomForest(n_estimators=5).fit(
        enc.transform(train.numeric, train.categorical), train.category, len(CLASSES))
    replay = Replay(forest, enc, test)
    server = serve(replay, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", replay, forest, enc, test
    server.shutdown()


def read_events(url, want):
    rows = []
    with urllib.request.urlopen(url, timeout=10) as resp:
        assert resp.headers["Content-Type"] == "text/event-stream"
        for line in resp:
            line = line.decode().strip()
            if line.startswith("data: "):
                rows += json.loads(line[6:])
            if len(rows) >= want:
                break
    return rows


def test_info(running):
    base, *_ = running
    info = json.loads(urllib.request.urlopen(base + "/api/info").read())
    assert info["mode"] == "live"
    assert info["classes"] == CLASSES
    assert info["flows"] == 120
    assert len(info["fields"]) == 12


def test_stream_scores_match_model(running):
    base, replay, forest, enc, test = running
    rows = read_events(base + "/api/stream?speed=2000&start=100&limit=60", 60)
    assert len(rows) == 60
    idx = np.array([r[0] for r in rows])
    # Replay wraps around the end of the test set.
    np.testing.assert_array_equal(idx, (100 + np.arange(60)) % 120)
    proba = forest.predict_proba(enc.transform(test.numeric[idx], test.categorical[idx]))
    np.testing.assert_allclose([r[10] for r in rows], 1 - proba[:, 0], atol=1e-4)
    np.testing.assert_array_equal([r[9] for r in rows], proba.argmax(axis=1))
    np.testing.assert_array_equal([r[8] for r in rows], test.category[idx])
    assert [r[7] for r in rows] == list(test.attack[idx])
    assert [r[1] for r in rows] == list(test.categorical[idx, 0])
    np.testing.assert_array_equal([r[11] for r in rows], 1 + proba[:, 1:].argmax(axis=1))


def test_stream_rejects_bad_query(running):
    base, *_ = running
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(base + "/api/stream?speed=fast")
    assert err.value.code == 400


def test_dashboard_page_served(running):
    base, *_ = running
    page = urllib.request.urlopen(base + "/").read().decode()
    assert 'id="traffic"' in page
    assert urllib.request.urlopen(base + "/app.js").status == 200
