"""Live detection server: replays KDDTest+ flows through the model and streams
the verdicts to the browser with Server-Sent Events. Standard library only.

Endpoints
  GET /                 dashboard (files from web/)
  GET /api/info         model and data set description
  GET /api/stream       text/event-stream; query: speed (flows per second), start
"""

from __future__ import annotations

import json
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .data import CLASSES, CATEGORICAL, NUMERIC, Dataset
from .features import Encoder
from .forest import RandomForest
from .pipeline import attack_score

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
TICK = 0.1  # seconds between batches
MAX_SPEED = 5000


def flow_records(data: Dataset, start: int, proba: np.ndarray) -> list[list]:
    """Compact rows: [index, protocol, service, flag, duration, src_bytes,
    dst_bytes, attack name, true class, predicted class, attack score,
    most likely attack class]. The last field names the attack category to show
    when a flow is flagged at a threshold below 0.5 while normal is still the top class."""
    num = {name: i for i, name in enumerate(NUMERIC)}
    cat = {name: i for i, name in enumerate(CATEGORICAL)}
    score = attack_score(proba)
    pred = proba.argmax(axis=1)
    top_attack = 1 + proba[:, 1:].argmax(axis=1)
    cats = data.category
    rows = []
    for k in range(len(data)):
        rows.append([
            start + k,
            data.categorical[k, cat["protocol_type"]],
            data.categorical[k, cat["service"]],
            data.categorical[k, cat["flag"]],
            int(data.numeric[k, num["duration"]]),
            int(data.numeric[k, num["src_bytes"]]),
            int(data.numeric[k, num["dst_bytes"]]),
            str(data.attack[k]),
            int(cats[k]),
            int(pred[k]),
            round(float(score[k]), 4),
            int(top_attack[k]),
        ])
    return rows


class Replay:
    def __init__(self, forest: RandomForest, encoder: Encoder, test: Dataset) -> None:
        self.forest = forest
        self.encoder = encoder
        self.test = test
        self.X = encoder.transform(test.numeric, test.categorical)
        self.lock = threading.Lock()
        self.scored = 0
        self.batches = 0
        self.score_seconds = 0.0

    def batch(self, start: int, count: int) -> list[list]:
        idx = (start + np.arange(count)) % len(self.test)
        t0 = time.perf_counter()
        proba = self.forest.predict_proba(self.X[idx])
        took = time.perf_counter() - t0
        with self.lock:
            self.scored += count
            self.batches += 1
            self.score_seconds += took
        rows = flow_records(self.test.subset(idx), 0, proba)
        for row, i in zip(rows, idx):
            row[0] = int(i)
        return rows

    def info(self) -> dict:
        with self.lock:
            batch_ms = 1e3 * self.score_seconds / self.batches if self.batches else None
            batch_flows = self.scored / self.batches if self.batches else None
        return {"mode": "live", "classes": CLASSES, "flows": len(self.test),
                "trees": len(self.forest.trees_), "batch_ms": batch_ms,
                "batch_flows": batch_flows,
                "fields": ["index", "protocol", "service", "flag", "duration",
                           "src_bytes", "dst_bytes", "attack", "truth", "pred", "score",
                           "top_attack"]}


def make_handler(replay: Replay):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_DIR), **kwargs)

        def log_message(self, fmt, *args):  # keep the console quiet
            pass

        def _json(self, obj, status=200):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/api/info":
                return self._json(replay.info())
            if url.path == "/api/stream":
                return self._stream(parse_qs(url.query))
            return super().do_GET()

        def _stream(self, query):
            try:
                speed = float(query.get("speed", ["50"])[0])
                pos = int(query.get("start", ["0"])[0])
                limit = int(query.get("limit", ["0"])[0])
            except ValueError:
                return self._json({"error": "bad query"}, 400)
            speed = min(max(speed, 1.0), MAX_SPEED)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            owed = 0.0
            sent = 0
            try:
                while not limit or sent < limit:
                    owed += speed * TICK
                    n = int(owed)
                    if limit:
                        n = min(n, limit - sent)
                    if n:
                        owed -= n
                        rows = replay.batch(pos, n)
                        pos = (pos + n) % len(replay.test)
                        sent += n
                        self.wfile.write(b"data: " + json.dumps(rows).encode() + b"\n\n")
                        self.wfile.flush()
                    time.sleep(TICK)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def serve(replay: Replay, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(replay))
    server.daemon_threads = True
    return server
