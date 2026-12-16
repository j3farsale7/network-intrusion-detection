"""Command line entry point: python -m ids <command>."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import pipeline
from .data import download, load_split


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m ids", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch NSL-KDD and verify checksums")
    jobs_default = min(4, os.cpu_count() or 1)
    for name in ("train", "evaluate"):
        s = sub.add_parser(name, help="train the random forest" if name == "train"
                           else "score the test sets and write results/")
        if name == "train":
            s.add_argument("--trees", type=int, default=100)
        s.add_argument("--sample", type=int, default=None,
                       help="use a random subset of the training file (must match train)")
        s.add_argument("--jobs", type=int, default=jobs_default)
        if name == "evaluate":
            s.add_argument("--no-compare", action="store_true",
                           help="skip the scikit-learn comparison")
    s = sub.add_parser("serve", help="run the live dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s = sub.add_parser("export-replay", help="write web/replay.json for the static demo")
    s.add_argument("--flows", type=int, default=4000)
    sub.add_parser("figures", help="draw the SVG figures in docs/")
    args = p.parse_args(argv)

    if args.cmd == "download":
        download(pipeline.DATA_DIR)
    elif args.cmd == "train":
        pipeline.train(args.trees, args.sample, args.jobs)
    elif args.cmd == "evaluate":
        r = pipeline.evaluate(args.sample, args.jobs, compare=not args.no_compare)
        print(pipeline.markdown_tables(r))
        print(f"wrote {pipeline.RESULTS_DIR / 'metrics.json'} and {pipeline.RESULTS_DIR / 'results.md'}")
    elif args.cmd == "serve":
        from .server import Replay, serve
        forest, enc = pipeline.load_model()
        _, test = load_split(pipeline.DATA_DIR)
        server = serve(Replay(forest, enc, test), args.host, args.port)
        print(f"dashboard on http://{args.host}:{args.port}  (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
    elif args.cmd == "export-replay":
        from .server import Replay
        forest, enc = pipeline.load_model()
        _, test = load_split(pipeline.DATA_DIR)
        replay = Replay(forest, enc, test)
        rows = replay.batch(0, min(args.flows, len(test)))
        info = replay.info() | {"mode": "replay"}
        out = pipeline.ROOT / "web" / "replay.json"
        out.write_text(json.dumps({"info": info, "rows": rows}, separators=(",", ":")))
        print(f"wrote {out} ({len(rows)} flows, {out.stat().st_size // 1024} KB)")
    elif args.cmd == "figures":
        from .figures import draw_all
        draw_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
