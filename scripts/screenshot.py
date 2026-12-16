"""Capture docs/dashboard.png from a running dashboard (optional, needs Playwright).

    pip install playwright && playwright install chromium
    make serve            # in another terminal
    python scripts/screenshot.py
"""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8000/")
p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "docs" / "dashboard.png"))
p.add_argument("--wait", type=float, default=20, help="seconds of traffic before the capture")
p.add_argument("--threshold", default="0.3")
p.add_argument("--chrome", default=None, help="path to a Chrome binary to use instead")
args = p.parse_args()

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=args.chrome, args=["--no-proxy-server"])
    page = browser.new_page(viewport={"width": 1400, "height": 900}, color_scheme="light")
    page.goto(args.url)
    page.eval_on_selector("#threshold",
                          f"e => {{ e.value = '{args.threshold}'; e.dispatchEvent(new Event('input')); }}")
    page.wait_for_timeout(args.wait * 1000)
    page.screenshot(path=args.out, full_page=True)
    browser.close()
print(f"wrote {args.out}")
