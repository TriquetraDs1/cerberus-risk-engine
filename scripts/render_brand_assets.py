#!/usr/bin/env python
"""Render the PNG brand assets from their HTML/SVG sources with headless Chrome or Edge.

    python scripts/render_brand_assets.py                      # social card, Open Graph, Apple icon
    python scripts/render_brand_assets.py --dashboard-url http://localhost:3000
                                                              # + dashboard screenshots for the README

Sources live in docs/assets/src/. Nothing here needs a network or an API key. The dashboard
screenshots need the dashboard running (and `scripts/export_dashboard_data.py` run first, so
they show the current numbers).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "assets" / "src"
OUT = ROOT / "docs" / "assets"

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "microsoft-edge",
]

SCREENSHOTS = {  # filename -> (dashboard path, viewport height)
    "dashboard-queue.png": ("/", 900),
    "dashboard-rings.png": ("/rings", 900),
    # tall enough to include the "what the headline doesn't show" audit panel below the chart
    "dashboard-adversarial.png": ("/adversarial", 2760),
}


def find_browser() -> str:
    for candidate in BROWSERS:
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    raise SystemExit("No Chrome/Edge found; install one or pass the PNGs through another renderer.")


def shot(browser: str, url: str, out: Path, width: int, height: int, wait_ms: int = 0) -> None:
    cmd = [
        browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        f"--window-size={width},{height}", f"--screenshot={out}",
    ]
    if wait_ms:
        cmd.append(f"--virtual-time-budget={wait_ms}")
    cmd.append(url)
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    print(f"Wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard-url", help="also screenshot the running dashboard at this base URL")
    args = parser.parse_args()
    browser = find_browser()

    shot(browser, (SRC / "social-preview.html").as_uri(), OUT / "social-preview.png", 1280, 640)
    og = ROOT / "dashboard" / "app" / "opengraph-image.png"
    shot(browser, (SRC / "opengraph.html").as_uri(), og, 1200, 630)
    shutil.copyfile(og, ROOT / "dashboard" / "app" / "twitter-image.png")
    shot(browser, (SRC / "apple-icon.svg").as_uri(), ROOT / "dashboard" / "app" / "apple-icon.png", 180, 180)

    if args.dashboard_url:
        base = args.dashboard_url.rstrip("/")
        for name, (path, height) in SCREENSHOTS.items():
            shot(browser, base + path, OUT / name, 1440, height, wait_ms=6000)


if __name__ == "__main__":
    sys.exit(main())
