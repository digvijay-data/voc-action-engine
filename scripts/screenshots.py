"""Capture dashboard screenshots for the README.

Usage (with the app running on :8501):
    python scripts/screenshots.py --chrome /usr/bin/google-chrome
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
TABS = {
    "action_plan": "📋 Action plan",
    "priorities": "📊 Issue priorities",
    "trends": "📈 Trends",
    "themes": "🧩 Discovered themes",
    "close_the_loop": "📞 Close the loop",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--chrome", default=None, help="path to a Chrome/Chromium binary")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome) if args.chrome else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1.5)
        page.goto(args.url)
        page.wait_for_selector("text=Prioritised actions", timeout=60_000)
        page.wait_for_timeout(2500)
        page.screenshot(path=OUT / "overview.png")
        for name, label in TABS.items():
            tab = page.get_by_role("tab", name=label)
            tab.click()
            page.wait_for_timeout(2500)
            # Streamlit scrolls inside its own container: bring the tab content to the top.
            tab.evaluate("el => el.scrollIntoView({block: 'start'})")
            page.wait_for_timeout(800)
            page.screenshot(path=OUT / f"{name}.png")
        browser.close()
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
