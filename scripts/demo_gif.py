"""Record a short animated demo (GIF) of the dashboard for the README.

Usage (with the app running on :8501):
    python scripts/demo_gif.py --chrome /usr/bin/google-chrome
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "demo.gif"
WIDTH = 1100  # output width in px; keeps the GIF small enough for GitHub


def grab(page) -> Image.Image:
    img = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
    h = int(img.height * WIDTH / img.width)
    return img.resize((WIDTH, h), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--chrome", default=None)
    args = ap.parse_args()
    frames: list[tuple[Image.Image, int]] = []  # (frame, duration ms)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome) if args.chrome else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 900})
        page.goto(args.url)
        page.wait_for_selector("text=Prioritised actions", timeout=60_000)
        page.wait_for_timeout(2500)
        frames.append((grab(page), 2500))

        def scroll(locator, hold=2200):
            locator.evaluate("el => el.scrollIntoView({block: 'start'})")
            page.wait_for_timeout(700)
            frames.append((grab(page), hold))

        scroll(page.get_by_text("Prioritised actions"), 3000)
        for tab in ["📊 Issue priorities", "📈 Trends", "🔎 Evidence explorer", "📞 Close the loop"]:
            t = page.get_by_role("tab", name=tab)
            t.click()
            page.wait_for_timeout(2200)
            if tab == "🔎 Evidence explorer":
                box = page.get_by_placeholder("e.g. leaked, refund, salty")
                box.fill("leaked")
                box.press("Enter")
                page.wait_for_timeout(2000)
            scroll(t, 2600)
            if tab == "📊 Issue priorities":
                scroll(page.get_by_text("Where sentiment breaks down"), 2400)
        browser.close()

    imgs = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f, _ in frames]
    imgs[0].save(OUT, save_all=True, append_images=imgs[1:], duration=[d for _, d in frames],
                 loop=0, optimize=True)
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(imgs)} frames)")


if __name__ == "__main__":
    main()
