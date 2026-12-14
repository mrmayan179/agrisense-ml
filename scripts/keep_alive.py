"""Keep the hosted Streamlit Community Cloud app awake using a headless Chromium visit."""

import os
import re
import sys
import time
from playwright.sync_api import sync_playwright

APP_URL = os.environ.get("STREAMLIT_APP_URL", "https://agrisense-ml.streamlit.app/")
WAKE_PATTERN = re.compile(r"get this app back up", re.IGNORECASE)


def wake_streamlit_app(url: str) -> None:
    print(f"Visiting: {url}")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 720})
        page = context.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(8000)

        woke_up = False
        # Check main page and any embedded frames for Streamlit Cloud's sleep wake button
        targets = [page, *page.frames]
        for target in targets:
            try:
                btn = target.get_by_role("button", name=WAKE_PATTERN)
                if btn.count() > 0 and btn.first.is_visible():
                    print("App appears asleep — clicking wake-up button...")
                    btn.first.click(timeout=10000)
                    woke_up = True
                    break
            except Exception:
                continue

        if woke_up:
            # Give Streamlit Cloud container time to boot back up
            for step in range(1, 13):
                page.wait_for_timeout(10000)
                title = page.title()
                print(f"  Boot wait {step * 10}s | title={title!r}")
                if "agrisense" in title.lower():
                    break
        else:
            # Hold open briefly so WebSocket activity registers cleanly
            time.sleep(12)

        print(f"FINAL_TITLE: {page.title()!r}")
        print(f"STATUS: {'WOKE_UP' if woke_up else 'ALREADY_AWAKE'}")
        browser.close()


if __name__ == "__main__":
    try:
        wake_streamlit_app(APP_URL)
    except Exception as exc:
        print(f"KEEP_ALIVE_ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
