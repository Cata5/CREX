"""Use LFM to identify the Check button on the public reCAPTCHA v3 demo."""

import argparse
import os
from pathlib import Path
import sys

from playwright.sync_api import Error as PlaywrightError, sync_playwright


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from captcha_orchestrator import route


DEMO_URL = "https://2captcha.com/demo/recaptcha-v3"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Hide Chromium.")
    parser.add_argument("--hold-seconds", type=float, default=8.0,
                        help="Time to leave the page open after clicking Check.")
    args = parser.parse_args()
    if not 0 <= args.hold_seconds <= 60:
        parser.error("--hold-seconds must be between 0 and 60.")

    browsers = ROOT / ".venv" / "ms-playwright"
    if browsers.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(browsers))

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=args.headless)
            try:
                page = browser.new_page()
                response = page.goto(DEMO_URL, wait_until="domcontentloaded", timeout=30_000)
                if response is None or not response.ok or page.url.rstrip("/") != DEMO_URL:
                    parser.exit(1, "Could not open the public reCAPTCHA v3 demo.\n")
                page.get_by_role("heading", name="reCAPTCHA v3 demo", exact=True).wait_for()
                screenshot = page.screenshot(animations="disabled", timeout=10_000)
                detected = route(image_png=screenshot, thinking=True)
                print(f"LFM: {detected.category} -> {detected.expert} | {detected.reason}",
                      flush=True)
                label = (detected.caption or {}).get("visible_text")
                if detected.category != "recaptcha_v3" or label != "Check":
                    parser.exit(1, "LFM did not identify the v3 Check button.\n")
                if page.url.rstrip("/") != DEMO_URL:
                    parser.exit(1, "The browser left the reCAPTCHA v3 demo.\n")
                print(f"LFM identified the {label} button.", flush=True)
                page.get_by_role("button", name=label, exact=True).click(timeout=20_000)
                print(f"Pressed {label} on the reCAPTCHA v3 demo.", flush=True)
                if args.hold_seconds:
                    page.wait_for_timeout(args.hold_seconds * 1000)
            finally:
                browser.close()
    except PlaywrightError as error:
        parser.exit(1, f"Could not run the reCAPTCHA v3 demo: {error}\n")


if __name__ == "__main__":
    main()
