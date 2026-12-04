r"""Inspect the reCAPTCHA v2 demo through the shared components.

Run it with no arguments to watch Chromium open the page, find the reCAPTCHA v2 widget,
read its DOM and iframe metadata, ask LFM3-VL to inspect the captured widget,
and print the orchestrator's inspection result:

    .venv\Scripts\python.exe demo\recaptcha_v2_demo.py

The demo is read-only: it never clicks the widget, solves an image challenge, submits the
form, requests or injects a token, invokes a callback or calls any solving service. Scope
is limited to https://2captcha.com/demo/recaptcha-v2, the vendor public test page.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playwright.sync_api import Error as PlaywrightError, sync_playwright

from captcha_orchestrator import inspect_widget
from demo.summary import summarize
from recaptcha_v2_detector import (DEMO_URL, RecaptchaError, RecaptchaV2Expert,
                                   VisionRouter as RecaptchaVisionRouter, Widget)


ARTIFACT_ROOT = ROOT / "runs" / "recaptcha_v2"
VIEWPORT = {"width": 1280, "height": 1000}
TIMEOUT_MS = 20000
PAGE_LOAD_TIMEOUT_S = 30.0
INSPECTION_INSTRUCTION = (
    "Inspect the reCAPTCHA v2 widget on the authorized public demo page and describe its "
    "visible state (loading, ready or error)."
)
CATEGORY = "recaptcha_v2"
RECORDED_KEYS = (
    "expert", "status", "widget_detected", "widget_type", "widget_visible",
    "iframe_detected", "visible_state", "screenshot_requested", "model_used",
    "execution_time_ms", "sitekey", "widget_size", "region", "feedback", "notice",
    "challenge_visible", "pivot", "vision_reason", "vision_latency_ms",
)


class VisionRouter(RecaptchaVisionRouter):
    """Request a visual inspection for every measurable widget in this demo."""

    @staticmethod
    def needs_screenshot(widget: Widget) -> bool:
        return bool(widget.region)

    @staticmethod
    def _instruction(widget: Widget) -> str:
        return ("Inspect the attached screenshot of the Google reCAPTCHA v2 widget. "
                "Report its visible state in the caption field of the router response.")


def inspect_once(detector: RecaptchaV2Expert, vision: VisionRouter,
                 timeout_s: float) -> dict:
    """Detect the widget, request an LFM3-VL inspection, and return the schema."""
    started = perf_counter()
    widget = detector.investigate(timeout_s=timeout_s)
    result = inspect_widget(widget, vision=vision, expert=CATEGORY)
    result["execution_time_ms"] = round((perf_counter() - started) * 1000, 2)
    result["vision_latency_ms"] = getattr(vision, "latency_ms", None)
    return result


def run(rounds: int = 1, headed: bool = True, hold_seconds: float = 4.0,
        timeout_s: float = 20.0, url: str = DEMO_URL,
        artifact_root: Path | None = None) -> dict:
    if rounds < 1:
        raise ValueError("rounds must be at least 1.")

    browsers = ROOT / ".venv" / "ms-playwright"
    if browsers.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(browsers))

    artifact_root = Path(artifact_root or ARTIFACT_ROOT)
    artifact_root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="run-", dir=artifact_root))
    log_path = directory / "attempts.jsonl"
    attempts: list[dict] = []
    started = perf_counter()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=not headed, slow_mo=80 if headed else 0)
        try:
            context = browser.new_context(viewport=VIEWPORT, accept_downloads=False)
            page = context.new_page()
            page.set_default_timeout(TIMEOUT_MS)
            vision = VisionRouter()
            detector = RecaptchaV2Expert(page, vision=vision)
            page.goto(url, wait_until="domcontentloaded", timeout=PAGE_LOAD_TIMEOUT_S * 1000)
            detector._assert_on_demo()

            for index in range(rounds):
                round_started = perf_counter()
                result: dict = {}
                error: str | None = None
                try:
                    result = inspect_once(detector, vision, timeout_s)
                except (RecaptchaError, PlaywrightError) as failure:
                    error = f"{type(failure).__name__}: {failure}"
                    result = inspect_widget(_observed_nothing(), expert=CATEGORY)
                    result["execution_time_ms"] = round(
                        (perf_counter() - round_started) * 1000, 2)
                    result["status"] = "error"

                if result.get("status") == "error" and not error:
                    error = result.get("feedback") or "the widget reported an error state"
                record = {
                    **{key: result.get(key) for key in RECORDED_KEYS},
                    "round": index + 1,
                    "instruction": INSPECTION_INSTRUCTION,
                    "category": CATEGORY,
                    "outcome": "passed" if error is None else "failed",
                    # No expert prediction exists here: the result is the observation.
                    # The columns are kept so demo/summary.py applies unchanged.
                    "prediction": result.get("visible_state"),
                    "route_ms": result.get("vision_latency_ms"),
                    "predict_ms": None,
                    "error": error,
                    "duration_ms": round((perf_counter() - round_started) * 1000, 2),
                }
                attempts.append(record)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                detail = result.get("visible_state") if not error else error
                print(f"[{index + 1}/{rounds}] {result.get('expert')} "
                      f"| detected={result.get('widget_detected')} "
                      f"type={result.get('widget_type')} "
                      f"visible={result.get('widget_visible')} "
                      f"state={result.get('visible_state')} "
                      f"sitekey={result.get('sitekey')} "
                      f"model={result.get('model_used')} => {detail}", flush=True)

                if index + 1 < rounds:
                    page.reload(wait_until="domcontentloaded",
                                timeout=PAGE_LOAD_TIMEOUT_S * 1000)
            if hold_seconds and headed:
                page.wait_for_timeout(hold_seconds * 1000)
        finally:
            browser.close()

    summary = summarize(attempts)
    summary["duration_ms"] = round((perf_counter() - started) * 1000, 2)
    summary["directory"] = str(directory)
    summary["log"] = str(log_path)
    summary["result"] = {key: attempts[-1].get(key) for key in RECORDED_KEYS} if attempts else {}
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _observed_nothing():
    """A widget observation for the failure path: nothing was seen on the page."""
    return Widget(state="absent", widget_type="none")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1, help="Number of inspections to run.")
    parser.add_argument("--headless", action="store_true", help="Hide the Chromium window.")
    parser.add_argument("--hold-seconds", type=float, default=4.0,
                        help="Keep a headed window open after the last inspection.")
    parser.add_argument("--timeout-seconds", type=float, default=20.0,
                        help="How long to wait for the widget to leave its initial state.")
    parser.add_argument("--url", default=DEMO_URL,
                        help="Inspection target; must be the 2Captcha reCAPTCHA v2 demo.")
    args = parser.parse_args()
    try:
        summary = run(rounds=args.rounds, headed=not args.headless,
                      hold_seconds=args.hold_seconds, timeout_s=args.timeout_seconds,
                      url=args.url)
    except (RecaptchaError, ValueError, PlaywrightError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(summary, separators=(",", ":")), flush=True)
    result = summary.get("result") or {}
    raise SystemExit(0 if result.get("status") == "success" else 1)


if __name__ == "__main__":
    main()
