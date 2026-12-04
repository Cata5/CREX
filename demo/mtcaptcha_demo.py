r"""Solve the MTCaptcha demo end to end through the shared components.

Run it with no arguments to watch Chromium open the page, read the MTCaptcha image
with the pretrained OCR expert, type the text into the widget and submit the form:

    .venv\Scripts\python.exe demo\mtcaptcha_demo.py

The adapter captures the widget. LFM classifies the raw challenge image before
OCR preprocessing, and the demo proceeds only if LFM selects OCR. Scope is limited to
https://2captcha.com/demo/mtcaptcha, the vendor public test page: the adapter never
touches a live MTCaptcha challenge on any other site.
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

from captcha_orchestrator import Decision, route, solve
from demo.summary import summarize
from image_preprocessing import ocr_variants
from mtcaptcha_adapter import MtcaptchaAdapter, MtcaptchaError


ARTIFACT_ROOT = ROOT / "runs" / "mtcaptcha"
VIEWPORT = {"width": 1280, "height": 1000}
TIMEOUT_MS = 20000

def run(rounds: int = 1, headed: bool = True, hold_seconds: float = 4.0) -> dict:
    if rounds < 1:
        raise ValueError("rounds must be at least 1.")

    browsers = ROOT / ".venv" / "ms-playwright"
    if browsers.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(browsers))

    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="run-", dir=ARTIFACT_ROOT))
    log_path = directory / "attempts.jsonl"
    attempts: list[dict] = []
    started = perf_counter()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=not headed, slow_mo=80 if headed else 0)
        try:
            context = browser.new_context(viewport=VIEWPORT, accept_downloads=False)
            page = context.new_page()
            page.set_default_timeout(TIMEOUT_MS)
            adapter = MtcaptchaAdapter(page)
            adapter.open()

            for index in range(rounds):
                round_started = perf_counter()
                outcome, decision, widget = "error", None, None
                error: str | None = None
                validation: str | None = None
                try:
                    widget = adapter.detect()
                    if widget.state != "challenge" or widget.image_png is None:
                        raise MtcaptchaError(
                            f"Expected a challenge widget, got {widget.state!r} "
                            f"(feedback: {widget.feedback!r})."
                        )
                    (directory / f"{index:02d}_challenge.png").write_bytes(widget.image_png)

                    routed = route(image_png=widget.image_png, thinking=True)
                    if routed.expert != "ocr":
                        decision = Decision(
                            routed, None,
                            f"LFM selected {routed.expert!r}; this demo accepts OCR only. "
                            f"{routed.reason}",
                        )
                    else:
                        variants = ocr_variants(widget.image_png)
                        primary = variants[0][1]
                        extras = [payload for _, payload in variants[1:]]
                        decision = solve("", primary, extras, routed=routed)
                    if decision.prediction is None:
                        error = decision.error
                    else:
                        validation = adapter.answer(decision.prediction.answer)
                        if validation == "verified":
                            outcome = adapter.submit()
                            page.screenshot(path=directory / f"{index:02d}_outcome.png")
                        else:
                            outcome = validation
                            error = f"MTCaptcha {validation}: {widget.feedback!r}"
                except (MtcaptchaError, PlaywrightError) as failure:
                    error = f"{type(failure).__name__}: {failure}"
                    try:
                        adapter.open()
                    except (MtcaptchaError, PlaywrightError):
                        pass

                record = {
                    "round": index + 1,
                    "state": widget.state if widget else None,
                    "sitekey": widget.metadata.get("sitekey") if widget else None,
                    "widget_id": widget.metadata.get("widget_id") if widget else None,
                    "challenge_type": widget.metadata.get("challenge_type") if widget else None,
                    "widget_size": widget.metadata.get("widget_size") if widget else None,
                    "image_id": widget.image_id if widget else None,
                    "instruction": None,
                    "router_input": "image_only" if decision else None,
                    "category": decision.route.category if decision else None,
                    "expert": decision.route.expert if decision else None,
                    "route_confidence": decision.route.confidence if decision else None,
                    "route_reason": decision.route.reason if decision else None,
                    "prediction": decision.prediction.answer if decision and decision.prediction else None,
                    "prediction_confidence": decision.prediction.confidence if decision and decision.prediction else None,
                    "route_ms": decision.route.latency_ms if decision else None,
                    "predict_ms": decision.prediction.latency_ms if decision and decision.prediction else None,
                    "validation": validation,
                    "outcome": outcome,
                    "error": error,
                    "duration_ms": round((perf_counter() - round_started) * 1000, 2),
                }
                attempts.append(record)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                detail = record["prediction"] if record["prediction"] is not None else record["error"]
                print(f"[{index + 1}/{rounds}] LFM: {record['category']} -> {record['expert']} "
                      f"| state={record['state']} sitekey={record['sitekey']} "
                      f"=> {detail!r} | {outcome}")

                if index + 1 < rounds:
                    try:
                        adapter.next_challenge(widget.image_id if widget else None)
                    except (MtcaptchaError, PlaywrightError):
                        adapter.open()
            if headed and hold_seconds:
                
                page.wait_for_timeout(hold_seconds * 1000)
        finally:
            browser.close()

    summary = summarize(attempts)
    summary["duration_ms"] = round((perf_counter() - started) * 1000, 2)
    summary["directory"] = str(directory)
    summary["log"] = str(log_path)
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1, help="Number of challenges to attempt.")
    parser.add_argument("--headless", action="store_true", help="Hide the Chromium window.")
    parser.add_argument("--hold-seconds", type=float, default=4.0,
                        help="Keep a headed window open after the last answer.")
    args = parser.parse_args()
    try:
        summary = run(rounds=args.rounds, headed=not args.headless,
                      hold_seconds=args.hold_seconds)
    except (MtcaptchaError, ValueError, PlaywrightError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
