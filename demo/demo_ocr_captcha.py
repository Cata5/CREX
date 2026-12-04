r"""Solve the 2Captcha Normal Captcha demo page end to end.

Run it with no arguments to watch Chromium open the page, read the characters in the
captcha image and type them into the form:

    .venv\Scripts\python.exe demo\demo_ocr_captcha.py

Scope: this adapter is pinned to https://2captcha.com/demo/normal, the vendor's own
public test page, and refuses any other origin. It never ships answers to the paid
2Captcha API; the text is read locally by the routed OCR expert.

The browser side only reads the challenge (instruction + captcha image) and submits an
answer. All model and OCR calls live in `captcha_orchestrator`.
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter
from urllib.parse import urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playwright.sync_api import Error as PlaywrightError, sync_playwright

from captcha_orchestrator import Decision, solve
from demo.summary import summarize
DEMO_URL = "https://2captcha.com/demo/normal"
ALLOWED_HOST = "2captcha.com"
ARTIFACT_ROOT = ROOT / "runs" / "ocr_captcha"
VIEWPORT = {"width": 1280, "height": 900}
TIMEOUT_MS = 15000
OUTCOME_TIMEOUT_S = 10.0

FIELD = "#simple-captcha-field"
QUESTION = "label[for=simple-captcha-field]"
SUBMIT = "button[data-action=demo_action]"
SUCCESS_TEXT = "Captcha is passed successfully!"
FAILURE_TEXT = "Incorrect captcha answer"


class DemoError(RuntimeError):
    pass


@dataclass(frozen=True)
class Challenge:
    instruction: str
    image_png: bytes
    screenshot: str


class OcrCaptchaDemo:
    """Playwright adapter for the vendor's normal (image text) captcha demo page."""

    def __init__(self, page, directory: Path) -> None:
        self.page = page
        self.directory = directory

    def open(self) -> None:
        response = self.page.goto(DEMO_URL, wait_until="domcontentloaded")
        if response is None or not response.ok:
            raise DemoError("Chromium could not load the demo page.")
        self._wait_ready()

    def _assert_on_demo(self) -> None:
        url = urlsplit(self.page.url)
        if url.scheme != "https" or url.hostname != ALLOWED_HOST:
            raise DemoError(f"The demo navigated away to {self.page.url!r}.")

    def _wait_ready(self) -> None:
        self.page.wait_for_selector(FIELD, state="visible", timeout=TIMEOUT_MS)
        if self.page.locator(FIELD).count() != 1:
            raise DemoError("Expected exactly one captcha answer field.")
        self.page.wait_for_selector(f"{FIELD} >> xpath=ancestor::form//img", timeout=TIMEOUT_MS)

    def _body_text(self) -> str:
        return self.page.locator("body").inner_text()

    def _captcha_image(self) -> bytes:
        form = self.page.locator("form").filter(has=self.page.locator(FIELD)).first
        image = form.locator("img").first
        source = image.get_attribute("src")
        if source:
            try:
                response = self.page.request.get(urljoin(self.page.url, source))
                if response.ok and (response.headers.get("content-type") or "").startswith("image/"):
                    return response.body()
            except PlaywrightError:
                pass
        # Fallback: rasterize exactly what the browser shows.
        return image.screenshot(animations="disabled")

    def challenge(self, filename: str) -> Challenge:
        self._assert_on_demo()
        self._wait_ready()
        question = self.page.locator(QUESTION)
        if question.count() != 1:
            raise DemoError("Could not find the captcha question.")
        instruction = question.inner_text().strip()
        if not instruction:
            raise DemoError("The captcha question was empty.")

        image_png = self._captcha_image()
        (self.directory / filename).write_bytes(image_png)
        return Challenge(instruction, image_png, filename)

    def submit(self, answer: str) -> str:
        self._assert_on_demo()
        body = self._body_text()
        if SUCCESS_TEXT in body or FAILURE_TEXT in body:
            raise DemoError("A previous outcome was still on screen before submitting.")

        field = self.page.locator(FIELD)
        field.fill("")
        field.type(answer, delay=40)
        if field.input_value() != answer:
            raise DemoError("The answer did not land in the field.")

        self.page.locator(SUBMIT).click()
        return self._outcome()

    def _outcome(self) -> str:
        deadline = perf_counter() + OUTCOME_TIMEOUT_S
        while perf_counter() < deadline:
            body = self._body_text()
            if SUCCESS_TEXT in body:
                return "passed"
            if FAILURE_TEXT in body:
                return "failed"
            self.page.wait_for_timeout(200)
        return "unknown"

    def next_challenge(self) -> None:
        self._assert_on_demo()
        reset = self.page.get_by_role("button", name="Reset", exact=True)
        if reset.count() == 1 and reset.is_visible():
            reset.click()
            if SUCCESS_TEXT in self._body_text() or FAILURE_TEXT in self._body_text():
                self.page.reload(wait_until="domcontentloaded")
        else:
            self.page.reload(wait_until="domcontentloaded")
        self._wait_ready()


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
            demo = OcrCaptchaDemo(page, directory)
            demo.open()

            for index in range(rounds):
                round_started = perf_counter()
                outcome, decision, challenge = "error", None, None
                error: str | None = None
                try:
                    challenge = demo.challenge(f"{index:02d}_challenge.png")
                    decision: Decision = solve(challenge.instruction, challenge.image_png)
                    if decision.prediction is None:
                        error = decision.error
                    else:
                        outcome = demo.submit(decision.prediction.answer)
                        page.screenshot(path=directory / f"{index:02d}_outcome.png")
                except (DemoError, PlaywrightError) as failure:
                    error = f"{type(failure).__name__}: {failure}"
                    try:
                        demo.open()
                    except (DemoError, PlaywrightError):
                        pass

                record = {
                    "round": index + 1,
                    "instruction": challenge.instruction if challenge else None,
                    "category": decision.route.category if decision else None,
                    "expert": decision.route.expert if decision else None,
                    "route_confidence": decision.route.confidence if decision else None,
                    "route_reason": decision.route.reason if decision else None,
                    "prediction": decision.prediction.answer if decision and decision.prediction else None,
                    "prediction_confidence": decision.prediction.confidence if decision and decision.prediction else None,
                    "route_ms": decision.route.latency_ms if decision else None,
                    "predict_ms": decision.prediction.latency_ms if decision and decision.prediction else None,
                    "outcome": outcome,
                    "error": error,
                    "duration_ms": round((perf_counter() - round_started) * 1000, 2),
                    "screenshot": challenge.screenshot if challenge else None,
                }
                attempts.append(record)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                detail = record["prediction"] if record["prediction"] is not None else record["error"]
                print(f"[{index + 1}/{rounds}] {record['category']} -> {record['expert']} "
                      f"| {record['instruction']!r} => {detail!r} | {outcome}")

                if index + 1 < rounds:
                    try:
                        demo.next_challenge()
                    except (DemoError, PlaywrightError) as failure:
                        error = f"{type(failure).__name__}: {failure}"
                        demo.open()
            if headed and hold_seconds:
                # Leave the green success message on screen long enough to watch it.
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
    parser.add_argument("--rounds", type=int, default=1, help="Number of challenges to solve.")
    parser.add_argument("--headless", action="store_true", help="Hide the Chromium window.")
    parser.add_argument("--hold-seconds", type=float, default=4.0,
                        help="Keep a headed window open after the last answer.")
    args = parser.parse_args()
    try:
        summary = run(rounds=args.rounds, headed=not args.headless,
                      hold_seconds=args.hold_seconds)
    except (DemoError, ValueError, PlaywrightError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
