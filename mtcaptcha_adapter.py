"""Thin MTCaptcha adapter: detect the widget, read its state, hand the image over.

Browser automation only. This module never runs a model: it extracts the observable
widget state and the challenge image, and the demo turns that into an orchestrator
call. Detection is split into a pure `classify()` over a snapshot dict, so the states
can be unit-tested against fixtures without a browser or the network.

Scope: only 2Captcha's public MTCaptcha demo page (https://2captcha.com/demo/mtcaptcha)
is accepted. The adapter never automates a live third-party challenge on another site.
"""

import base64
from dataclasses import dataclass, field
import hashlib
from time import perf_counter
from typing import Any
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import Error as PlaywrightError

from image_preprocessing import to_png


DEMO_URL = "https://2captcha.com/demo/mtcaptcha"
ALLOWED_HOST = "2captcha.com"
ALLOWED_PATH = "/demo/mtcaptcha"

IFRAME = "#mtcaptcha-iframe-1"
TOKEN = "#mtcaptcha-verifiedtoken-1"
SUBMIT = "button[data-action=demo_action]"
RESET_NAME = "Reset"
SUCCESS_TEXT = "Captcha is passed successfully!"
FAILURE_TEXT = "Incorrect captcha answer"

IMAGE_DIV = "#mtcap-image-1"
IMAGE_FALLBACK = "#mtcap-image-nocss-1"
INPUT = "#mtcap-inputtext-1"
REFRESH = "#mtcap-statusbutton-1"
ERROR_MSG = "#mtcap-alert-msg-1"
HINT = "#desc4InputText-1"

DETECT_TIMEOUT_S = 20.0
VALIDATION_TIMEOUT_S = 12.0
OUTCOME_TIMEOUT_S = 10.0

STATES = ("absent", "loading", "challenge", "verified", "error", "timeout")
REJECTED_MARKERS = (
    "verification failed",
    "characters missing",
    "incorrect captcha",
    "captcha expired",
    "please try again",
)


class MtcaptchaError(RuntimeError):
    """The widget or the demo page was not in the shape this adapter expects."""


@dataclass(frozen=True)
class Widget:
    """Normalised view of the widget that the demo/orchestrator can consume."""

    state: str
    metadata: dict[str, Any] = field(default_factory=dict)
    snapshot: dict[str, Any] = field(default_factory=dict)
    image_png: bytes | None = None
    image_id: str | None = None
    instruction: str | None = None
    token: str | None = None
    feedback: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "metadata": dict(self.metadata),
            "image_id": self.image_id,
            "instruction": self.instruction,
            "token_present": bool(self.token),
            "feedback": self.feedback,
        }


def parse_widget_src(src: str | None) -> dict[str, Any]:
    """Pull the supported metadata out of the widget iframe URL."""
    if not src:
        return {}
    query = parse_qs(urlsplit(src).query)
    keys = {
        "sitekey": "sitekey",
        "widget_id": "iframeId",
        "widget_size": "widgetSize",
        "challenge_type": "challengeType",
        "host": "host",
        "service_domain": "serviceDomain",
    }
    return {name: query[key][0] for name, key in keys.items() if key in query}


def classify(snapshot: dict[str, Any]) -> str:
    """Map an observable snapshot to one of `STATES` (pure, fixture-testable)."""
    if not snapshot.get("iframe"):
        return "absent"
    if (snapshot.get("token") or "").strip():
        return "verified"
    if snapshot.get("error_visible") and (snapshot.get("error_text") or "").strip():
        return "error"
    if (
        (snapshot.get("image_src") or "").strip()
        and snapshot.get("input_visible")
        and snapshot.get("image_ready", True)
    ):
        return "challenge"
    if snapshot.get("has_main"):
        return "loading"
    return "loading"


class MtcaptchaAdapter:
    """Playwright adapter for 2Captcha's MTCaptcha demo page."""

    def __init__(self, page) -> None:
        self.page = page

    # -- page ---------------------------------------------------------------
    def open(self) -> None:
        response = self.page.goto(DEMO_URL, wait_until="domcontentloaded")
        if response is None or not response.ok:
            raise MtcaptchaError("Chromium could not load the MTCaptcha demo page.")
        self._assert_on_demo()

    def _assert_on_demo(self) -> None:
        url = urlsplit(self.page.url)
        if url.scheme != "https" or url.hostname != ALLOWED_HOST or not url.path.startswith(ALLOWED_PATH):
            raise MtcaptchaError(f"The demo navigated away to {self.page.url!r}.")

    def _frame(self):
        return self.page.frame_locator(IFRAME)

    def _iframe_src(self) -> str | None:
        iframe = self.page.locator(IFRAME)
        if iframe.count() != 1:
            return None
        return iframe.get_attribute("src")

    def _text(self, frame, selector: str) -> str | None:
        locator = frame.locator(selector)
        if locator.count() == 0:
            return None
        try:
            value = locator.inner_text(timeout=1000).strip()
        except PlaywrightError:
            return None
        return value or None

    def _message(self, frame) -> str | None:
        """Frame body text without the legal footer lines."""
        body = frame.locator("body")
        if body.count() == 0:
            return None
        try:
            lines = [
                line.strip()
                for line in body.inner_text(timeout=1000).splitlines()
                if line.strip()
                and line.strip() not in {"Privacy & Terms", "Powered by MTCaptcha™", "&"}
            ]
        except PlaywrightError:
            return None
        return " | ".join(lines) or None

    def snapshot(self) -> dict[str, Any]:
        iframe = self.page.locator(IFRAME)
        if iframe.count() == 0:
            return {
                "iframe": False,
                "has_main": False,
                "image_src": None,
                "input_visible": False,
                "token": None,
                "error_visible": False,
                "error_text": None,
                "feedback": None,
                "src": None,
                "image_ready": False,
            }
        frame = self._frame()
        main = frame.locator("#mtcap-main-1")
        image = frame.locator(IMAGE_FALLBACK)
        image_src = image.get_attribute("src") if image.count() else None
        input_box = frame.locator(INPUT)
        input_visible = bool(input_box.count() and input_box.first.is_visible())
        visible = frame.locator(IMAGE_DIV)
        visible_style = (visible.get_attribute("style") or "") if visible.count() else ""
        # While the widget is still loading it paints a placeholder with no
        # background-image; the real challenge always sets one on the same div.
        image_ready = "background-image" in visible_style
        token = self.page.locator(TOKEN)
        token_value = token.input_value() if token.count() == 1 else ""
        error = frame.locator(ERROR_MSG)
        error_text = None
        error_visible = False
        if error.count():
            error_text = (error.inner_text(timeout=1000) or "").strip() or None
            error_visible = error.first.is_visible() and bool(error_text)
        return {
            "iframe": True,
            "has_main": bool(main.count()),
            "image_src": image_src,
            "input_visible": input_visible,
            "token": token_value,
            "error_visible": error_visible,
            "error_text": error_text,
            "feedback": self._message(frame),
            "src": self._iframe_src(),
            "image_ready": image_ready,
        }

    # -- states -------------------------------------------------------------
    def detect(self, timeout_s: float = DETECT_TIMEOUT_S) -> Widget:
        deadline = perf_counter() + timeout_s
        last: dict[str, Any] | None = None
        seen_iframe = False
        state = "absent"
        stable_src: str | None = None
        stable_since = 0.0
        while perf_counter() < deadline:
            snapshot = self.snapshot()
            seen_iframe = seen_iframe or snapshot["iframe"]
            state = classify(snapshot)
            if state == "loading" and snapshot.get("image_src"):
                # Fallback for markup changes: once the same image has been on
                # screen for two seconds, treat it as the loaded challenge.
                if snapshot["image_src"] != stable_src:
                    stable_src, stable_since = snapshot["image_src"], perf_counter()
                elif perf_counter() - stable_since >= 2.0:
                    state = "challenge"
            if state in ("challenge", "verified", "error"):
                return self._widget(state, snapshot)
            last = snapshot
            self.page.wait_for_timeout(200)
        state = "timeout" if seen_iframe else "absent"
        return self._widget(state, last or self.snapshot())

    def _widget(self, state: str, snapshot: dict[str, Any]) -> Widget:
        metadata = parse_widget_src(snapshot.get("src"))
        image_png = None
        image_id = None
        instruction = None
        if state == "challenge":
            image_png = self._image_bytes()
            image_id = hashlib.sha256(image_png).hexdigest()[:16]
            hint = self._text(self._frame(), HINT) or "enter text from the captcha image"
            instruction = (
                "Read the text shown in the captcha image. "
                f"Widget hint: {hint[:180]}"
            )
        return Widget(
            state=state,
            metadata=metadata,
            snapshot={key: value for key, value in snapshot.items() if key != "image_src"},
            image_png=image_png,
            image_id=image_id,
            instruction=instruction,
            token=snapshot.get("token") or None,
            feedback=snapshot.get("feedback"),
        )

    def _image_bytes(self) -> bytes:
        frame = self._frame()
        image = frame.locator(IMAGE_FALLBACK)
        src = image.get_attribute("src") if image.count() else None
        if src and src.startswith("data:") and "," in src:
            try:
                return to_png(base64.b64decode(src.split(",", 1)[1]))
            except (ValueError, OSError):
                pass
        # Fallback: rasterise exactly what the browser paints.
        visible = frame.locator(IMAGE_DIV)
        if not visible.count():
            raise MtcaptchaError("The challenge image is not present.")
        return to_png(visible.screenshot(animations="disabled"))

    # -- actions ------------------------------------------------------------
    def challenge(self) -> Widget:
        widget = self.detect()
        if widget.state != "challenge":
            raise MtcaptchaError(f"Expected a challenge, got {widget.state!r}.")
        return widget

    def answer(self, text: str, timeout_s: float = VALIDATION_TIMEOUT_S) -> str:
        """Type the answer; MTCaptcha validates on input, so wait for the token."""
        self._assert_on_demo()
        frame = self._frame()
        field = frame.locator(INPUT)
        if not field.count():
            raise MtcaptchaError("The widget input disappeared before answering.")
        field.click()
        field.fill("")
        field.press_sequentially(text, delay=60)
        deadline = perf_counter() + timeout_s
        while perf_counter() < deadline:
            token = self.page.locator(TOKEN)
            if token.count() == 1 and token.input_value().strip():
                return "verified"
            feedback = self._message(frame) or ""
            if any(marker in feedback.lower() for marker in REJECTED_MARKERS):
                return "rejected"
            self.page.wait_for_timeout(250)
        return "timeout"

    def submit(self) -> str:
        """Submit the verified form and return passed/failed/unknown."""
        self._assert_on_demo()
        token = self.page.locator(TOKEN)
        if token.count() != 1 or not token.input_value().strip():
            raise MtcaptchaError("Refusing to submit without a verified token.")
        self.page.locator(SUBMIT).click()
        deadline = perf_counter() + OUTCOME_TIMEOUT_S
        while perf_counter() < deadline:
            body = self.page.locator("body").inner_text()
            if SUCCESS_TEXT in body:
                return "passed"
            if FAILURE_TEXT in body:
                return "failed"
            self.page.wait_for_timeout(200)
        return "unknown"

    def next_challenge(self, previous_image_id: str | None = None) -> Widget:
        """Reset the demo widget and wait for a fresh challenge image."""
        self._assert_on_demo()
        reset = self.page.get_by_role("button", name=RESET_NAME, exact=True)
        if reset.count() == 1 and reset.is_visible():
            reset.click()
        else:
            self.page.reload(wait_until="domcontentloaded")
        widget = self.detect()
        if widget.state == "challenge" and widget.image_id != previous_image_id:
            return widget
        if widget.state == "challenge":
            # The demo kept the same image: a reload always mints a new challenge.
            self.page.reload(wait_until="domcontentloaded")
            widget = self.detect()
        if widget.state != "challenge":
            raise MtcaptchaError(f"Could not load a new challenge ({widget.state!r}).")
        return widget

