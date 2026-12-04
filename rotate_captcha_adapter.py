"""Browser adapter for 2Captcha's public RotateCaptcha demo.

The adapter only reads the observable widget and drives its two rotation buttons.
It never runs a model: the demo captures the challenge image, asks the rotation
expert for an angle, and hands the angle back here.

Scope: https://2captcha.com/demo/rotatecaptcha only. This is the vendor's public
test page; the adapter is not a solver for arbitrary third-party deployments and
does not bypass any access control.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from io import BytesIO
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit

from PIL import Image, ImageStat
from playwright.sync_api import Error as PlaywrightError


DEMO_URL = "https://2captcha.com/demo/rotatecaptcha"
ALLOWED_HOST = "2captcha.com"
ALLOWED_PATH = "/demo/rotatecaptcha"
STEP_DEGREES = 15.0

WIDGET = "div[class*='_captchaWidget_']"
IMAGE = "div[class*='_captchaImage_'] img"
RIGHT = "button[class*='_rotateRightBtn_']"
LEFT = "button[class*='_rotateLeftBtn_']"
CHECK = "form button[type='submit']"
RESET = "form button:has-text('Reset')"
SUCCESS = "p[class*='_successMessage_']"
ERROR = "div[class*='_errorMessage_']"

SUCCESS_TEXT = "Captcha is passed successfully!"
ERROR_TEXT = "Incorrect captcha angle"
INSTRUCTION = "Rotate the image so the object is in its natural upright pose."


class RotateCaptchaError(RuntimeError):
    """The page does not look like the supported demo widget."""


def is_demo_url(url: str) -> bool:
    """True only for the exact vendor demo page this adapter supports."""
    parts = urlsplit(url)
    return (
        parts.scheme == "https"
        and parts.hostname == ALLOWED_HOST
        and parts.path.rstrip("/") == ALLOWED_PATH
    )


def normalize_angle(angle: float) -> float:
    """Normalise to [0, 360); 360 maps to 0."""
    return float(angle) % 360.0


def snap_angle(angle: float, step: float = STEP_DEGREES) -> float:
    """Snap an arbitrary prediction to the demo's 15-degree detents."""
    if step <= 0:
        raise ValueError("step must be positive")
    return normalize_angle(round(float(angle) / step) * step)


def rotation_plan(current: float, target: float,
                  step: float = STEP_DEGREES) -> tuple[str, int, float]:
    """Return (direction, click_count, snapped_target) using the short way round.

    The demo has separate 15-degree left and right buttons, so a target of 330
    from 15 is two right clicks, not 22 left clicks.
    """
    snapped = snap_angle(target, step)
    delta = (snapped - normalize_angle(current) + 180.0) % 360.0 - 180.0
    clicks = int(round(abs(delta) / step))
    direction = "right" if delta >= 0 else "left"
    return direction, clicks, snapped


def parse_css_angle(style: str | None) -> float:
    """Read the angle out of an inline CSS transform; missing means 0 degrees."""
    if not style:
        return 0.0
    marker = "rotate("
    start = style.lower().find(marker)
    if start < 0:
        return 0.0
    end = style.find("deg", start)
    if end < 0:
        return 0.0
    try:
        return normalize_angle(float(style[start + len(marker):end].strip()))
    except ValueError:
        return 0.0


def is_blank_png(png: bytes) -> bool:
    """True when the screenshot has no visible content (a white/transparent frame)."""
    try:
        with Image.open(BytesIO(png)) as image:
            gray = image.convert("L")
            deviations = ImageStat.Stat(gray).stddev
            return max(deviations) < 1.0
    except (OSError, ValueError):
        return True


def classify(snapshot: dict[str, Any]) -> str:
    """Map observable state to challenge/passed/error/absent (pure, testable)."""
    if not snapshot.get("widget"):
        return "absent"
    text = (snapshot.get("feedback") or "").lower()
    if SUCCESS_TEXT.lower() in text:
        return "passed"
    if ERROR_TEXT.lower() in text:
        return "error"
    if snapshot.get("check_visible") and snapshot.get("image_ready"):
        return "challenge"
    return "unknown"


@dataclass(frozen=True)
class RotateWidget:
    """Normalised challenge state for the demo/orchestrator."""

    state: str
    image_png: bytes | None = None
    image_id: str | None = None
    angle: float = 0.0
    instruction: str = INSTRUCTION
    feedback: str | None = None
    snapshot: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "image_id": self.image_id,
            "angle": self.angle,
            "instruction": self.instruction,
            "feedback": self.feedback,
        }


class RotateCaptchaAdapter:
    """Playwright adapter for the two-button rotate widget."""

    def __init__(self, page) -> None:
        self.page = page

    def open(self) -> None:
        response = self.page.goto(DEMO_URL, wait_until="domcontentloaded")
        if response is None or not response.ok:
            raise RotateCaptchaError("Chromium could not load the rotate demo page.")
        self._assert_on_demo()

    def _assert_on_demo(self) -> None:
        if not is_demo_url(self.page.url):
            raise RotateCaptchaError(f"The demo navigated away to {self.page.url!r}.")

    def _one(self, selector: str):
        locator = self.page.locator(selector)
        if locator.count() != 1:
            raise RotateCaptchaError(
                f"Expected exactly one {selector!r}; found {locator.count()}."
            )
        return locator

    def snapshot(self) -> dict[str, Any]:
        widget = self.page.locator(WIDGET)
        image = self.page.locator(IMAGE)
        check = self.page.locator(CHECK)
        feedback = " ".join(self.page.locator(f"{SUCCESS}, {ERROR}").all_inner_texts()).strip()
        image_ready = False
        if image.count():
            try:
                image_ready = bool(image.first.is_visible()) and bool(
                    image.first.evaluate("img => img.complete && img.naturalWidth > 0")
                )
            except PlaywrightError:
                image_ready = False
        return {
            "widget": bool(widget.count()),
            "image_ready": image_ready,
            "check_visible": bool(check.count() and check.first.is_visible()),
            "angle": parse_css_angle(image.first.get_attribute("style")) if image.count() else 0.0,
            "feedback": feedback or None,
        }

    def detect(self, timeout_s: float = 15.0) -> RotateWidget:
        deadline = perf_counter() + timeout_s
        while perf_counter() < deadline:
            snapshot = self.snapshot()
            state = classify(snapshot)
            if state == "challenge":
                image_png = self._safe_image()
                if image_png is not None:
                    return self._widget(state, snapshot, image_png)
            elif state in ("passed", "error"):
                return self._widget(state, snapshot)
            self.page.wait_for_timeout(150)
        snapshot = self.snapshot()
        return self._widget("timeout", snapshot)

    def _safe_image(self) -> bytes | None:
        try:
            return self.image_bytes()
        except (RotateCaptchaError, PlaywrightError):
            return None

    def _widget(self, state: str, snapshot: dict[str, Any],
                image_png: bytes | None = None) -> RotateWidget:
        return RotateWidget(
            state=state,
            image_png=image_png,
            image_id=hashlib.sha256(image_png).hexdigest()[:16] if image_png else None,
            angle=float(snapshot.get("angle") or 0.0),
            feedback=snapshot.get("feedback"),
            snapshot=snapshot,
        )

    def challenge(self) -> RotateWidget:
        widget = self.detect()
        if widget.state != "challenge" or widget.image_png is None:
            raise RotateCaptchaError(
                f"Expected a challenge, got {widget.state!r} ({widget.feedback!r})."
            )
        return widget

    def image_bytes(self) -> bytes:
        """Screenshot the circular challenge image, not the surrounding page."""
        image = self._one(IMAGE)
        if not image.first.is_visible():
            raise RotateCaptchaError("The challenge image is not visible.")
        ready = image.first.evaluate(
            "img => img.decode ? img.decode().then(() => true).catch(() => false) : true"
        )
        if not ready:
            raise RotateCaptchaError("The challenge image did not decode.")
        png = image.first.screenshot(animations="disabled", type="png")
        if is_blank_png(png):
            raise RotateCaptchaError("The challenge image screenshot is blank.")
        return png

    def current_angle(self) -> float:
        image = self.page.locator(IMAGE)
        if image.count() != 1:
            raise RotateCaptchaError("The challenge image is missing.")
        return parse_css_angle(image.get_attribute("style"))

    def set_angle(self, target: float) -> float:
        """Click the appropriate arrow until the CSS angle equals the target."""
        self._assert_on_demo()
        direction, clicks, snapped = rotation_plan(self.current_angle(), target)
        button = self.page.locator(RIGHT if direction == "right" else LEFT)
        if button.count() != 1:
            raise RotateCaptchaError(f"The {direction} rotation button is missing.")
        for _ in range(clicks):
            button.click()
        self.page.wait_for_timeout(120)
        actual = self.current_angle()
        if abs(((actual - snapped + 180.0) % 360.0) - 180.0) > 0.5:
            raise RotateCaptchaError(
                f"Angle did not settle: wanted {snapped}, observed {actual}."
            )
        return snapped

    def submit(self, timeout_s: float = 6.0) -> tuple[str, str | None]:
        """Press Check and return (passed|incorrect|unknown, feedback)."""
        self._assert_on_demo()
        check = self.page.locator(CHECK)
        if check.count() != 1:
            state = classify(self.snapshot())
            if state == "passed":
                return "passed", SUCCESS_TEXT
            raise RotateCaptchaError("The Check button is missing.")
        check.click()
        deadline = perf_counter() + timeout_s
        while perf_counter() < deadline:
            snapshot = self.snapshot()
            text = snapshot.get("feedback") or ""
            if SUCCESS_TEXT.lower() in text.lower():
                return "passed", text
            if ERROR_TEXT.lower() in text.lower():
                return "incorrect", text
            self.page.wait_for_timeout(150)
        return "unknown", self.snapshot().get("feedback")

    def reset(self) -> None:
        button = self.page.locator(RESET)
        if button.count() == 1 and button.first.is_visible():
            button.click()
            self.page.wait_for_timeout(100)
        else:
            self.page.reload(wait_until="domcontentloaded")
            self._assert_on_demo()
        if abs(self.current_angle()) > 0.5:
            raise RotateCaptchaError("Reset did not return the image to 0 degrees.")

    def next_challenge(self) -> RotateWidget:
        self.reset()
        return self.challenge()
