"""Browser adapter for 2Captcha's public ClickCaptcha demo.

The adapter only reads the observable widget, clicks points inside the challenge
image, presses Check/Reset, and reports the page feedback. It never runs a model:
the demo captures the image, asks the local visual expert for click points, and
hands those points back here.

Scope: https://2captcha.com/demo/clickcaptcha only. This is the vendor's public
test page; the adapter is not a solver for arbitrary third-party deployments and
does not bypass access control.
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

import click_coordinates as coords


DEMO_URL = "https://2captcha.com/demo/clickcaptcha"
ALLOWED_HOST = "2captcha.com"
ALLOWED_PATH = "/demo/clickcaptcha"

WIDGET = "form:has(img[alt='clickcaptcha example'])"
IMAGE = "img[alt='clickcaptcha example']"
CHECK = "form button[type='submit']"
RESET = "form button:has-text('Reset')"
SUCCESS = "p[class*='successMessage']"
ERROR = "div[class*='errorMessage']"
POINTS = "span[class*='widgetPoint']"

SUCCESS_TEXT = "Captcha is passed successfully!"
ERROR_TEXT = "ClickCaptcha solved incorrectly"
INSTRUCTION = "Click the objects in the order shown by the legend."


class ClickCaptchaError(RuntimeError):
    """The page does not look like the supported demo widget."""


def is_demo_url(url: str) -> bool:
    """True only for the exact vendor demo page this adapter supports."""
    parts = urlsplit(url)
    return (
        parts.scheme == "https"
        and parts.hostname == ALLOWED_HOST
        and parts.path.rstrip("/") == ALLOWED_PATH
    )


def is_blank_png(png: bytes) -> bool:
    """True when the screenshot has no visible content."""
    try:
        with Image.open(BytesIO(png)) as image:
            gray = image.convert("L")
            deviations = ImageStat.Stat(gray).stddev
            return max(deviations) < 1.0
    except (OSError, ValueError):
        return True


def classify(snapshot: dict[str, Any]) -> str:
    """Map observable state to challenge/passed/error/absent/unknown."""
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
class ClickChallenge:
    """Normalised challenge state for the demo."""

    state: str
    image_png: bytes | None = None
    image_id: str | None = None
    size: tuple[int, int] = (0, 0)
    element_rect: dict[str, float] = field(default_factory=dict)
    device_pixel_ratio: float = 1.0
    instruction: str = INSTRUCTION
    feedback: str | None = None
    snapshot: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "image_id": self.image_id,
            "width": self.size[0],
            "height": self.size[1],
            "element_rect": dict(self.element_rect),
            "device_pixel_ratio": self.device_pixel_ratio,
            "instruction": self.instruction,
            "feedback": self.feedback,
        }


class ClickCaptchaAdapter:
    """Playwright adapter for the public click-order widget."""

    def __init__(self, page) -> None:
        self.page = page

    def open(self) -> None:
        response = self.page.goto(DEMO_URL, wait_until="domcontentloaded")
        if response is None or not response.ok:
            raise ClickCaptchaError("Chromium could not load the click demo page.")
        self._assert_on_demo()

    def _assert_on_demo(self) -> None:
        if not is_demo_url(self.page.url):
            raise ClickCaptchaError(f"The demo navigated away to {self.page.url!r}.")

    def _one(self, selector: str):
        locator = self.page.locator(selector)
        if locator.count() != 1:
            raise ClickCaptchaError(
                f"Expected exactly one {selector!r}; found {locator.count()}."
            )
        return locator

    def snapshot(self) -> dict[str, Any]:
        widget = self.page.locator(WIDGET)
        image = self.page.locator(IMAGE)
        check = self.page.locator(CHECK)
        feedback = " ".join(
            self.page.locator(f"{SUCCESS}, {ERROR}").all_inner_texts()
        ).strip()
        image_ready = False
        if image.count():
            try:
                image_ready = bool(image.first.is_visible()) and bool(
                    image.first.evaluate(
                        "img => img.complete && img.naturalWidth > 0"
                    )
                )
            except PlaywrightError:
                image_ready = False
        return {
            "widget": bool(widget.count()),
            "image_ready": image_ready,
            "check_visible": bool(check.count() and check.first.is_visible()),
            "feedback": feedback or None,
            "markers": self.page.locator(POINTS).count(),
        }

    def detect(self, timeout_s: float = 15.0) -> ClickChallenge:
        deadline = perf_counter() + timeout_s
        while perf_counter() < deadline:
            snapshot = self.snapshot()
            state = classify(snapshot)
            if state == "challenge":
                image_png = self._safe_image()
                if image_png is not None:
                    return self._challenge(state, snapshot, image_png)
            elif state in ("passed", "error"):
                return self._challenge(state, snapshot)
            self.page.wait_for_timeout(150)
        snapshot = self.snapshot()
        return self._challenge("timeout", snapshot)

    def _safe_image(self) -> bytes | None:
        try:
            return self.image_bytes()
        except (ClickCaptchaError, PlaywrightError):
            return None

    def _challenge(self, state: str, snapshot: dict[str, Any],
                   image_png: bytes | None = None) -> ClickChallenge:
        size = (0, 0)
        if image_png:
            try:
                with Image.open(BytesIO(image_png)) as image:
                    size = image.size
            except (OSError, ValueError):
                image_png = None
        return ClickChallenge(
            state=state,
            image_png=image_png,
            image_id=hashlib.sha256(image_png).hexdigest()[:16] if image_png else None,
            size=size,
            element_rect=self.element_rect() if image_png else {},
            device_pixel_ratio=self.device_pixel_ratio(),
            feedback=snapshot.get("feedback"),
            snapshot=snapshot,
        )

    def challenge(self) -> ClickChallenge:
        challenge = self.detect()
        if challenge.state != "challenge" or challenge.image_png is None:
            raise ClickCaptchaError(
                f"Expected a challenge, got {challenge.state!r} "
                f"({challenge.feedback!r})."
            )
        return challenge

    def image_bytes(self) -> bytes:
        """Screenshot the challenge image, not the surrounding page."""
        self._assert_on_demo()
        image = self._one(IMAGE)
        if not image.first.is_visible():
            raise ClickCaptchaError("The challenge image is not visible.")
        image.first.scroll_into_view_if_needed()
        ready = image.first.evaluate(
            "img => img.decode ? img.decode().then(() => true).catch(() => false) : true"
        )
        if not ready:
            raise ClickCaptchaError("The challenge image did not decode.")
        png = image.first.screenshot(animations="disabled", type="png")
        if is_blank_png(png):
            raise ClickCaptchaError("The challenge image screenshot is blank.")
        return png

    def element_rect(self) -> dict[str, float]:
        self._assert_on_demo()
        image = self._one(IMAGE)
        box = image.first.bounding_box()
        if box is None or box["width"] <= 0 or box["height"] <= 0:
            raise ClickCaptchaError("The challenge image has no usable rectangle.")
        return {key: round(float(box[key]), 2) for key in ("x", "y", "width", "height")}

    def device_pixel_ratio(self) -> float:
        return float(self.page.evaluate("window.devicePixelRatio") or 1.0)

    def click_point(self, x: float, y: float) -> dict[str, Any]:
        """Click one normalized image point and return the mapped coordinates."""
        self._assert_on_demo()
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ClickCaptchaError(f"Point outside the image: ({x}, {y})")
        image = self._one(IMAGE)
        image.first.scroll_into_view_if_needed()
        box = image.first.bounding_box()
        if box is None or box["width"] <= 0 or box["height"] <= 0:
            raise ClickCaptchaError("The challenge image has no usable rectangle.")
        client = coords.image_to_element(x, y, box)
        before = self.page.locator(POINTS).count()
        self.page.mouse.click(*client)
        deadline = perf_counter() + 2.0
        after = before
        while perf_counter() < deadline:
            after = self.page.locator(POINTS).count()
            if after > before:
                break
            self.page.wait_for_timeout(100)
        if after <= before:
            raise ClickCaptchaError("The click did not create a numbered marker.")
        return {
            "x": round(float(x), 6),
            "y": round(float(y), 6),
            "client": {"x": round(client[0], 2), "y": round(client[1], 2)},
            "device": {
                "x": coords.client_to_device(client, self.device_pixel_ratio())[0],
                "y": coords.client_to_device(client, self.device_pixel_ratio())[1],
            },
            "marker": after,
        }

    def click_points(self, points: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Click points in the given order; each point needs normalized x and y."""
        return [self.click_point(float(point["x"]), float(point["y"])) for point in points]

    def submit(self, timeout_s: float = 6.0) -> tuple[str, str | None]:
        """Press Check and return (passed|incorrect|unknown, feedback)."""
        self._assert_on_demo()
        snapshot = self.snapshot()
        if SUCCESS_TEXT.lower() in (snapshot.get("feedback") or "").lower():
            return "passed", SUCCESS_TEXT
        check = self.page.locator(CHECK)
        if check.count() != 1:
            raise ClickCaptchaError("The Check button is missing.")
        check.click()
        deadline = perf_counter() + timeout_s
        while perf_counter() < deadline:
            snapshot = self.snapshot()
            text = snapshot.get("feedback") or ""
            if SUCCESS_TEXT.lower() in text.lower():
                return "passed", text
            if ERROR_TEXT.lower() in text.lower():
                return "incorrect", text
            self.page.wait_for_timeout(120)
        return "unknown", self.snapshot().get("feedback")

    def reset(self, timeout_s: float = 3.0) -> None:
        """Clear markers, falling back to a reload if Reset did not settle."""
        self._assert_on_demo()
        reset = self.page.locator(RESET)
        if reset.count() == 1 and reset.first.is_visible():
            reset.click()
            deadline = perf_counter() + timeout_s
            while perf_counter() < deadline:
                snapshot = self.snapshot()
                if snapshot["markers"] == 0 and snapshot["check_visible"]:
                    return
                self.page.wait_for_timeout(100)
        self.page.reload(wait_until="domcontentloaded")
        self._assert_on_demo()
        self.challenge()

    def next_challenge(self) -> ClickChallenge:
        self.reset()
        return self.challenge()

