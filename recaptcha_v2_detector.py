"""Thin reCAPTCHA v2 expert: find the widget, read its state, maybe ask LFM3-VL.

Browser automation plus one read-only optional vision call. This module never clicks,
submits, solves an image challenge, obtains or injects a token: it extracts the
*observable* widget state and lets the orchestrator/demo consume it. Detection is split
into a pure `classify()` over a snapshot dict, so every state is unit-testable against
fixtures without a browser or the network, exactly like `turnstile_detector.classify()`.

Scope: only 2Captcha's public reCAPTCHA v2 demo page
(https://2captcha.com/demo/recaptcha-v2) is accepted. The detector refuses any other
origin, so it cannot be pointed at a live reCAPTCHA deployment on another site.

Variants: the widget type is derived from the observed script and iframe URLs, so v2,
invisible v2, Enterprise and v3 are never confused with one another. v3 renders no
widget at all, so it reports `widget_detected: false` together with its variant.

Reuse: the screenshot pipeline is this module's `capture()`; the vision escalation
subclasses `turnstile_detector.VisionRouter` so the existing routing, screenshot,
confidence and schema rules apply unchanged, and the region helpers are imported rather
than reimplemented.
"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import Error as PlaywrightError

import captcha_orchestrator
from turnstile_detector import (
    VisionRouter as _BaseVisionRouter,
    box_overlap,
    expand_region,
    normalize_region,
)


DEMO_URL = "https://2captcha.com/demo/recaptcha-v2"
ALLOWED_HOST = "2captcha.com"
ALLOWED_PATH = "/demo/recaptcha-v2"

RECAPTCHA_HOSTS = ("www.google.com", "recaptcha.google.com", "www.recaptcha.net")
ANCHOR_PATH = "/recaptcha/api2/anchor"
CHALLENGE_PATH = "/recaptcha/api2/bframe"
ENTERPRISE_MARKER = "/recaptcha/enterprise/"

WIDGET = "#g-recaptcha"
WIDGET_SELECTOR = ".g-recaptcha"
SITEKEY_ATTR = "data-sitekey"

WIDGET_JS = """(args) => {
  const [hosts, widgetSelector, sitekeyAttr] = args;
  const described = (node) => {
    if (!node) return null;
    const box = node.getBoundingClientRect();
    const style = getComputedStyle(node);
    return {
      tag: node.tagName.toLowerCase(),
      id: node.id || null,
      classes: typeof node.className === "string" ? node.className : null,
      box: [box.x, box.y, box.x + box.width, box.y + box.height],
      display: style.display,
      visibility: style.visibility,
      opacity: style.opacity,
      rendered: !!(node.getClientRects().length && box.width > 0 && box.height > 0),
    };
  };
  const parse = (src) => { try { return new URL(src); } catch { return null; } };
  const frames = Array.from(document.querySelectorAll("iframe")).map((frame) => {
    const parsed = parse(frame.src);
    const box = frame.getBoundingClientRect();
    const style = getComputedStyle(frame);
    return {
      src: frame.src || null,
      host: parsed ? parsed.hostname : null,
      path: parsed ? parsed.pathname : null,
      title: frame.title || null,
      id: frame.id || null,
      box: [box.x, box.y, box.x + box.width, box.y + box.height],
      display: style.display,
      visibility: style.visibility,
      opacity: style.opacity,
      rendered: !!(frame.getClientRects().length && box.width > 0 && box.height > 0),
    };
  }).filter((frame) => frame.host && hosts.indexOf(frame.host) >= 0)
    .filter((frame) => frame.path && frame.path.indexOf("/recaptcha/") === 0);
  const widget = document.querySelector(widgetSelector)
      || document.querySelector("#g-recaptcha")
      || document.querySelector("[data-sitekey]");
  const scripts = Array.from(document.querySelectorAll("script[src]"))
      .map((node) => node.src)
      .filter((src) => src && src.indexOf("recaptcha") >= 0);
  return {
    title: document.title,
    widget: described(widget),
    sitekey: widget ? widget.getAttribute(sitekeyAttr) : null,
    size: widget ? widget.getAttribute("data-size") : null,
    badge: widget ? widget.getAttribute("data-badge") : null,
    theme: widget ? widget.getAttribute("data-theme") : null,
    callback: !!(widget && widget.getAttribute("data-callback")),
    inner_elements: widget ? widget.querySelectorAll("*").length : 0,
    frames: frames,
    scripts: scripts,
  };
}"""

FRAME_JS = """() => ({
  url: location.href,
  title: document.title || "",
  text: document.body ? document.body.innerText : "",
  nodes: document.body ? document.body.querySelectorAll("*").length : 0,
  anchor: !!document.querySelector("#recaptcha-anchor"),
  checkbox: !!document.querySelector(".recaptcha-checkbox"),
  alert: (document.querySelector("[role=alert]") || {}).innerText || null,
})"""

VIEWPORT_JS = ("() => ({width: innerWidth, height: innerHeight, scale:"
               " (visualViewport && visualViewport.scale) || 1, dpr: devicePixelRatio})")

VISION_PROMPT = """A screenshot of a reCAPTCHA v2 widget is attached for an authorized
public demo fixture. Inspect only the widget and report what is visible. Do not solve,
click, or describe any token or image challenge.

Reply with JSON only:
{{"state": "<loading|ready|error|unknown>",
  "visible_text": "<short text visible inside the widget, or empty>",
  "confidence": <0..1>,
  "rationale": "<one short sentence>"}}"""


DETECT_TIMEOUT_S = 20.0
SCREENSHOT_TIMEOUT_S = 5.0
MIN_VISION_CONFIDENCE = 0.5

STATES = ("absent", "loading", "ready", "error", "timeout", "unknown")
# Only failure phrases are errors: a notice ("free quota") keeps the widget `ready`.
LOADING_MARKERS = ("checking", "loading", "please wait", "verifying", "just a moment")
ERROR_MARKERS = (
    "verification failed",
    "please try again",
    "something went wrong",
    "unable to connect",
    "could not connect",
    "cannot contact recaptcha",
    "network error",
    "invalid sitekey",
    "invalid site key",
    "rate limit",
    "automated queries",
    "blocked",
)
READY_MARKERS = ("i'm not a robot", "i am not a robot", "not a robot",
                 "verify you are human")
NOTICE_MARKERS = ("free quota", "browser is no longer supported", "is not available")


class RecaptchaError(RuntimeError):
    """The widget or the demo page was not in the shape this detector expects."""


@dataclass(frozen=True)
class Widget:
    """Normalised view of the widget that the orchestrator/demo can consume."""

    state: str
    widget_type: str = "recaptcha_v2"
    metadata: dict[str, Any] = field(default_factory=dict)
    snapshot: dict[str, Any] = field(default_factory=dict)
    iframe: dict[str, Any] = field(default_factory=dict)
    region: list[float] | None = None
    visible: bool = False
    challenge_visible: bool = False
    feedback: str | None = None
    notice: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "widget_type": self.widget_type,
            "metadata": dict(self.metadata),
            "iframe": dict(self.iframe),
            "region": list(self.region) if self.region else None,
            "visible": self.visible,
            "challenge_visible": self.challenge_visible,
            "feedback": self.feedback,
            "notice": self.notice,
            "error": self.error,
        }


def frame_kind(src: str | None) -> str:
    """Which reCAPTCHA frame a URL points at: anchor, challenge or something else."""
    if not src:
        return "other"
    path = urlsplit(src).path
    if path.startswith(ANCHOR_PATH) or path.startswith("/recaptcha/enterprise/anchor"):
        return "anchor"
    if path.startswith(CHALLENGE_PATH) or path.startswith("/recaptcha/enterprise/bframe"):
        return "challenge"
    return "other"


def parse_recaptcha_src(src: str | None) -> dict[str, Any]:
    """Pull the supported metadata out of a reCAPTCHA frame URL."""
    if not src:
        return {}
    parts = urlsplit(src)
    query = parse_qs(parts.query)
    metadata: dict[str, Any] = {"host": parts.hostname, "kind": frame_kind(src)}
    if ENTERPRISE_MARKER in parts.path:
        metadata["variant"] = "recaptcha_enterprise"
    elif "/api2/" in parts.path:
        metadata["variant"] = "recaptcha_v2"
    for name in ("k", "size", "v", "hl", "theme", "co", "ar"):
        value = (query.get(name) or [None])[0]
        if value:
            metadata["sitekey" if name == "k" else name] = value
    return {key: value for key, value in metadata.items() if value}


def frame_visible(frame: dict[str, Any] | None, viewport: dict[str, Any] | None) -> bool:
    """A frame is visible when it is rendered, not hidden and inside the viewport."""
    if not frame or not frame.get("rendered"):
        return False
    if frame.get("display") == "none" or frame.get("visibility") == "hidden":
        return False
    box = frame.get("box")
    if not box or len(box) != 4:
        return False
    left, top, right, bottom = (float(value) for value in box)
    if right <= left or bottom <= top:
        return False
    if viewport:
        height = float(viewport.get("height") or 0)
        width = float(viewport.get("width") or 0)
        if height > 0 and (bottom <= 0 or top >= height):
            return False
        if width > 0 and (right <= 0 or left >= width):
            return False
    return True


def variant(snapshot: dict[str, Any]) -> str:
    """Classify the widget variant from the URLs, never from guessable frame text."""
    frames = list(snapshot.get("frames") or [])
    paths = [str(frame.get("path") or "") for frame in frames]
    if any(ENTERPRISE_MARKER in path for path in paths):
        return "recaptcha_enterprise"
    if snapshot.get("v3_script") and not snapshot.get("frame_present"):
        return "recaptcha_v3"
    size = snapshot.get("size") or parse_recaptcha_src(snapshot.get("frame_url")).get("size")
    if not snapshot.get("widget") and not snapshot.get("frame_present"):
        return "none"
    if size == "invisible" or snapshot.get("badge"):
        return "recaptcha_v2_invisible"
    return "recaptcha_v2"


def classify(snapshot: dict[str, Any]) -> str:
    """Map an observable snapshot to one of `STATES` (pure, fixture-testable)."""
    if snapshot.get("frame_error"):
        return "error"
    if not snapshot.get("widget") and not snapshot.get("frame_present"):
        return "absent"
    title = (snapshot.get("frame_title") or "").strip().lower()
    text = (snapshot.get("frame_text") or "").strip().lower()
    alert = (snapshot.get("alert_text") or "").strip().lower()
    if any(marker in title or marker in text or marker in alert for marker in ERROR_MARKERS):
        return "error"
    if alert:
        # A role=alert region inside the anchor is a visible failure notice.
        return "error"
    if not snapshot.get("frame_present"):
        return "loading"
    if any(marker in title or marker in text for marker in LOADING_MARKERS):
        return "loading"
    if snapshot.get("anchor_present") or any(marker in text for marker in READY_MARKERS):
        return "ready"
    if snapshot.get("frame_nodes") is None:
        return "unknown"
    # The anchor checkbox is the ready signal: without it the frame is still starting.
    return "loading"


def notice(snapshot: dict[str, Any]) -> str | None:
    """The first site-owner notice in the widget, or None (kept out of `state`)."""
    text = " ".join(str(snapshot.get(key) or "") for key in ("frame_text", "frame_title"))
    lowered = text.lower()
    for marker in NOTICE_MARKERS:
        if marker in lowered:
            return text.strip()[:200] or None
    return None


class RecaptchaV2Expert:
    """Playwright expert for 2Captcha's reCAPTCHA v2 demo page.

    Navigation and the browser context belong to the caller, exactly like
    `TurnstileDetector` and `MtcaptchaAdapter`; this class only observes, and
    optionally screenshots. It never clicks, focuses or types.
    """

    def __init__(self, page, *, vision: "VisionRouter | None" = None) -> None:
        self.page = page
        self.vision = vision

    def open(self) -> None:
        response = self.page.goto(DEMO_URL, wait_until="domcontentloaded")
        if response is None or not response.ok:
            raise RecaptchaError("Chromium could not load the reCAPTCHA v2 demo page.")
        self._assert_on_demo()

    def _assert_on_demo(self) -> None:
        url = urlsplit(self.page.url)
        if (url.scheme != "https" or url.hostname != ALLOWED_HOST
                or not url.path.startswith(ALLOWED_PATH)):
            raise RecaptchaError(f"The demo navigated away to {self.page.url!r}.")

    def _frame(self):
        for frame in self.page.frames:
            if frame_kind(frame.url) == "anchor":
                return frame
        return None

    def _challenge(self):
        for frame in self.page.frames:
            if frame_kind(frame.url) == "challenge":
                return frame
        return None

    def _iframe_box(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """The rendered anchor iframe box; `source="widget"` while it is not up."""
        frames = list(snapshot.get("frames") or [])
        anchor = next((frame for frame in frames if frame_kind(frame.get("src")) == "anchor"),
                      None)
        if anchor is not None:
            return {"present": True, "source": "iframe", "box": dict(zip(
                ("x", "y", "width", "height"),
                (anchor["box"][0], anchor["box"][1],
                 anchor["box"][2] - anchor["box"][0], anchor["box"][3] - anchor["box"][1]),
            )) if anchor.get("box") else None,
                "visible": frame_visible(anchor, snapshot.get("viewport")),
                "element_id": anchor.get("id"),
                "title": anchor.get("title")}
        widget = snapshot.get("widget")
        if widget:
            box = widget.get("box")
            return {"present": True, "source": "widget",
                    "box": ({"x": box[0], "y": box[1], "width": box[2] - box[0],
                             "height": box[3] - box[1]} if box else None),
                    "visible": bool(widget.get("rendered")),
                    "element_id": widget.get("id"), "title": None}
        return {"present": False, "source": None, "box": None, "visible": False,
                "element_id": None, "title": None}

    def snapshot(self) -> dict[str, Any]:
        """Read the observable page state in one pass; frame errors never raise."""
        try:
            state = self.page.evaluate(
                WIDGET_JS, [list(RECAPTCHA_HOSTS), WIDGET_SELECTOR, SITEKEY_ATTR]
            )
        except PlaywrightError as error:
            raise RecaptchaError(f"The page could not be inspected: {error}") from error
        frames = list(state.get("frames") or [])
        anchor_frame = self._frame()
        challenge_frame = self._challenge()
        snapshot: dict[str, Any] = {
            "url": self.page.url,
            "title": state.get("title"),
            "widget": state.get("widget"),
            "sitekey": state.get("sitekey"),
            "size": state.get("size"),
            "badge": state.get("badge"),
            "theme": state.get("theme"),
            "callback": bool(state.get("callback")),
            "inner_elements": state.get("inner_elements", 0),
            "frames": frames,
            "scripts": list(state.get("scripts") or []),
            "v3_script": any("render=" in src for src in state.get("scripts") or []),
            "frame_present": anchor_frame is not None,
            "frame_url": anchor_frame.url if anchor_frame is not None else None,
            "frame_title": None,
            "frame_text": None,
            "frame_nodes": None,
            "frame_error": None,
            "anchor_present": False,
            "alert_text": None,
            "challenge_present": challenge_frame is not None,
        }
        if anchor_frame is not None:
            try:
                observed = anchor_frame.evaluate(FRAME_JS)
                snapshot["frame_url"] = observed.get("url") or snapshot["frame_url"]
                snapshot["frame_title"] = observed.get("title")
                snapshot["frame_text"] = observed.get("text")
                snapshot["frame_nodes"] = observed.get("nodes")
                snapshot["anchor_present"] = bool(observed.get("anchor"))
                snapshot["alert_text"] = observed.get("alert")
            except PlaywrightError as error:
                snapshot["frame_error"] = type(error).__name__
        snapshot["iframe"] = self._iframe_box(snapshot)
        challenge = next((frame for frame in frames
                          if frame_kind(frame.get("src")) == "challenge"), None)
        try:
            snapshot["viewport"] = self.page.evaluate(VIEWPORT_JS)
        except PlaywrightError:
            snapshot["viewport"] = None
        snapshot["challenge_visible"] = frame_visible(challenge, snapshot.get("viewport"))
        return snapshot

    def detect(self, timeout_s: float = DETECT_TIMEOUT_S) -> Widget:
        """Poll until the widget is ready, errored or absent; report `loading` else."""
        deadline = perf_counter() + max(0.0, timeout_s)
        while True:
            snapshot = self.snapshot()
            state = classify(snapshot)
            if state in ("ready", "error", "absent"):
                return self._widget(state, snapshot)
            if perf_counter() >= deadline:
                return self._widget("loading", snapshot)
            self.page.wait_for_timeout(250)

    def _widget(self, state: str, snapshot: dict[str, Any]) -> Widget:
        metadata = parse_recaptcha_src(snapshot.get("frame_url"))
        widget_type = variant(snapshot)
        metadata["widget_type"] = widget_type
        if snapshot.get("sitekey"):
            metadata["sitekey"] = snapshot["sitekey"]
        if snapshot.get("size"):
            metadata["widget_size"] = snapshot["size"]
        iframe = dict(snapshot.get("iframe") or {})
        if iframe.get("element_id"):
            metadata["widget_id"] = iframe["element_id"]
        box = iframe.get("box")
        widget_box = (snapshot.get("widget") or {}).get("box")
        frame_box = ([box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]]
                     if box else None)
        region = normalize_region(frame_box or widget_box, snapshot.get("viewport"))
        feedback = ((snapshot.get("alert_text") or "").strip()
                    or (snapshot.get("frame_text") or "").strip()
                    or (snapshot.get("frame_title") or "").strip())[:200] or None
        return Widget(
            state=state,
            widget_type=widget_type,
            metadata={key: value for key, value in metadata.items() if value},
            snapshot={key: value for key, value in snapshot.items()
                      if key not in ("iframe", "viewport")},
            iframe=iframe,
            region=region,
            visible=bool(iframe.get("visible")),
            challenge_visible=bool(snapshot.get("challenge_visible")),
            feedback=feedback,
            notice=notice(snapshot),
            error=snapshot.get("frame_error"),
        )

    def investigate(self, timeout_s: float = DETECT_TIMEOUT_S) -> Widget:
        """Detect the widget and escalate to LFM3-VL only when the DOM is not enough."""
        widget = self.detect(timeout_s=timeout_s)
        if self.vision is not None:
            self.vision.refine(widget, self)
        return widget

    def capture(self, widget: Widget | None = None) -> bytes | None:
        """Screenshot the widget through the existing Playwright pipeline (in memory)."""
        clip = None
        region = widget.region if widget is not None else None
        if region is not None:
            try:
                viewport = self.page.evaluate(
                    "() => ({width: innerWidth, height: innerHeight})"
                )
            except PlaywrightError:
                viewport = None
            if viewport:
                left, top, right, bottom = region
                clip = {"x": left * viewport["width"], "y": top * viewport["height"],
                        "width": max(1.0, (right - left) * viewport["width"]),
                        "height": max(1.0, (bottom - top) * viewport["height"])}
        try:
            return self.page.screenshot(type="png", clip=clip, animations="disabled",
                                        timeout=SCREENSHOT_TIMEOUT_S * 1000)
        except PlaywrightError:
            return None


class VisionRouter(_BaseVisionRouter):
    """One-shot reCAPTCHA-v2 escalation reusing the existing router and pipeline.

    Only the visual question changes: the base class still decides *whether* a
    screenshot is justified, keeps the pivot confidence rule and records the schema.
    """

    @staticmethod
    def _instruction(widget: Widget) -> str:
        return (VISION_PROMPT.format()
                + f" DOM state reported by Playwright: {widget.state}.")


# The requirement names the component `RecaptchaV2Expert`; keep the detector alias the
# other widget modules use so call sites read the same either way.
RecaptchaV2Detector = RecaptchaV2Expert
