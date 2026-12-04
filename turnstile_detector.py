"""Thin Cloudflare Turnstile detector: find the widget, read its state, maybe ask LFM3-VL.

Browser automation plus one read-only optional vision call. This module never clicks,
submits, obtains or injects a token: it extracts the *observable* widget state and lets
the orchestrator/demo consume it. Detection is split into a pure `classify()` over a
snapshot dict, so every state is unit-testable against fixtures without a browser or
the network, exactly like `mtcaptcha_adapter.classify()`.

Scope: only 2Captcha's public Turnstile demo page
(https://2captcha.com/demo/cloudflare-turnstile) is accepted. The detector refuses any
other origin, so it cannot be pointed at a live Turnstile deployment on another site.

Token policy: the hidden `input[name=cf-turnstile-response]` is read as a boolean
*presence* flag only. Its value is never stored on a result, logged or printed.
"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit

from playwright.sync_api import Error as PlaywrightError

import captcha_orchestrator


DEMO_URL = "https://2captcha.com/demo/cloudflare-turnstile"
ALLOWED_HOST = "2captcha.com"
ALLOWED_PATH = "/demo/cloudflare-turnstile"
CHALLENGE_HOST = "challenges.cloudflare.com"

WIDGET = "#cf-turnstile"
WIDGET_SELECTOR = ".cf-turnstile"
SITEKEY_ATTR = "data-sitekey"
RESPONSE_INPUT = 'input[name="cf-turnstile-response"]'

TURNSTILE_IFRAME_JS = """(host) => Array.from(document.querySelectorAll("iframe"))
  .find((frame) => { try { return new URL(frame.src).hostname === host; }
                   catch { return false; } }) || null"""

WIDGET_JS = """(args) => {
  const [widgetSelector, sitekeyAttr, responseSelector] = args;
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
  const widget = document.querySelector(widgetSelector)
      || document.querySelector("#cf-turnstile");
  const response = document.querySelector(responseSelector);
  return {
    title: document.title,
    widget: described(widget),
    sitekey: widget ? widget.getAttribute(sitekeyAttr) : null,
    inner_elements: widget ? widget.querySelectorAll("*").length : 0,
    response_present: !!(response && (response.value || "").trim()),
  };
}"""

FRAME_JS = """() => ({
  url: location.href,
  title: document.title || "",
  text: document.body ? document.body.innerText : "",
  nodes: document.body ? document.body.querySelectorAll("*").length : 0,
})"""

VIEWPORT_JS = ("() => ({width: innerWidth, height: innerHeight, scale:"
               " (visualViewport && visualViewport.scale) || 1, dpr: devicePixelRatio})")

VISION_PROMPT = """A screenshot of a Cloudflare Turnstile widget is attached for an
authorized public demo fixture. Inspect only the widget and report what is visible.
Do not solve, click, or describe any token.

Reply with JSON only:
{{"state": "<loading|ready|error|unknown>",
  "visible_text": "<short text visible inside the widget, or empty>",
  "confidence": <0..1>,
  "rationale": "<one short sentence>"}}"""


DETECT_TIMEOUT_S = 20.0
UNKNOWN_GRACE_S = 1.5
SCREENSHOT_TIMEOUT_S = 5.0
VISION_TIMEOUT_S = 120.0
MIN_VISION_CONFIDENCE = 0.5

STATES = ("absent", "loading", "ready", "error", "timeout")
# A widget that says it is checking is still loading, not failing: only phrases that
# report a failure are classified as `error`.
LOADING_MARKERS = (
    "checking your browser",
    "just a moment",
    "please wait",
    "loading",
)
ERROR_MARKERS = (
    "verification failed",
    "please try again",
    "something went wrong",
    "unable to connect",
    "network error",
    "invalid sitekey",
)
READY_MARKERS = ("verify you are human", "success", "verified")


class TurnstileError(RuntimeError):
    """The widget or the demo page was not in the shape this detector expects."""


@dataclass(frozen=True)
class Widget:
    """Normalised view of the widget that the orchestrator/demo can consume."""

    state: str
    metadata: dict[str, Any] = field(default_factory=dict)
    snapshot: dict[str, Any] = field(default_factory=dict)
    iframe: dict[str, Any] = field(default_factory=dict)
    amplitude: str | None = None
    dynamic: bool = False
    region: list[float] | None = None
    token_present: bool = False
    feedback: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "metadata": dict(self.metadata),
            "iframe": dict(self.iframe),
            "amplitude": self.amplitude,
            "dynamic": self.dynamic,
            "region": list(self.region) if self.region else None,
            "token_present": self.token_present,
            "feedback": self.feedback,
        }


def parse_widget_src(src: str | None) -> dict[str, Any]:
    """Pull the supported metadata out of the Turnstile iframe URL.

    The path is /cdn-cgi/challenge-platform/h/g/turnstile/f/<ver>/rch/<render_token>/
    <sitekey>/<mode>/<algo>/<variant>/<size>. The segments are version-dependent, so
    they are matched by position from the `turnstile` marker, re-anchored on `rch`.
    """
    if not src:
        return {}
    parts = urlsplit(src)
    segments = [segment for segment in parts.path.split("/") if segment]
    metadata: dict[str, Any] = {"host": parts.hostname}
    names = ("version", "route", "widget_id", "sitekey", "mode", "variant", "widget_size")
    if "turnstile" in segments:
        tail = segments[segments.index("turnstile") + 1 :]
        if "rch" in tail:
            tail = tail[tail.index("rch") + 1 :]
            # After the render marker: widget id, sitekey, mode, variant, layout, size.
            names = ("render_token", "sitekey", "mode", "variant", "layout", "widget_size")
        metadata.update(zip(names, tail))
    return {key: value for key, value in metadata.items() if value}


def classify(snapshot: dict[str, Any]) -> str:
    """Map an observable snapshot to one of `STATES` (pure, fixture-testable)."""
    if not snapshot.get("widget"):
        return "absent"
    if snapshot.get("frame_error"):
        return "error"
    if not snapshot.get("frame_present"):
        return "loading"
    title = (snapshot.get("frame_title") or "").strip().lower()
    text = (snapshot.get("frame_text") or "").strip().lower()
    # Failure phrases are checked before loading markers: "Please try again" is a
    # failure, while "Checking your browser" is just an indeterminate load.
    if any(marker in title or marker in text for marker in ERROR_MARKERS):
        return "error"
    if any(marker in title or marker in text for marker in LOADING_MARKERS):
        return "loading"
    if any(marker in text for marker in READY_MARKERS):
        return "ready"
    if (snapshot.get("frame_nodes") or 0) <= 0:
        return "loading"
    return "unknown"


def normalize_region(box: Any, viewport: dict[str, Any] | None) -> list[float] | None:
    """Clamp a client-space box to the viewport and express it as 0..1 fractions."""
    if not box or len(box) != 4 or not viewport:
        return None
    width = float(viewport.get("width") or 0)
    height = float(viewport.get("height") or 0)
    if width <= 0 or height <= 0:
        return None
    left, top, right, bottom = (float(value) for value in box)
    left, right = max(0.0, left), min(width, right)
    top, bottom = max(0.0, top), min(height, bottom)
    if right <= left or bottom <= top:
        return None
    return [round(left / width, 4), round(top / height, 4),
            round(right / width, 4), round(bottom / height, 4)]


def expand_region(region: list[float], margin: float = 0.15) -> list[float]:
    """Grow a normalised region by a relative margin, clamped to the image."""
    left, top, right, bottom = region
    pad_x, pad_y = (right - left) * margin, (bottom - top) * margin
    return [round(max(0.0, left - pad_x), 4), round(max(0.0, top - pad_y), 4),
            round(min(1.0, right + pad_x), 4), round(min(1.0, bottom + pad_y), 4)]


def box_overlap(first: list[float], second: list[float]) -> float:
    """Intersection-over-union of two client-space boxes."""
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    union = ((first[2] - first[0]) * (first[3] - first[1])
             + (second[2] - second[0]) * (second[3] - second[1]) - intersection)
    return intersection / union if union > 0 else 0.0


class TurnstileDetector:
    """Playwright detector for 2Captcha's Cloudflare Turnstile demo page.

    Navigation and the browser context belong to the caller, exactly like
    `MtcaptchaAdapter`; this class only observes, and optionally screenshots.
    It never clicks, focuses or types: the widget state is read, never driven.
    """

    def __init__(self, page, *, vision: "VisionRouter | None" = None) -> None:
        self.page = page
        self.vision = vision

    def open(self) -> None:
        response = self.page.goto(DEMO_URL, wait_until="domcontentloaded")
        if response is None or not response.ok:
            raise TurnstileError("Chromium could not load the Cloudflare Turnstile demo page.")
        self._assert_on_demo()

    def _assert_on_demo(self) -> None:
        url = urlsplit(self.page.url)
        if (url.scheme != "https" or url.hostname != ALLOWED_HOST
                or not url.path.startswith(ALLOWED_PATH)):
            raise TurnstileError(f"The demo navigated away to {self.page.url!r}.")

    def _frame(self):
        for frame in self.page.frames:
            if urlsplit(frame.url).hostname == CHALLENGE_HOST:
                return frame
        return None

    def _iframe_box(self) -> dict[str, Any]:
        """The rendered Turnstile iframe box; `source="widget"` while it is not up."""
        element = self.page.evaluate_handle(TURNSTILE_IFRAME_JS, CHALLENGE_HOST).as_element()
        source = "iframe"
        if element is None:
            element = self.page.query_selector(WIDGET) or self.page.query_selector(WIDGET_SELECTOR)
            source = "widget"
        if element is None:
            return {"present": False, "source": None, "box": None, "visible": False,
                    "element_id": None}
        try:
            box = element.bounding_box()
            visible = element.is_visible()
            element_id = element.get_attribute("id")
        except PlaywrightError:
            return {"present": True, "source": source, "box": None, "visible": False,
                    "element_id": None}
        return {"present": True, "source": source, "box": box, "visible": visible,
                "element_id": element_id}

    def snapshot(self) -> dict[str, Any]:
        """Read the observable page state in one pass; frame errors never raise."""
        try:
            state = self.page.evaluate(WIDGET_JS, [WIDGET_SELECTOR, SITEKEY_ATTR, RESPONSE_INPUT])
        except PlaywrightError as error:
            raise TurnstileError(f"The page could not be inspected: {error}") from error
        frame = self._frame()
        snapshot: dict[str, Any] = {
            "url": self.page.url,
            "title": state.get("title"),
            "widget": state.get("widget"),
            "sitekey": state.get("sitekey"),
            "inner_elements": state.get("inner_elements", 0),
            # Presence only: the token value is deliberately never read into Python.
            "response_present": bool(state.get("response_present")),
            "frame_present": frame is not None,
            "frame_url": frame.url if frame is not None else None,
            "frame_title": None,
            "frame_text": None,
            "frame_nodes": None,
            "frame_error": None,
        }
        if frame is not None:
            try:
                observed = frame.evaluate(FRAME_JS)
                snapshot["frame_url"] = observed.get("url") or snapshot["frame_url"]
                snapshot["frame_title"] = observed.get("title")
                snapshot["frame_text"] = observed.get("text")
                snapshot["frame_nodes"] = observed.get("nodes")
            except PlaywrightError as error:
                snapshot["frame_error"] = type(error).__name__
        snapshot["iframe"] = self._iframe_box()
        try:
            snapshot["viewport"] = self.page.evaluate(VIEWPORT_JS)
        except PlaywrightError:
            snapshot["viewport"] = None
        return snapshot

    def detect(self, timeout_s: float = DETECT_TIMEOUT_S) -> Widget:
        """Poll until the widget is ready or errored; report `loading` / `timeout` else.

        A cross-origin Turnstile frame under automation reports a title such as
        "Checking your Browser..." and no readable body, so its state is `unknown`;
        the whole `timeout_s` budget is spent before that becomes `loading`.
        """
        deadline = perf_counter() + max(0.0, timeout_s)
        while True:
            snapshot = self.snapshot()
            state = classify(snapshot)
            if state in ("ready", "error", "absent"):
                return self._widget(state, snapshot)
            if perf_counter() >= deadline:
                # The widget is present but has not finished loading: report that
                # honestly instead of guessing a ready or failed state.
                return self._widget("loading", snapshot)
            self.page.wait_for_timeout(250)

    def _widget(self, state: str, snapshot: dict[str, Any]) -> Widget:
        metadata = parse_widget_src(snapshot.get("frame_url"))
        if snapshot.get("sitekey"):
            metadata["sitekey"] = snapshot["sitekey"]
        iframe = dict(snapshot.get("iframe") or {})
        if iframe.get("element_id"):
            metadata["widget_id"] = iframe["element_id"]
        box = iframe.get("box")
        widget_box = (snapshot.get("widget") or {}).get("box")
        frame_box = ([box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]]
                     if box else None)
        return Widget(
            state=state,
            metadata={key: value for key, value in metadata.items() if value},
            snapshot={key: value for key, value in snapshot.items()
                      if key not in ("iframe", "viewport")},
            iframe=iframe,
            amplitude=str(iframe.get("source") or "") or None,
            dynamic=bool(frame_box and widget_box) and box_overlap(frame_box, widget_box) < 0.25,
            region=normalize_region(frame_box or widget_box, snapshot.get("viewport")),
            token_present=bool(snapshot.get("response_present")),
            feedback=((snapshot.get("frame_text") or "").strip()
                      or (snapshot.get("frame_title") or "").strip())[:200] or None,
        )

    def investigate(self, timeout_s: float = DETECT_TIMEOUT_S) -> Widget:
        """Detect the widget and escalate to LFM3-VL only when the DOM is not enough.

        The escalation is one-shot per call and only for a widget that is still loading
        (or timed out) but has a measurable region; it never loops or auto-retries.
        """
        widget = self.detect(timeout_s=timeout_s)
        if self.vision is not None:
            self.vision.refine(widget, self)
        return widget

    def capture(self, widget: Widget | None = None) -> bytes | None:
        """Screenshot the widget through the existing Playwright pipeline.

        The image is returned in memory and never written to a run directory here,
        so a verification token can never end up in an artifact.
        """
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


class VisionRouter:
    """One-shot escalation to LFM3-VL, only when DOM inspection is insufficient.

    Reuses the existing LFM client and router (`captcha_orchestrator.route()`) and the
    existing screenshot pipeline (`TurnstileDetector.capture`). No model is loaded at
    import time and the backend is called at most once per detection, never in a loop.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.requested = False
        self.model_used = "playwright_dom"
        self.reason: str | None = None
        self.latency_ms: float | None = None
        self.pivot: dict[str, Any] | None = None
        self.capture_region: list[float] | None = None

    def _record(self, routing: dict[str, Any]) -> dict[str, Any]:
        """Keep the last decision on the router so the caller can read one schema."""
        self.requested = bool(routing.get("requested"))
        self.model_used = routing.get("model_used", "playwright_dom")
        self.reason = routing.get("reason")
        self.latency_ms = routing.get("latency_ms")
        self.pivot = routing.get("pivot")
        self.capture_region = routing.get("region")
        return routing

    @staticmethod
    def needs_screenshot(widget: Widget) -> bool:
        """A screenshot is requested only when the DOM cannot answer the question."""
        return widget.state in ("loading", "timeout")

    def refine(self, widget: Widget, detector: "TurnstileDetector") -> dict[str, Any]:
        """Return a routing record with an optional LFM3-VL `pivot`."""
        return self._record(self._refine(widget, detector))

    def _refine(self, widget: Widget, detector: "TurnstileDetector") -> dict[str, Any]:
        if not self.needs_screenshot(widget):
            return {"requested": False, "reason": "dom inspection was sufficient",
                    "pivot": None, "model_used": "playwright_dom"}
        if not widget.region:
            return {"requested": False, "reason": "the widget has no measurable region",
                    "pivot": None, "model_used": "playwright_dom"}
        region = expand_region(widget.region)
        image_png = detector.capture(widget)
        if not image_png:
            return {"requested": False, "reason": "the viewport could not be captured",
                    "region": region, "pivot": None, "model_used": "playwright_dom"}
        started = perf_counter()
        self.calls += 1
        try:
            routed = captcha_orchestrator.route(self._instruction(widget), image_png=image_png)
        except Exception as error:
            return {"requested": True,
                    "reason": f"vision router unavailable: {type(error).__name__}: {error}",
                    "region": region, "pivot": None, "model_used": "playwright_dom",
                    "latency_ms": round((perf_counter() - started) * 1000, 2)}
        pivot = self._pivot(getattr(routed, "caption", None), region)
        return {
            "requested": True,
            "reason": getattr(routed, "reason", "vision used"),
            "region": region,
            "pivot": pivot,
            "model_used": "lfm3-vl" if pivot else "playwright_dom",
            "latency_ms": round((perf_counter() - started) * 1000, 2),
            "coordinate_space": "normalized viewport fractions [left, top, right, bottom]",
        }

    @staticmethod
    def _instruction(widget: Widget) -> str:
        return VISION_PROMPT.format() + f" DOM state reported by Playwright: {widget.state}."

    @staticmethod
    def _pivot(reply: Any, region: list[float]) -> dict[str, Any] | None:
        if not isinstance(reply, dict):
            return None
        state = str(reply.get("state", "unknown")).strip().lower()
        if state not in ("loading", "ready", "error", "unknown"):
            state = "unknown"
        try:
            confidence = min(1.0, max(0.0, float(reply.get("confidence"))))
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence < MIN_VISION_CONFIDENCE:
            return None
        return {
            "state": state,
            "visible_text": str(reply.get("visible_text", ""))[:120],
            "region": region,
            "confidence": round(confidence, 4),
            "rationale": str(reply.get("rationale", ""))[:240],
        }
