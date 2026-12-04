"""Drive a real pointer onto mock controls and prove where it landed.

Why this module exists
----------------------
The project already drives Chromium through Playwright for the 2Captcha demos, but
those adapters click through the DOM (locator.click()), which teleports the mouse
and never exercises viewport-relative geometry. This module adds the missing layer
for *mock* interaction targets: it resolves the live box, converts it to viewport and
screen coordinates, walks the pointer there in configurable steps, clicks, and reads
the resulting state back.

It is deliberately scoped to local fixtures. Nothing here talks to a live
Cloudflare Turnstile or any other third-party challenge: the caller supplies a
local page (see tests/mock_checkbox.html).

Reused project components
--------------------------
* Browser Controller - the caller owns sync_playwright and the browser context
  (exactly as demo_text_captcha does); this module only drives page.mouse.
* DOM Inspector - :meth:`PointerController.resolve` reads getBoundingClientRect
  through Playwright Locators, chains nested-frame offsets, and hit-tests with
  document.elementFromPoint.
* Accessibility Inspector - targets are addressed by role and accessible name
  (:func:`find_target`, :func:`checkbox_target`), and :func:`describe_element`
  records the ARIA metadata in every observation.
* State Manager - before/after state is sampled through :func:`read_state`; a click
  only counts as verified when the expected transition is observed.
* Unified output schema - :class:`PointerObservation` is one flat, JSON-safe record
  per interaction (target, viewport, coordinates, path, timings, outcome).
* Logging - :func:`append_observation` writes JSONL, matching the existing
  runs/<slug>/<run>/ layout that demo_text_captcha already produces.

Coordinate model
----------------
Three spaces are recorded for every click because they are easy to conflate:

* client - CSS pixels inside the layout viewport, which is what the Playwright
  mouse API and document.elementFromPoint both consume.
* screen - CSS pixels on the OS screen, i.e. what a desktop automation layer
  (pyautogui, AHK) would need: screenX + clientX / zoom. Browser zoom changes
  this mapping, and window position changes screenX/screenY.
* device - physical pixels: clientX * devicePixelRatio, recorded for reporting
  only; input is dispatched in CSS pixels.

Assumption: window.screenX/screenY report the viewport origin in CSS pixels
(Chromium does). If a host reports the window origin instead, screen_point is
off by the browser chrome height; client coordinates stay correct and are the
ones actually dispatched.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from random import Random
import time
from typing import Any, Callable, Sequence

from playwright.sync_api import Error as PlaywrightError, Frame, Locator, Page


DEFAULT_MOVE_STEPS = 24
DEFAULT_MOVE_DURATION_MS = 420.0
DEFAULT_CLICK_HOLD_MS = 45.0
DEFAULT_SETTLE_INTERVAL_MS = 40.0
DEFAULT_SETTLE_ATTEMPTS = 6
DEFAULT_VERIFY_TIMEOUT_MS = 1500.0
DEFAULT_TOLERANCE_PX = 1.5
DEFAULT_BOX_TOLERANCE_PX = 0.5
DEFAULT_CURVE_RATIO = 0.18
DEFAULT_JITTER = 0.12
MAX_MOVE_STEPS = 512
MAX_MOVE_DURATION_MS = 15000.0
MAX_CLICK_POINTS = 8


class PointerError(RuntimeError):
    """Base class for pointer interactions that could not be performed safely."""


class TargetNotVisible(PointerError):
    """The target has no layout box, is detached, or reported zero size."""


class TargetOutsideViewport(PointerError):
    """The target centre is not inside the visible viewport even after scrolling."""


class TargetOccluded(PointerError):
    """Another element is painted on top of the target centre."""


# --------------------------------------------------------------------------- schema


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


@dataclass(frozen=True)
class ViewportMetrics:
    """One snapshot of the layout viewport, the visual viewport and the window."""

    inner_width: float
    inner_height: float
    visual_width: float
    visual_height: float
    zoom: float
    visual_offset_left: float
    visual_offset_top: float
    scroll_x: float
    scroll_y: float
    device_pixel_ratio: float
    screen_x: float
    screen_y: float
    outer_width: float
    outer_height: float

    @property
    def visible_rect(self) -> tuple[float, float, float, float]:
        """Client rectangle the user can actually see (left, top, right, bottom)."""
        left = self.visual_offset_left
        top = self.visual_offset_top
        return left, top, left + self.visual_width, top + self.visual_height

    def as_dict(self) -> dict:
        return _json_safe(asdict(self))


@dataclass(frozen=True)
class TargetGeometry:
    """A resolved target box, expressed in viewport and screen coordinates."""

    box: tuple[float, float, float, float]
    center: tuple[float, float]
    screen_center: tuple[float, float]
    device_center: tuple[float, float]
    frame_offset: tuple[float, float]
    margins: tuple[float, float, float, float]
    inside_viewport: bool
    occluded: bool
    topmost: str | None
    zoom: float
    device_pixel_ratio: float
    hit: dict | None = None

    def as_dict(self) -> dict:
        return _json_safe(asdict(self))


@dataclass(frozen=True)
class MovementPlan:
    """A precomputed pointer path from start to exactly end."""

    start: tuple[float, float]
    end: tuple[float, float]
    points: tuple[tuple[float, float], ...]
    duration_ms: float
    distance: float
    path_length: float
    control: tuple[float, float] | None
    seed: int | None

    @property
    def steps(self) -> int:
        return len(self.points)

    @property
    def max_step_distance(self) -> float:
        return max(
            (math.dist(first, second) for first, second in zip(self.points, self.points[1:])),
            default=0.0,
        )

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["points"] = [[round(x, 2), round(y, 2)] for x, y in self.points]
        payload["steps"] = self.steps
        payload["max_step_distance"] = round(self.max_step_distance, 3)
        payload["path_length"] = round(self.path_length, 3)
        payload["distance"] = round(self.distance, 3)
        return _json_safe(payload)


@dataclass
class PointerObservation:
    """Unified, JSON-safe record for one pointer interaction."""

    target: dict = field(default_factory=dict)
    viewport: dict = field(default_factory=dict)
    expected_state: str | None = None
    before_state: str | None = None
    after_state: str | None = None
    changed: bool = False
    verified: bool = False
    failure: str | None = None
    geometry: dict | None = None
    click_point: tuple[float, float] | None = None
    screen_point: tuple[float, float] | None = None
    device_point: tuple[float, float] | None = None
    hit_test: dict | None = None
    probe: dict | None = None
    plan: dict | None = None
    move_ms: float | None = None
    click_ms: float | None = None
    verify_ms: float | None = None
    latency_ms: float | None = None
    attempts: int = 0

    def as_dict(self) -> dict:
        return _json_safe(asdict(self))


# ------------------------------------------------------------------------- DOM reads


VIEWPORT_JS = """() => ({
  inner_width: window.innerWidth,
  inner_height: window.innerHeight,
  visual_width: window.visualViewport ? window.visualViewport.width : window.innerWidth,
  visual_height: window.visualViewport ? window.visualViewport.height : window.innerHeight,
  zoom: window.visualViewport ? window.visualViewport.scale : 1,
  visual_offset_left: window.visualViewport ? window.visualViewport.offsetLeft : 0,
  visual_offset_top: window.visualViewport ? window.visualViewport.offsetTop : 0,
  scroll_x: window.scrollX,
  scroll_y: window.scrollY,
  device_pixel_ratio: window.devicePixelRatio || 1,
  screen_x: window.screenX,
  screen_y: window.screenY,
  outer_width: window.outerWidth,
  outer_height: window.outerHeight,
})"""

STATE_JS = """(el) => {
  const aria = el.getAttribute("aria-checked");
  if (aria !== null) return aria;
  const pressed = el.getAttribute("aria-pressed");
  if (pressed !== null) return pressed;
  const selected = el.getAttribute("aria-selected");
  if (selected !== null) return selected;
  if (el instanceof HTMLInputElement && (el.type === "checkbox" || el.type === "radio")) {
    return el.indeterminate ? "indeterminate" : (el.checked ? "true" : "false");
  }
  return "";
}"""

DESCRIBE_JS = """(el) => ({
  tag: el.tagName.toLowerCase(),
  id: el.id || null,
  role: el.getAttribute("role") || null,
  name: el.getAttribute("aria-label") || el.getAttribute("name") || null,
  state: el.getAttribute("aria-checked") ?? el.getAttribute("aria-pressed") ?? null,
  disabled: el.getAttribute("aria-disabled") === "true" || el.disabled === true,
  classes: typeof el.className === "string" ? el.className : null,
})"""

HITTEST_JS = """(el, [x, y]) => {
  const top = document.elementFromPoint(x, y);
  const describe = (node) => node ? [node.tagName.toLowerCase(), node.id ? "#" + node.id : "",
                                     node.getAttribute("role") ? "[" + node.getAttribute("role") + "]" : ""].join("") : null;
  return {
    x, y,
    hits_target: top === el || el.contains(top),
    topmost: describe(top),
    target: describe(el),
  };
}"""

TOP_HIT_JS = """(el, [x, y]) => {
  const top = document.elementFromPoint(x, y);
  const describe = (node) => node ? [node.tagName.toLowerCase(), node.id ? "#" + node.id : "",
                                     node.getAttribute("role") ? "[" + node.getAttribute("role") + "]" : ""].join("") : null;
  return {hits: top === el, topmost: describe(top), x, y};
}"""

PROBE_ARM_JS = """() => {
  if (window.__agentpassProbeHandler) {
    window.removeEventListener("pointerdown", window.__agentpassProbeHandler, true);
  }
  window.__agentpassProbe = null;
  window.__agentpassProbeHandler = (event) => {
    window.__agentpassProbe = {
      x: event.clientX,
      y: event.clientY,
      button: event.button,
      pointerType: event.pointerType || null,
      target: (() => {
        let node = event.target;
        while (node && node.nodeType === 1 && !node.id) node = node.parentElement;
        return node && node.id ? node.id : null;
      })(),
    };
  };
  window.addEventListener("pointerdown", window.__agentpassProbeHandler, true);
}"""

PROBE_READ_JS = """() => {
  if (window.__agentpassProbeHandler) {
    window.removeEventListener("pointerdown", window.__agentpassProbeHandler, true);
    window.__agentpassProbeHandler = null;
  }
  const probe = window.__agentpassProbe;
  window.__agentpassProbe = null;
  return probe;
}"""


def read_state(target: Locator) -> str:
    """Read the accessible on/off state of a control (ARIA first, then native)."""
    return str(target.evaluate(STATE_JS) or "")


def describe_element(target: Locator) -> dict:
    """Record which element was targeted: tag, id, role, accessible name, state."""
    return _json_safe(target.evaluate(DESCRIBE_JS))


def find_target(scope: Page | Any, role: str, name: str) -> Locator:
    """Resolve exactly one accessible control; used instead of CSS or fixed points."""
    locator = scope.get_by_role(role, name=name, exact=True)
    count = locator.count()
    if count != 1:
        raise PointerError(f"expected exactly one {role!r} named {name!r}, found {count}")
    return locator


def checkbox_target(scope: Page | Any, name: str = "Verify you are human") -> Locator:
    """The mock Turnstile-style checkbox, addressed by its accessible name."""
    return find_target(scope, "checkbox", name)


def toggle_state(state: str | None) -> str | None:
    if state == "true":
        return "false"
    if state == "false":
        return "true"
    return None


# --------------------------------------------------------------------- the driver


class PointerController:
    """Resolve a live target, plan a path, move, click, and verify the result.

    The controller keeps no assumption about where the target is: every call
    re-reads its box, so window resizes, zoom changes and scrolling need no extra
    bookkeeping. Pass a seeded random.Random for reproducible jitter; the generated
    path is recorded either way.
    """

    def __init__(
        self,
        page: Page,
        *,
        move_steps: int = DEFAULT_MOVE_STEPS,
        move_duration_ms: float = DEFAULT_MOVE_DURATION_MS,
        click_hold_ms: float = DEFAULT_CLICK_HOLD_MS,
        settle_attempts: int = DEFAULT_SETTLE_ATTEMPTS,
        settle_interval_ms: float = DEFAULT_SETTLE_INTERVAL_MS,
        verify_timeout_ms: float = DEFAULT_VERIFY_TIMEOUT_MS,
        tolerance_px: float = DEFAULT_TOLERANCE_PX,
        curve_ratio: float = DEFAULT_CURVE_RATIO,
        jitter: float = DEFAULT_JITTER,
        timeout_ms: float = 10000.0,
        rng: Random | None = None,
    ) -> None:
        if not 1 <= move_steps <= MAX_MOVE_STEPS:
            raise ValueError(f"move_steps must be between 1 and {MAX_MOVE_STEPS}")
        if not 0 < move_duration_ms <= MAX_MOVE_DURATION_MS:
            raise ValueError(f"move_duration_ms must be between 0 and {MAX_MOVE_DURATION_MS}")
        if click_hold_ms < 0 or jitter < 0 or not 0 <= curve_ratio <= 0.5:
            raise ValueError("click_hold_ms, jitter and curve_ratio are out of range")
        if settle_attempts < 1:
            raise ValueError("settle_attempts must be at least 1")
        self.page = page
        self.move_steps = int(move_steps)
        self.move_duration_ms = float(move_duration_ms)
        self.click_hold_ms = float(click_hold_ms)
        self.settle_attempts = int(settle_attempts)
        self.settle_interval_ms = float(settle_interval_ms)
        self.verify_timeout_ms = float(verify_timeout_ms)
        self.tolerance_px = float(tolerance_px)
        self.curve_ratio = float(curve_ratio)
        self.jitter = float(jitter)
        self.timeout_ms = float(timeout_ms)
        self._rng = rng
        self._pointer: tuple[float, float] | None = None

    # -- geometry ----------------------------------------------------------

    def observe(self) -> ViewportMetrics:
        """Read window, visual viewport, zoom, DPR and scroll in one round trip."""
        return ViewportMetrics(**self.page.evaluate(VIEWPORT_JS))

    def to_screen(self, point: tuple[float, float],
                  metrics: ViewportMetrics | None = None) -> tuple[float, float]:
        """Convert a client-coordinate point to OS screen CSS pixels."""
        metrics = metrics or self.observe()
        zoom = metrics.zoom or 1.0
        return (
            round(metrics.screen_x + point[0] / zoom, 2),
            round(metrics.screen_y + point[1] / zoom, 2),
        )

    def to_device(self, point: tuple[float, float],
                  metrics: ViewportMetrics | None = None) -> tuple[float, float]:
        """Convert a client-coordinate point to physical device pixels."""
        metrics = metrics or self.observe()
        return (
            round(point[0] * metrics.device_pixel_ratio, 2),
            round(point[1] * metrics.device_pixel_ratio, 2),
        )

    def resolve(self, target: Locator, *, scroll: bool = True) -> TargetGeometry:
        """Read the target box now and convert it to viewport/screen coordinates.

        Raises :class:`TargetNotVisible`, :class:`TargetOutsideViewport` or
        :class:`TargetOccluded` when clicking the centre would be unsafe.
        """
        if scroll:
            try:
                target.scroll_into_view_if_needed(timeout=self.timeout_ms)
            except PlaywrightError as error:
                raise TargetNotVisible(f"target could not be scrolled into view: {error}") from error

        box = self._settled_box(target)
        metrics = self.observe()
        if box is None:
            raise TargetNotVisible("target has no layout box (hidden or detached)")
        left, top, width, height = box
        if width < 1 or height < 1:
            raise TargetNotVisible(f"target box is degenerate ({width:.2f}x{height:.2f})")

        center = (left + width / 2.0, top + height / 2.0)
        visible_left, visible_top, visible_right, visible_bottom = metrics.visible_rect
        inside = (
            visible_left <= center[0] <= visible_right
            and visible_top <= center[1] <= visible_bottom
        )
        if not inside:
            raise TargetOutsideViewport(
                f"target centre {center} lies outside the visible viewport "
                f"{metrics.visible_rect}"
            )

        frame = self._frame_of(target)
        frame_offset = self._frame_offset(frame)
        hit = self._hit_test(target, frame_offset, center)
        if not hit["hits_target"]:
            raise TargetOccluded(
                f"target centre {center} is covered by {hit['topmost']!r} instead of {hit['target']!r}"
            )
        above = self._ancestor_hit(frame, center)
        if above is not None and not above["hits"]:
            raise TargetOccluded(
                f"the widget frame is covered by {above['topmost']!r} at {center}"
            )

        margins = (
            left - visible_left,
            top - visible_top,
            visible_right - (left + width),
            visible_bottom - (top + height),
        )
        return TargetGeometry(
            box=(round(left, 3), round(top, 3), round(width, 3), round(height, 3)),
            center=(round(center[0], 2), round(center[1], 2)),
            screen_center=self.to_screen(center, metrics),
            device_center=self.to_device(center, metrics),
            frame_offset=frame_offset,
            margins=tuple(round(value, 2) for value in margins),
            inside_viewport=inside,
            occluded=False,
            topmost=hit["topmost"],
            zoom=metrics.zoom,
            device_pixel_ratio=metrics.device_pixel_ratio,
            hit=hit,
        )

    # -- planning ----------------------------------------------------------

    def plan_movement(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        steps: int | None = None,
        duration_ms: float | None = None,
        bounds: tuple[float, float, float, float] | None = None,
    ) -> MovementPlan:
        """Build a curve of intermediate points whose last point is exactly end.

        The path is a quadratic Bezier with a random perpendicular control offset,
        sampled with smoothstep easing. Intermediate points are clamped to the
        viewport so the pointer never leaves the window; the final point is exact.
        """
        steps = self.move_steps if steps is None else int(steps)
        duration_ms = self.move_duration_ms if duration_ms is None else float(duration_ms)
        if not 1 <= steps <= MAX_MOVE_STEPS:
            raise ValueError(f"steps must be between 1 and {MAX_MOVE_STEPS}")
        if not 0 < duration_ms <= MAX_MOVE_DURATION_MS:
            raise ValueError(f"duration_ms must be between 0 and {MAX_MOVE_DURATION_MS}")
        if bounds is None:
            metrics = self.observe()
            bounds = (0.0, 0.0, metrics.inner_width, metrics.inner_height)

        rng = self._rng or Random()
        seed = rng.randrange(1 << 30) if self._rng is None else None
        distance = math.dist(start, end)
        control: tuple[float, float] | None = None
        if distance > 0 and self.curve_ratio > 0:
            offset = min(distance * self.curve_ratio, 180.0)
            sign = -1.0 if rng.random() < 0.5 else 1.0
            midpoint = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
            control = (
                midpoint[0] - ((end[1] - start[1]) / distance) * offset * sign,
                midpoint[1] + ((end[0] - start[0]) / distance) * offset * sign,
            )

        left, top, right, bottom = bounds
        points: list[tuple[float, float]] = []
        for index in range(1, steps + 1):
            t = index / steps
            eased = t * t * (3.0 - 2.0 * t)
            x, y = _bezier(start, control, end, eased)
            if self.jitter and 0 < index < steps:
                wobble = self.jitter * min(distance, 240.0) * 0.25 * (1.0 - eased)
                x += rng.uniform(-wobble, wobble)
                y += rng.uniform(-wobble, wobble)
            if index < steps:
                x = min(max(x, left), max(left, right - 1.0))
                y = min(max(y, top), max(top, bottom - 1.0))
            points.append((round(x, 2), round(y, 2)))
        points[-1] = (round(end[0], 2), round(end[1], 2))

        path_length = sum(
            math.dist(first, second) for first, second in zip([start, *points], points)
        )
        return MovementPlan(
            start=(round(start[0], 2), round(start[1], 2)),
            end=points[-1],
            points=tuple(points),
            duration_ms=duration_ms,
            distance=distance,
            path_length=path_length,
            control=tuple(round(value, 2) for value in control) if control else None,
            seed=seed,
        )

    # -- interaction -------------------------------------------------------

    def move(self, plan: MovementPlan) -> float:
        """Dispatch every planned point, pacing the whole path to plan.duration_ms."""
        started = time.perf_counter()
        budget = plan.duration_ms / 1000.0
        total = len(plan.points)
        for index, (x, y) in enumerate(plan.points, 1):
            self.page.mouse.move(x, y)
            remaining = started + budget * (index / total) - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
        if total > 1:
            # Let the final pointermove be delivered before the button goes down.
            time.sleep(0.012)
        self._pointer = plan.end
        return round((time.perf_counter() - started) * 1000.0, 2)

    def click_element(
        self,
        target: Locator,
        *,
        expected_state: str | None = None,
        state_reader: Callable[[Locator], str] | None = None,
        start_point: tuple[float, float] | None = None,
    ) -> PointerObservation:
        """Move to the target and click, returning the verified observation.

        Safe failures (target hidden, covered or off-screen) are reported in the
        returned record instead of being raised, so a test matrix keeps running.
        """
        reader = state_reader or read_state
        started = time.perf_counter()
        observation = PointerObservation()
        try:
            observation.target = describe_element(target)
            observation.viewport = self.observe().as_dict()
            observation.before_state = reader(target)
        except PlaywrightError as error:
            observation.failure = f"{type(error).__name__}: {error}"
            observation.latency_ms = _elapsed(started)
            return observation

        expected = expected_state if expected_state is not None else toggle_state(observation.before_state)
        observation.expected_state = expected

        try:
            geometry = self.resolve(target)
        except PointerError as error:
            observation.failure = f"{type(error).__name__}: {error}"
            observation.latency_ms = _elapsed(started)
            return observation

        observation.geometry = geometry.as_dict()
        observation.viewport = self.observe().as_dict()
        frame = self._frame_of(target)
        frame_offset = geometry.frame_offset
        start = start_point or self._pointer or (0.0, 0.0)
        probe_armed = self._arm_probe(frame)

        move_ms = 0.0
        click_ms = 0.0
        try:
            for attempts in range(1, MAX_CLICK_POINTS + 1):
                origin = start if attempts == 1 else (self._pointer or start)
                plan = self.plan_movement(origin, geometry.center)
                observation.plan = plan.as_dict()
                move_ms += self.move(plan)

                # The box may have moved while the pointer travelled; re-read it.
                try:
                    current = self.resolve(target, scroll=False)
                except PointerError as error:
                    observation.failure = f"{type(error).__name__}: {error}"
                    observation.latency_ms = _elapsed(started)
                    return observation

                observation.attempts = attempts
                if math.dist(current.center, geometry.center) > self.tolerance_px:
                    geometry = current
                    observation.geometry = geometry.as_dict()
                    continue

                observation.geometry = current.as_dict()
                observation.click_point = current.center
                observation.screen_point = current.screen_center
                observation.device_point = current.device_center
                observation.hit_test = current.hit
                break
            else:
                observation.failure = "the target kept moving while the pointer approached"
                observation.latency_ms = _elapsed(started)
                return observation

            click_started = time.perf_counter()
            self.page.mouse.down()
            if self.click_hold_ms:
                time.sleep(self.click_hold_ms / 1000.0)
            self.page.mouse.up()
            click_ms = round((time.perf_counter() - click_started) * 1000.0, 2)
            self._pointer = observation.click_point

            observation.probe = self._read_probe(frame)
            probe_ok, probe_reason = self._check_probe(
                observation.probe, observation.click_point, frame_offset
            )

            verify_started = time.perf_counter()
            after, changed = self._await_state(target, reader, expected)
            observation.after_state = after
            observation.changed = changed
            observation.verify_ms = round((time.perf_counter() - verify_started) * 1000.0, 2)

            problems: list[str] = []
            if expected is not None and not changed:
                problems.append(
                    f"state did not become {expected!r} within {self.verify_timeout_ms:.0f} ms "
                    f"(still {after!r})"
                )
            if not probe_ok:
                problems.append(probe_reason)
            if problems:
                observation.failure = "; ".join(problems)
            observation.verified = not problems
        except PlaywrightError as error:
            observation.failure = f"{type(error).__name__}: {error}"
        finally:
            if probe_armed:
                try:
                    self._read_probe(frame)
                except PlaywrightError:
                    pass
            observation.move_ms = round(move_ms, 2)
            observation.click_ms = click_ms
            observation.latency_ms = _elapsed(started)
        return observation

    # -- internals ---------------------------------------------------------

    def _settled_box(self, target: Locator) -> tuple[float, float, float, float] | None:
        """Wait until two consecutive boxes agree, so we never aim at a moving box."""
        previous: dict | None = None
        for attempt in range(self.settle_attempts):
            try:
                box = target.bounding_box(timeout=self.timeout_ms)
            except PlaywrightError:
                return None
            if box is None:
                return None
            if previous is not None and all(
                abs(box[key] - previous[key]) <= DEFAULT_BOX_TOLERANCE_PX
                for key in ("x", "y", "width", "height")
            ):
                return box["x"], box["y"], box["width"], box["height"]
            previous = box
            if attempt + 1 < self.settle_attempts:
                self.page.wait_for_timeout(self.settle_interval_ms)
        return (previous["x"], previous["y"], previous["width"], previous["height"])

    def _frame_of(self, target: Locator) -> Frame:
        """The frame that owns the locator; frame_locator targets live in a child frame."""
        frame = getattr(target, "_frame", None)
        if isinstance(frame, Frame):
            return frame
        handle = target.element_handle(timeout=self.timeout_ms)
        if handle is None:
            raise TargetNotVisible("target element disappeared while resolving its frame")
        return handle.owner_frame() or self.page.main_frame

    def _frame_offset(self, frame: Frame) -> tuple[float, float]:
        """Sum every enclosing iframe box so frame-local points become viewport points."""
        offset_x = offset_y = 0.0
        current: Frame | None = frame
        while current is not None and current.parent_frame is not None:
            try:
                box = current.frame_element().bounding_box()
            except PlaywrightError as error:
                raise TargetNotVisible(f"iframe of the target is not measurable: {error}") from error
            if box is None:
                raise TargetNotVisible("iframe of the target has no layout box")
            offset_x += box["x"]
            offset_y += box["y"]
            current = current.parent_frame
        return (round(offset_x, 3), round(offset_y, 3))

    def _ancestor_hit(self, frame: Frame, point: tuple[float, float]) -> dict | None:
        """Check the outermost iframe is the topmost element at the point.

        A hit test inside the widget frame cannot see overlays painted by the parent
        document (the realistic occlusion case), so the top frame is checked too.
        """
        outer = frame
        while outer.parent_frame is not None and outer.parent_frame.parent_frame is not None:
            outer = outer.parent_frame
        if outer.parent_frame is None:
            return None
        element = outer.frame_element()
        return _json_safe(element.evaluate(TOP_HIT_JS, [point[0], point[1]]))

    def _hit_test(self, target: Locator, offset: tuple[float, float],
                  point: tuple[float, float]) -> dict:
        """Ask the page what is actually painted at the intended point."""
        local = [round(point[0] - offset[0], 3), round(point[1] - offset[1], 3)]
        try:
            return _json_safe(target.evaluate(HITTEST_JS, local))
        except PlaywrightError as error:
            raise TargetNotVisible(f"hit test failed: {error}") from error

    def _arm_probe(self, frame: Frame) -> bool:
        try:
            frame.evaluate(PROBE_ARM_JS)
            return True
        except PlaywrightError:
            return False

    def _read_probe(self, frame: Frame) -> dict | None:
        try:
            probe = frame.evaluate(PROBE_READ_JS)
        except PlaywrightError:
            return None
        return _json_safe(probe) if probe else None

    def _check_probe(self, probe: dict | None, point: tuple[float, float] | None,
                     offset: tuple[float, float]) -> tuple[bool, str]:
        """Confirm the page received the click where we aimed, not merely nearby."""
        if probe is None or point is None:
            return True, ""
        intended = (point[0] - offset[0], point[1] - offset[1])
        delta = math.dist((probe["x"], probe["y"]), intended)
        if delta > self.tolerance_px:
            return False, (
                f"pointerdown arrived at {probe['x']:.2f},{probe['y']:.2f} but the target "
                f"centre is {intended[0]:.2f},{intended[1]:.2f} ({delta:.2f} px off)"
            )
        return True, ""

    def _await_state(self, target: Locator, reader: Callable[[Locator], str],
                     expected: str | None) -> tuple[str | None, bool]:
        if expected is None:
            try:
                return reader(target), False
            except PlaywrightError:
                return None, False
        deadline = time.perf_counter() + self.verify_timeout_ms / 1000.0
        state: str | None = None
        while True:
            try:
                state = reader(target)
            except PlaywrightError:
                state = None
            if state == expected:
                return state, True
            if time.perf_counter() >= deadline:
                return state, False
            time.sleep(0.02)


def _bezier(start: tuple[float, float], control: tuple[float, float] | None,
            end: tuple[float, float], t: float) -> tuple[float, float]:
    if control is None:
        return (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t)
    inverse = 1.0 - t
    return (
        inverse * inverse * start[0] + 2 * inverse * t * control[0] + t * t * end[0],
        inverse * inverse * start[1] + 2 * inverse * t * control[1] + t * t * end[1],
    )


def _elapsed(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 2)


def append_observation(path: Path, record: dict) -> None:
    """Append one record as JSONL, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_safe(record), ensure_ascii=False) + "\n")


def prepare_artifact_dir(root: Path, slug: str) -> Path:
    """Create the existing runs/<slug>/<timestamp>/ layout and return the run dir."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    directory = Path(root) / slug / stamp
    suffix = 0
    while directory.exists():
        suffix += 1
        directory = Path(root) / slug / f"{stamp}-{suffix}"
    directory.mkdir(parents=True)
    return directory


def summarize(observations: Sequence[dict]) -> dict:
    """Aggregate a run: pass rate plus latency and movement statistics."""
    total = len(observations)
    passed = sum(1 for record in observations if record.get("passed", record.get("verified")))
    latencies = [record["latency_ms"] for record in observations
                 if record.get("latency_ms") is not None]
    moves = [record["move_ms"] for record in observations if record.get("move_ms")]
    steps = [record["plan"]["steps"] for record in observations if record.get("plan")]
    return {
        "interactions": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "max_latency_ms": round(max(latencies), 2) if latencies else None,
        "mean_move_ms": round(sum(moves) / len(moves), 2) if moves else None,
        "mean_steps": round(sum(steps) / len(steps), 2) if steps else None,
        "failures": [
            {"target": record.get("target"), "failure": record.get("failure"),
             "viewport": record.get("viewport")}
            for record in observations if not record.get("verified")
        ],
    }
