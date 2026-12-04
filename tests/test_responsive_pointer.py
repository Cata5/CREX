r"""Exercise the pointer controller against the local mock checkbox.

Run every scenario (headless Chromium, all required resolutions):

    .venv\Scripts\python.exe tests\test_responsive_pointer.py

Add --headed to watch the pointer travel, or --filter zoom to run a subset.
Exits non-zero when any interaction is unverified or an assertion fails.

The browser, DOM, accessibility and state access all come from the project
layers described in browser/pointer_controller.py; this file only supplies the
fixture server, the scenario matrix and the assertions.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
from random import Random
import sys
from threading import Thread
from time import perf_counter
from urllib.parse import urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

browsers = ROOT / ".venv" / "ms-playwright"
if browsers.is_dir():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(browsers))

from playwright.sync_api import sync_playwright

from browser.pointer_controller import (
    PointerController,
    TargetOutsideViewport,
    append_observation,
    checkbox_target,
    prepare_artifact_dir,
    summarize,
)


FIXTURE = Path(__file__).with_name("mock_checkbox.html")
ARTIFACT_ROOT = ROOT / "runs"
SLUG = "responsive_pointer"
WIDGET_SELECTOR = "iframe[name=mock-widget]"
WIDGET_FRAME_NAME = "mock-widget"
TIMEOUT_MS = 10000

# The five resolutions called out by the brief, plus a few extra shapes.
RESOLUTIONS = [(1280, 720), (1366, 768), (1920, 1080), (2560, 1440), (1024, 768)]
EXTRA_VIEWPORTS = [(800, 600), (1440, 900), (1680, 1050)]
ZOOM_LEVELS = [1.0, 1.25, 1.5, 1.75]
DEVICE_SCALE_FACTORS = [1.0, 1.25, 2.0, 3.0]
POSITIONS = ["center", "top-left", "top-right", "bottom-right", "custom"]


class FixtureHandler(BaseHTTPRequestHandler):
    """Serve the single mock document; the widget loads itself with ?embed=1."""

    def do_GET(self) -> None:
        if urlsplit(self.path).path not in ("/", "/mock_checkbox.html"):
            self.send_error(404)
            return
        body = FIXTURE.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        pass


def _slug(text: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "-" for char in text)


class PointerSuite:
    """Scenario matrix over one shared Chromium instance."""

    def __init__(self, browser, *, base_url: str, artifact_dir: Path, headed: bool = False) -> None:
        self.browser = browser
        self.base_url = base_url
        self.artifact_dir = artifact_dir
        self.log_path = artifact_dir / "observations.jsonl"
        self.records: list[dict] = []
        self.failures: list[dict] = []
        self.headed = headed
        self.started = perf_counter()

    # -- fixture plumbing --------------------------------------------------

    def url(self, position: str = "center", params: dict | None = None) -> str:
        query = {"position": position, **(params or {})}
        return "%s/?%s" % (self.base_url, urlencode(query))

    def context(self, width: int, height: int, *, device_scale_factor: float = 1.0):
        return self.browser.new_context(
            viewport={"width": width, "height": height},
            device_scale_factor=device_scale_factor,
            accept_downloads=False,
            service_workers="block",
        )

    def wait_ready(self, page) -> None:
        frame = None
        for _ in range(200):
            frame = page.frame(name=WIDGET_FRAME_NAME)
            if frame is not None:
                break
            page.wait_for_timeout(50)
        if frame is None:
            raise AssertionError("the mock widget iframe did not load")
        frame.locator("#mock-checkbox").wait_for(state="visible", timeout=TIMEOUT_MS)
        page.wait_for_function("() => window.__agentpassMock !== undefined", timeout=TIMEOUT_MS)

    def goto(self, page, *, position: str = "center", params: dict | None = None) -> None:
        page.goto(self.url(position, params), wait_until="domcontentloaded")
        self.wait_ready(page)

    def open(self, context, *, position: str = "center", params: dict | None = None):
        page = context.new_page()
        page.set_default_timeout(TIMEOUT_MS)
        self.goto(page, position=position, params=params)
        return page

    def target(self, page):
        return checkbox_target(page.frame_locator(WIDGET_SELECTOR))

    def controller(self, page, *, seed: int = 7, **kwargs) -> PointerController:
        return PointerController(page, rng=Random(seed), **kwargs)

    # -- observations ------------------------------------------------------

    def interact(self, page, *, scenario: str, label: str,
                 expected_state: str = "true",
                 controller: PointerController | None = None) -> dict:
        controller = controller or self.controller(page)
        started = perf_counter()
        result = controller.click_element(self.target(page), expected_state=expected_state)
        record = result.as_dict()
        record.update({
            "scenario": scenario,
            "label": label,
            "duration_ms": round((perf_counter() - started) * 1000.0, 2),
        })
        return record

    def check(self, record: dict, *, width: int, height: int,
              expect_verified: bool = True) -> list[str]:
        """Assert one observation: coordinates, motion, timing and state."""
        problems: list[str] = []
        point = record.get("click_point")
        geometry = record.get("geometry") or {}
        box = geometry.get("box")
        plan = record.get("plan") or {}
        viewport = record.get("viewport") or {}
        probe = record.get("probe")
        hit = geometry.get("hit") or {}

        if expect_verified and not record.get("verified"):
            problems.append("interaction not verified: %s" % record.get("failure"))
        if not expect_verified and record.get("verified"):
            problems.append("the interaction was expected to fail but was verified")

        if expect_verified:
            if box is None or point is None:
                problems.append("no target geometry or click point recorded")
            else:
                center_x = box[0] + box[2] / 2.0
                center_y = box[1] + box[3] / 2.0
                if abs(center_x - point[0]) > 0.51 or abs(center_y - point[1]) > 0.51:
                    problems.append("click point %s is not the box centre (%.2f, %.2f)"
                                    % (point, center_x, center_y))
                if not (0 <= point[0] <= width and 0 <= point[1] <= height):
                    problems.append("click point %s is outside %sx%s" % (point, width, height))
                if not box[2] > 0 or not box[3] > 0:
                    problems.append("degenerate target box %s" % (box,))

            if plan.get("steps", 0) < 8:
                problems.append("pointer used only %s steps" % plan.get("steps"))
            if plan.get("max_step_distance", 0) > 90:
                problems.append("largest jump between pointer samples is %s px"
                                % plan.get("max_step_distance"))
            if plan.get("path_length", 0) + 0.01 < plan.get("distance", 0):
                problems.append("pointer path is shorter than the straight line, so it teleported")
            if not record.get("move_ms") or record["move_ms"] <= 0:
                problems.append("no pointer movement time recorded")
            if record.get("latency_ms") is None:
                problems.append("no interaction latency recorded")

            if probe is None:
                problems.append("the page did not confirm the pointerdown")
            else:
                if probe.get("target") != "mock-checkbox":
                    problems.append("pointerdown landed on %r" % (probe.get("target"),))
                offset = geometry.get("frame_offset") or (0.0, 0.0)
                intended = (point[0] - offset[0], point[1] - offset[1])
                delta = math.dist((probe["x"], probe["y"]), intended)
                if delta > 1.5:
                    problems.append("pointerdown arrived %.2f px away from the target centre" % delta)

            if hit and not hit.get("hits_target"):
                problems.append("hit test did not land on the target (topmost %r)"
                                % (hit.get("topmost"),))
            if record.get("before_state") == record.get("after_state"):
                problems.append("the state did not change")
            if record.get("after_state") != record.get("expected_state"):
                problems.append("state is %r, expected %r"
                                % (record.get("after_state"), record.get("expected_state")))
            if viewport.get("inner_width") != width or viewport.get("inner_height") != height:
                problems.append("viewport recorded as %sx%s, expected %sx%s"
                                % (viewport.get("inner_width"), viewport.get("inner_height"),
                                   width, height))

            screen = record.get("screen_point")
            if screen is not None and point is not None:
                zoom = viewport.get("zoom") or 1.0
                expected_screen = (viewport.get("screen_x", 0.0) + point[0] / zoom,
                                   viewport.get("screen_y", 0.0) + point[1] / zoom)
                if math.dist(screen, expected_screen) > 0.05:
                    problems.append("screen point %s does not match %s"
                                    % (screen, expected_screen))
            device = record.get("device_point")
            if device is not None and point is not None:
                dpr = viewport.get("device_pixel_ratio") or 1.0
                if math.dist(device, (point[0] * dpr, point[1] * dpr)) > 0.05:
                    problems.append("device point %s does not match dpr %s" % (device, dpr))
        return problems

    def finish(self, record: dict, problems: list[str], page=None) -> None:
        record["passed"] = not problems
        if problems:
            record["verified"] = False
            record["failures"] = problems
            self.failures.append({
                "scenario": record.get("scenario"),
                "label": record.get("label"),
                "problems": problems,
            })
            if page is not None:
                name = _slug("%s-%s" % (record.get("scenario"), record.get("label"))) + ".png"
                try:
                    page.screenshot(path=self.artifact_dir / name, full_page=False)
                except Exception:
                    pass
                record["screenshot"] = name
        self.records.append(record)
        append_observation(self.log_path, record)
        mark = "ok  " if record.get("passed") else "FAIL"
        latency = record.get("latency_ms")
        line = "  [%s] %-22s %-24s" % (mark, record.get("scenario"), record.get("label"))
        if latency is not None:
            line += " %8.1f ms" % latency
        print(line)
    # -- scenarios ---------------------------------------------------------

    def run(self, filter_text: str | None = None) -> None:
        scenarios = [
            ("resolution", self.scenario_resolutions),
            ("extra_viewports", self.scenario_extra_viewports),
            ("widget_position", self.scenario_positions),
            ("browser_zoom", self.scenario_browser_zoom),
            ("device_scale", self.scenario_device_scale),
            ("window_resize", self.scenario_resize),
            ("scrolling", self.scenario_scrolling),
            ("scaled_widget", self.scenario_scaled_widget),
            ("browser_motion", self.scenario_browser_motion),
            ("failure", self.scenario_failure_reporting),
            ("path_planning", self.scenario_path_planning),
        ]
        for name, function in scenarios:
            if filter_text and filter_text not in name:
                continue
            print("")
            print("[%s]" % name)
            function()

    def scenario_resolutions(self) -> None:
        """The five required resolutions, each in a fresh context."""
        for width, height in RESOLUTIONS:
            context = self.context(width, height)
            try:
                page = self.open(context)
                record = self.interact(page, scenario="resolution",
                                       label="%dx%d" % (width, height))
                problems = self.check(record, width=width, height=height)
                self.finish(record, problems, page)
            finally:
                context.close()

    def scenario_extra_viewports(self) -> None:
        """Uncommon shapes, including one smaller than the widget card."""
        for width, height in EXTRA_VIEWPORTS:
            context = self.context(width, height)
            try:
                page = self.open(context)
                record = self.interact(page, scenario="extra_viewports",
                                       label="%dx%d" % (width, height))
                problems = self.check(record, width=width, height=height)
                self.finish(record, problems, page)
            finally:
                context.close()

    def scenario_positions(self) -> None:
        """The widget is placed in five different spots; coordinates must follow."""
        width, height = 1280, 720
        context = self.context(width, height)
        try:
            page = self.open(context)
            centers: dict[str, tuple[float, float]] = {}
            for position in POSITIONS:
                params = {"x": "700", "y": "520"} if position == "custom" else None
                self.goto(page, position=position, params=params)
                record = self.interact(page, scenario="widget_position", label=position)
                problems = self.check(record, width=width, height=height)
                if record.get("click_point"):
                    centers[position] = tuple(round(value, 1) for value in record["click_point"])
                self.finish(record, problems, page)

            distinct = len(set(centers.values()))
            if distinct < len(POSITIONS) - 1:
                message = "only %s distinct centres across %s positions: %s" % (
                    distinct, len(POSITIONS), sorted(centers.items()))
                print("  [FAIL] positions are not re-resolved from the page geometry")
                self.failures.append({"scenario": "widget_position", "label": "distinctness",
                                      "problems": [message]})
        finally:
            context.close()

    def scenario_browser_zoom(self) -> None:
        """Page zoom changes the visual viewport; the click must still land.

        Chromium clamps CDP page scale to at least 1, so zoom-out cannot be
        emulated here; the zoom-in range covers the interesting coordinate
        remapping (client CSS px -> visual viewport -> screen px).
        """
        width, height = 1600, 900
        context = self.context(width, height)
        try:
            page = self.open(context)
            cdp = context.new_cdp_session(page)
            for zoom in ZOOM_LEVELS:
                self.goto(page)
                cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": zoom})
                page.wait_for_timeout(120)
                record = self.interact(page, scenario="browser_zoom",
                                       label="zoom-%.2f" % zoom)
                problems = self.check(record, width=width, height=height)
                observed_zoom = record["viewport"].get("zoom")
                if observed_zoom is None or abs(observed_zoom - zoom) > 0.01:
                    problems.append("visual viewport zoom is %s, expected %s"
                                    % (observed_zoom, zoom))
                self.finish(record, problems, page)
            cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": 1.0})
        finally:
            context.close()

    def scenario_device_scale(self) -> None:
        """Device scale factor changes device pixels, never CSS click points."""
        width, height = 1280, 720
        for factor in DEVICE_SCALE_FACTORS:
            context = self.context(width, height, device_scale_factor=factor)
            try:
                page = self.open(context)
                record = self.interact(page, scenario="device_scale",
                                       label="dsf-%.2f" % factor)
                problems = self.check(record, width=width, height=height)
                recorded = record["viewport"].get("device_pixel_ratio")
                if recorded is None or abs(recorded - factor) > 0.01:
                    problems.append("device pixel ratio is %s, expected %s"
                                    % (recorded, factor))
                self.finish(record, problems, page)
            finally:
                context.close()

    def scenario_resize(self) -> None:
        """Resize mid-session; the controller must re-read, not reuse, the box."""
        context = self.context(1280, 720)
        try:
            page = self.open(context)
            controller = self.controller(page)
            centers: list[tuple[float, float] | None] = []
            for index, (width, height) in enumerate([(1280, 720), (2560, 1440), (1024, 768)]):
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_timeout(150)
                expected = "true" if index % 2 == 0 else "false"
                record = self.interact(page, scenario="window_resize",
                                       label="%dx%d" % (width, height),
                                       expected_state=expected, controller=controller)
                problems = self.check(record, width=width, height=height)
                point = record.get("click_point")
                centers.append(tuple(point) if point else None)
                self.finish(record, problems, page)
            if len(set(centers)) != len(centers):
                self.failures.append({"scenario": "window_resize", "label": "centres",
                                      "problems": ["the widget centre did not follow the resize: %s"
                                                   % (centers,)]})
                print("  [FAIL] widget centre did not follow the resize")
        finally:
            context.close()

    def scenario_scrolling(self) -> None:
        """A widget below the fold, then a manual scroll before the second click."""
        width, height = 1280, 720
        context = self.context(width, height)
        try:
            page = self.open(context, params={"pad": "1400"})
            controller = self.controller(page)
            target = self.target(page)
            problems: list[str] = []
            try:
                controller.resolve(target, scroll=False)
            except TargetOutsideViewport:
                pass
            else:
                problems.append("the widget below the fold resolved without scrolling")

            record = self.interact(page, scenario="scrolling", label="scroll-into-view")
            problems += self.check(record, width=width, height=height)
            scroll_y = record["viewport"].get("scroll_y")
            if not scroll_y or scroll_y <= 0:
                problems.append("the page did not scroll (scroll_y=%s)" % (scroll_y,))
            document_y = record["geometry"]["box"][1] + (scroll_y or 0.0)
            self.finish(record, problems, page)

            page.evaluate("window.scrollBy(0, 220)")
            page.wait_for_timeout(100)
            record = self.interact(page, scenario="scrolling", label="after-manual-scroll",
                                   expected_state="false", controller=controller)
            problems = self.check(record, width=width, height=height)
            new_document_y = record["geometry"]["box"][1] + record["viewport"].get("scroll_y", 0.0)
            if abs(new_document_y - document_y) > 2.0:
                problems.append("the widget document position moved by %.2f px during a scroll"
                                % (new_document_y - document_y))
            self.finish(record, problems, page)
        finally:
            context.close()

    def scenario_scaled_widget(self) -> None:
        """A CSS-scaled widget: the checkbox is no longer 28 px wide."""
        width, height = 1280, 720
        context = self.context(width, height)
        try:
            page = self.open(context, params={"widget-scale": "1.6"})
            record = self.interact(page, scenario="scaled_widget", label="scale-1.6")
            problems = self.check(record, width=width, height=height)
            box = (record.get("geometry") or {}).get("box")
            if box is not None and abs(box[2] - 44.8) > 1.0:
                problems.append("scaled checkbox width is %.2f, expected about 44.8" % box[2])
            self.finish(record, problems, page)
        finally:
            context.close()

    def scenario_browser_motion(self) -> None:
        """Trust the page, not the plan: it must have seen many small moves."""
        width, height = 1280, 720
        context = self.context(width, height)
        try:
            page = self.open(context)
            record = self.interact(page, scenario="browser_motion", label="page-sampled")
            problems = self.check(record, width=width, height=height)
            data = page.evaluate("""() => ({
                moves: window.__agentpassMock.moves,
                samples: window.__agentpassMock.samples,
                down: window.__agentpassMock.pointerdowns,
                state: window.__agentpassMock.widgetState,
                clicks: window.__agentpassMock.clicks,
            })""")
            moves = data.get("moves") or 0
            samples = data.get("samples") or []
            if moves < 10:
                problems.append("the page only saw %s pointermove events" % moves)
            if len(samples) < 10:
                problems.append("only %s pointer samples were captured" % len(samples))
            worst = 0.0
            for first, second in zip(samples, samples[1:]):
                worst = max(worst, math.dist((first["x"], first["y"]),
                                             (second["x"], second["y"])))
            if worst > 150:
                problems.append("the page saw a %.1f px pointer jump" % worst)
            if data.get("state") != "checked":
                problems.append("the page did not observe the checked state")
            if data.get("clicks") != 1:
                problems.append("the widget toggled %s times, expected exactly once"
                                % (data.get("clicks"),))
            down = data.get("down") or []
            if not down:
                problems.append("the page saw no pointerdown")
            elif down[-1].get("target") != "mock-checkbox":
                problems.append("the page saw pointerdown on %r" % (down[-1].get("target"),))
            self.finish(record, problems, page)
        finally:
            context.close()

    def scenario_failure_reporting(self) -> None:
        """Occlusion and off-screen widgets must fail loudly, not silently."""
        width, height = 1280, 720
        context = self.context(width, height)
        try:
            page = self.open(context, params={"occluded": "1"})
            record = self.interact(page, scenario="failure", label="occluded-overlay")
            problems = self.check(record, width=width, height=height, expect_verified=False)
            failure = record.get("failure") or ""
            if "TargetOccluded" not in failure:
                problems.append("occlusion was not classified as TargetOccluded: %s" % failure)
            state = page.evaluate("() => window.__agentpassMock.widgetState")
            if state != "false":
                problems.append("the widget changed state to %r despite the overlay" % (state,))
            self.finish(record, problems, page)

            self.goto(page, position="offscreen")
            record = self.interact(page, scenario="failure", label="offscreen-widget")
            problems = self.check(record, width=width, height=height, expect_verified=False)
            failure = record.get("failure") or ""
            if "TargetOutsideViewport" not in failure:
                problems.append("off-screen widget was not classified as TargetOutsideViewport: %s"
                                % failure)
            state = page.evaluate("() => window.__agentpassMock.widgetState")
            if state != "false":
                problems.append("the off-screen widget changed state to %r" % (state,))
            self.finish(record, problems, page)
        finally:
            context.close()

    def scenario_path_planning(self) -> None:
        """Planning invariants: curve, endpoint, bounds and honest limits."""
        width, height = 1280, 720
        context = self.context(width, height)
        try:
            page = self.open(context)
            controller = self.controller(page)
            start, end = (40.0, 680.0), (1180.0, 40.0)
            plan = controller.plan_movement(start, end, steps=32, duration_ms=300)
            problems: list[str] = []
            if len(plan.points) != 32:
                problems.append("planned %s points, expected 32" % len(plan.points))
            if plan.points[-1] != (round(end[0], 2), round(end[1], 2)):
                problems.append("the last point is %s, not the exact target %s"
                                % (plan.points[-1], end))
            if plan.max_step_distance > 90:
                problems.append("a single step covers %.1f px" % plan.max_step_distance)
            if plan.path_length + 0.01 < plan.distance:
                problems.append("the path is shorter than the straight line")
            for x, y in plan.points:
                if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
                    problems.append("planned point (%s, %s) leaves the viewport" % (x, y))
                    break
            if math.dist(start, plan.points[0]) >= plan.distance:
                problems.append("the first step jumps the whole distance")
            if plan.control is None:
                problems.append("the path is a straight line, not a curve")
            else:
                control_distance = abs(
                    (end[1] - start[1]) * plan.control[0]
                    - (end[0] - start[0]) * plan.control[1]
                    + end[0] * start[1] - end[1] * start[0]
                ) / max(plan.distance, 1.0)
                if control_distance < 4.0:
                    problems.append("the curve control point sits on the straight line")
            for kwargs in ({"steps": 0}, {"steps": 9999}, {"duration_ms": 0},
                           {"duration_ms": 99999}):
                try:
                    controller.plan_movement(start, end, **kwargs)
                except ValueError:
                    continue
                problems.append("invalid movement settings were accepted: %s" % (kwargs,))
            other = controller.plan_movement((900.0, 120.0), (120.0, 640.0), steps=18)
            if other.points == plan.points:
                problems.append("different start and end points produced the same path")

            record = {
                "scenario": "path_planning",
                "label": "curve-and-limits",
                "verified": not problems,
                "plan": plan.as_dict(),
                "viewport": controller.observe().as_dict(),
            }
            self.finish(record, problems)
        finally:
            context.close()
    # -- reporting ---------------------------------------------------------

    def scenario_stats(self) -> list[dict]:
        stats: dict[str, dict] = {}
        for record in self.records:
            name = record.get("scenario") or "unknown"
            bucket = stats.setdefault(name, {"scenario": name, "total": 0, "passed": 0,
                                             "latencies": []})
            bucket["total"] += 1
            if record.get("passed", record.get("verified")):
                bucket["passed"] += 1
            if isinstance(record.get("latency_ms"), (int, float)):
                bucket["latencies"].append(record["latency_ms"])
        output = []
        for bucket in stats.values():
            latencies = bucket.pop("latencies")
            bucket["mean_latency_ms"] = (round(sum(latencies) / len(latencies), 2)
                                         if latencies else None)
            output.append(bucket)
        return output

    def summary(self) -> dict:
        interactions = [record for record in self.records
                        if isinstance(record.get("latency_ms"), (int, float))]
        aggregate = summarize(interactions)
        payload = {
            "suite": "responsive_pointer",
            "fixture": str(FIXTURE.relative_to(ROOT)),
            "headless": not self.headed,
            "resolutions": ["%dx%d" % (width, height) for width, height in RESOLUTIONS],
            "extra_viewports": ["%dx%d" % (width, height) for width, height in EXTRA_VIEWPORTS],
            "zoom_levels": ZOOM_LEVELS,
            "device_scale_factors": DEVICE_SCALE_FACTORS,
            "scenarios": self.scenario_stats(),
            "aggregate": aggregate,
            "failures": self.failures,
            "observations": str(self.log_path.relative_to(ROOT)),
            "duration_ms": round((perf_counter() - self.started) * 1000.0, 1),
        }
        (self.artifact_dir / "summary.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--headed", action="store_true",
                        help="watch the pointer travel (slower)")
    parser.add_argument("--filter", default=None,
                        help="only run scenarios whose name contains this text")
    args = parser.parse_args(argv)

    if not FIXTURE.is_file():
        print("missing fixture: %s" % FIXTURE)
        return 2

    artifact_dir = prepare_artifact_dir(ARTIFACT_ROOT, SLUG)
    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[0], server.server_address[1]
    base_url = "http://%s:%d" % (host, port)
    print("fixture : %s" % FIXTURE)
    print("serving : %s" % base_url)
    print("artifacts: %s" % artifact_dir)

    payload: dict | None = None
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=not args.headed,
                slow_mo=60 if args.headed else 0,
            )
            try:
                suite = PointerSuite(browser, base_url=base_url,
                                     artifact_dir=artifact_dir, headed=args.headed)
                suite.run(filter_text=args.filter)
                payload = suite.summary()
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    if payload is None:
        return 2
    aggregate = payload["aggregate"]
    print("")
    print("interactions : %s passed / %s total"
          % (aggregate.get("passed"), aggregate.get("interactions")))
    print("mean latency : %s ms" % aggregate.get("mean_latency_ms"))
    print("mean move    : %s ms (%s steps)"
          % (aggregate.get("mean_move_ms"), aggregate.get("mean_steps")))
    print("tour time    : %.1f s" % (payload["duration_ms"] / 1000.0))
    if payload["failures"]:
        print("")
        print("FAILURES")
        for failure in payload["failures"]:
            print("  - %s / %s" % (failure["scenario"], failure["label"]))
            for problem in failure["problems"]:
                print("      %s" % problem)
        print("")
        print("summary: %s" % (artifact_dir / "summary.json"))
        return 1
    print("")
    print("summary: %s" % (artifact_dir / "summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
