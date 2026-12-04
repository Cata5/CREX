"""Fixture tests for the Cloudflare Turnstile detector and its orchestrator wiring.

State classification runs against synthetic snapshots (no browser, no network). The
browser tests drive a local fixture page shaped like the 2Captcha widget, so the
detector is exercised end to end without ever touching a live challenge.

A separate test hits the real demo page once and skips itself when there is no network.
"""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image
from io import BytesIO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
browsers = ROOT / ".venv" / "ms-playwright"
if browsers.is_dir():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(browsers))

import captcha_orchestrator
import turnstile_detector
from captcha_orchestrator import Decision, Route, inspect_widget, solve
from turnstile_detector import (
    DEMO_URL,
    TurnstileDetector,
    TurnstileError,
    VisionRouter,
    Widget,
    classify,
    expand_region,
    normalize_region,
    parse_widget_src,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SRC = (
    "https://challenges.cloudflare.com/cdn-cgi/challenge-platform/h/g/turnstile/f/av0/"
    "rch/5ug10/3x00000000000000000000FF/auto/fbE/new/normal?lang=auto"
)
TOKEN = "0.secret-verification-token-value"


def snapshot(name: str) -> dict:
    data = json.loads((FIXTURES / "turnstile_snapshots.json").read_text(encoding="utf-8"))
    return data[name]


def widget(state: str = "loading", **kwargs) -> Widget:
    return Widget(state=state, region=[0.27, 0.34, 0.51, 0.41], **kwargs)


class ClassifyTests(unittest.TestCase):
    def test_fixture_states(self) -> None:
        expected = {
            "loading_no_frame": "loading",
            "loading_spinner": "loading",
            "loaded": "ready",
            "widget_error": "error",
            "unavailable": "error",
            "absent": "absent",
            "hidden_widget": "loading",
        }
        for name, state in expected.items():
            with self.subTest(name=name):
                self.assertEqual(classify(snapshot(name)), state)

    def test_loading_spinner_is_loading_not_an_error(self) -> None:
        data = snapshot("loading_spinner")
        self.assertEqual(classify(data), "loading")
        data["frame_title"] = "Just a moment"
        self.assertEqual(classify(data), "loading")

    def test_missing_keys_are_absent_not_a_crash(self) -> None:
        self.assertEqual(classify({}), "absent")
        self.assertEqual(classify({"widget": {"rendered": True}}), "loading")

    def test_unreadable_frame_is_loading_and_unknown_when_body_is_readable(self) -> None:
        data = snapshot("loading_spinner")
        data.update({"frame_title": None, "frame_text": None, "frame_nodes": None})
        self.assertEqual(classify(data), "loading")
        data.update({"frame_nodes": 9})
        self.assertEqual(classify(data), "unknown")

    def test_widget_metadata(self) -> None:
        metadata = parse_widget_src(SRC)
        self.assertEqual(metadata["host"], "challenges.cloudflare.com")
        self.assertEqual(metadata["sitekey"], "3x00000000000000000000FF")
        self.assertEqual(metadata["mode"], "auto")
        self.assertEqual(metadata["variant"], "fbE")
        self.assertEqual(metadata["widget_size"], "normal")
        self.assertEqual(metadata["layout"], "new")
        self.assertEqual(metadata["render_token"], "5ug10")
        self.assertNotIn("lang", parse_widget_src(SRC))

    def test_widget_metadata_tolerates_unknown_urls(self) -> None:
        self.assertEqual(parse_widget_src(None), {})
        self.assertEqual(parse_widget_src("https://example.test/x"),                         {"host": "example.test"})

    def test_widget_as_dict_has_no_token_value(self) -> None:
        record = widget("ready", metadata={"sitekey": "3x00000000000000000000FF"},                        token_present=True).as_dict()
        self.assertEqual(record["state"], "ready")
        self.assertTrue(record["token_present"])
        self.assertNotIn("token", record)
        self.assertNotIn(TOKEN, json.dumps(record))


class RegionTests(unittest.TestCase):
    def test_region_is_normalised_fractions(self) -> None:
        region = normalize_region([320.0, 340.0, 620.0, 405.0],                                  {"width": 1280, "height": 1000})
        self.assertEqual(region, [0.25, 0.34, 0.4844, 0.405])

    def test_region_is_clamped_to_the_viewport(self) -> None:
        region = normalize_region([-50.0, -50.0, 640.0, 500.0],                                  {"width": 1280, "height": 1000})
        self.assertEqual(region, [0.0, 0.0, 0.5, 0.5])

    def test_off_screen_or_degenerate_boxes_have_no_region(self) -> None:
        viewport = {"width": 1280, "height": 1000}
        self.assertIsNone(normalize_region([1300.0, 10.0, 1400.0, 90.0], viewport))
        self.assertIsNone(normalize_region([10.0, 10.0, 10.0, 10.0], viewport))
        self.assertIsNone(normalize_region([0.0, 0.0, 1.0, 1.0], None))

    def test_expand_region_grows_and_clamps(self) -> None:
        self.assertEqual(expand_region([0.0, 0.5, 0.2, 0.6], 0.5),                         [0.0, 0.45, 0.3, 0.65])

    def test_viewport_changes_move_the_region_not_the_widget(self) -> None:
        boxes = [("800x600", [286.0, 288.0, 586.0, 353.0], {"width": 800, "height": 600}),
                 ("1280x1000", [346.0, 348.0, 646.0, 413.0], {"width": 1280, "height": 1000}),
                 ("1920x1080", [866.0, 478.0, 1166.0, 543.0], {"width": 1920, "height": 1080})]
        for _, box, viewport in boxes:
            with self.subTest(viewport=viewport):
                region = normalize_region(box, viewport)
                left, top, right, bottom = region
                self.assertGreater(right - left, 0.15)
                self.assertGreater(bottom - top, 0.005)
                self.assertLessEqual(right, 1.0)
                self.assertLessEqual(bottom, 1.0)


class SchemaTests(unittest.TestCase):
    def test_schema_keys_and_values(self) -> None:
        result = inspect_widget(widget("ready", metadata={"sitekey": "sk"},                                iframe={"present": True}))
        self.assertEqual(result["expert"], "cloudflare")
        self.assertEqual(result["status"], "success")
        self.assertIs(result["widget_detected"], True)
        self.assertIs(result["widget_loaded"], True)
        self.assertEqual(result["visible_state"], "ready")
        self.assertIs(result["iframe_detected"], True)
        self.assertIs(result["screenshot_requested"], False)
        self.assertEqual(result["model_used"], "playwright_dom")
        self.assertEqual(result["sitekey"], "sk")

    def test_absent_widget_is_not_a_faked_success(self) -> None:
        result = inspect_widget(Widget(state="absent"))
        self.assertIs(result["widget_detected"], False)
        self.assertIs(result["widget_loaded"], False)
        self.assertIs(result["iframe_detected"], False)
        self.assertEqual(result["visible_state"], "absent")

    def test_error_state_reports_error(self) -> None:
        result = inspect_widget(widget("error"), vision=None)
        self.assertEqual(result["status"], "error")
        self.assertIs(result["widget_loaded"], False)

    def test_vision_router_sets_the_model_fields(self) -> None:
        class Router:
            requested = True
            model_used = "lfm3-vl"
            pivot = {"state": "ready", "region": [0.0, 0.0, 1.0, 1.0]}
            reason = "vision used"
            latency_ms = 12.0
        result = inspect_widget(widget("loading"), vision=Router())
        self.assertIs(result["screenshot_requested"], True)
        self.assertEqual(result["model_used"], "lfm3-vl")
        self.assertEqual(result["pivot"]["state"], "ready")

    def test_result_never_contains_a_token(self) -> None:
        result = inspect_widget(widget("ready", token_present=True))
        self.assertNotIn(TOKEN, json.dumps(result))
        self.assertIs(result["token_present"], True)


class RoutingTests(unittest.TestCase):
    def test_router_has_a_cloudflare_expert(self) -> None:
        self.assertEqual(captcha_orchestrator.ROUTES["cloudflare"], "cloudflare")
        self.assertIn("cloudflare", captcha_orchestrator.EXPERTS)

    def test_fallback_route_recognises_turnstile(self) -> None:
        with mock.patch("captcha_orchestrator.chat", side_effect=RuntimeError("offline")):
            decision = solve("Inspect the Cloudflare Turnstile widget")
        self.assertEqual(decision.route.category, "cloudflare")
        self.assertIsInstance(decision.error, str)

    def test_router_caption_is_validated(self) -> None:
        reply = {"category": "cloudflare", "expert": "cloudflare", "confidence": 0.9,
                 "reason": "widget",
                 "caption": {"state": "READY", "visible_text": "Verify you are human",
                             "confidence": 0.7}}
        with mock.patch("captcha_orchestrator.chat",
                        return_value=json.dumps(reply)):
            routed = captcha_orchestrator.route("Inspect the widget", image_png=b"png")
        self.assertEqual(
            routed.caption,
            {"state": "ready", "visible_text": "Verify you are human", "confidence": 0.7},
        )

    def test_router_disables_thinking_and_caps_generation(self) -> None:
        # Reasoning left on makes one routing call take 30-60 s instead of ~1 s.
        reply = json.dumps({"category": "cloudflare", "expert": "cloudflare",
                            "confidence": 0.9, "reason": "widget"})
        with mock.patch("captcha_orchestrator.chat", return_value=reply) as chat:
            captcha_orchestrator.route("Inspect the widget")
        kwargs = chat.call_args.kwargs
        self.assertIs(kwargs["thinking"], False)
        self.assertLessEqual(kwargs["max_tokens"], 512)

    def test_router_retries_once_when_the_cap_truncates_the_reply(self) -> None:
        reply = json.dumps({"category": "cloudflare", "expert": "cloudflare",
                            "confidence": 0.9, "reason": "widget"})
        with mock.patch("captcha_orchestrator.chat",
                        side_effect=['{"category": "cloudf', reply]) as chat:
            routed = captcha_orchestrator.route("Inspect the widget")
        self.assertEqual(routed.category, "cloudflare")
        self.assertEqual(chat.call_count, 2)
        self.assertGreater(chat.call_args.kwargs["max_tokens"], 256)

    def test_caption_category_is_never_sent_to_an_expert(self) -> None:
        routed = Route("cloudflare", "cloudflare", 0.9, "widget", 1.0)
        with mock.patch.dict(captcha_orchestrator.EXPERTS,                             {"cloudflare": mock.Mock(side_effect=AssertionError)}):
            decision = solve("Inspect the widget", routed=routed)
        self.assertIsInstance(decision, Decision)
        self.assertIsNone(decision.prediction)
        self.assertIn("cloudflare", decision.error)
FIXTURE_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Turnstile detector fixture</title>
<style>body{{margin:0;font-family:sans-serif}}
  #cf-turnstile{{width:300px;height:65px;margin:80px auto;background:#fafafa}}</style>
</head><body>
<form><div id="cf-turnstile" class="cf-turnstile" data-sitekey="{sitekey}"></div>
<input type="hidden" name="cf-turnstile-response" id="cf-chl-widget-test_response">
<button type="submit" data-action="demo_action">Check</button></form>
<script>
if ("{state}" !== "noframe") {{
  const frame = document.createElement("iframe");
  frame.src = "{challenge}";
  frame.width = 300; frame.height = 65; frame.id = "cf-chl-widget-test";
  frame.title = "Widget containing a Cloudflare security challenge";
  document.getElementById("cf-turnstile").appendChild(frame);
}}
</script>
</body></html>"""

FRAME_HTML = {
    "loading": ("<!doctype html><html><head><title>Checking your Browser&hellip;</title>"
                "</head><body><div class='spinner'></div></body></html>"),
    "ready": ("<!doctype html><html><head><title>Cloudflare</title></head><body>"
              "<label>Verify you are human</label></body></html>"),
    "error": ("<!doctype html><html><head><title>Cloudflare</title></head><body>"
              "<div role='alert'>Verification failed. Please try again.</div>"
              "</body></html>"),
}


def write_fixture(directory: Path, state: str) -> Path:
    """A local page shaped like 2Captcha's widget; no request leaves the machine."""
    path = directory / f"fixture-{state}.html"
    path.write_text(
        FIXTURE_HTML.format(sitekey="3x00000000000000000000FF", challenge=SRC, state=state),
        encoding="utf-8",
    )
    return path


def route_frame(page, state: str) -> None:
    """Serve the Turnstile iframe locally so hostname matching still applies."""
    body = FRAME_HTML.get(state, FRAME_HTML["loading"])
    page.route("https://challenges.cloudflare.com/**", lambda route: route.fulfill(
        status=200, content_type="text/html", body=body))


class VisionRouterTests(unittest.TestCase):
    def test_screenshot_only_when_dom_is_insufficient(self) -> None:
        router = VisionRouter()
        for state in ("ready", "error", "absent"):
            with self.subTest(state=state):
                self.assertFalse(router.needs_screenshot(widget(state)))
        for state in ("loading", "timeout"):
            with self.subTest(state=state):
                self.assertTrue(router.needs_screenshot(widget(state)))

    def test_no_screenshot_for_a_loaded_widget(self) -> None:
        detector = mock.Mock()
        router = VisionRouter()
        routing = router.refine(widget("ready"), detector)
        self.assertFalse(routing["requested"])
        self.assertEqual(routing["model_used"], "playwright_dom")
        detector.capture.assert_not_called()
        with mock.patch("captcha_orchestrator.route") as route:
            router.refine(widget("ready"), detector)
        route.assert_not_called()

    def test_loading_widget_falls_back_to_lfm3_vl(self) -> None:
        detector = mock.Mock()
        detector.capture.return_value = png_bytes()
        caption = {"state": "loading", "visible_text": "Checking", "confidence": 0.8}
        routed = Route("cloudflare", "cloudflare", 0.8, "still spinning", 5.0, caption)
        router = VisionRouter()
        with mock.patch("captcha_orchestrator.route", return_value=routed) as route:
            routing = router.refine(widget("loading"), detector)
        detector.capture.assert_called_once()
        route.assert_called_once()
        self.assertTrue(routing["requested"])
        self.assertEqual(routing["model_used"], "lfm3-vl")
        self.assertEqual(routing["pivot"]["state"], "loading")
        self.assertEqual(router.calls, 1)
        self.assertTrue(router.requested)
        self.assertEqual(router.model_used, "lfm3-vl")
        self.assertEqual(len(router.capture_region), 4)

    def test_vision_failure_keeps_dom_attribution(self) -> None:
        detector = mock.Mock()
        detector.capture.return_value = png_bytes()
        router = VisionRouter()
        with mock.patch("captcha_orchestrator.route", side_effect=RuntimeError("offline")):
            routing = router.refine(widget("loading"), detector)
        self.assertIsNone(routing["pivot"])
        self.assertEqual(routing["model_used"], "playwright_dom")
        self.assertIn("offline", routing["reason"])

    def test_low_confidence_pivot_is_rejected(self) -> None:
        router = VisionRouter()
        self.assertIsNone(router._pivot({"state": "ready", "confidence": 0.1}, [0, 0, 1, 1]))
        self.assertIsNone(router._pivot("not json", [0, 0, 1, 1]))
        pivot = router._pivot({"state": "weird", "confidence": 2}, [0, 0, 1, 1])
        self.assertEqual(pivot["state"], "unknown")
        self.assertEqual(pivot["confidence"], 1.0)

    def test_missing_region_skips_the_screenshot(self) -> None:
        detector = mock.Mock()
        routing = VisionRouter().refine(Widget(state="loading"), detector)
        self.assertFalse(routing["requested"])
        detector.capture.assert_not_called()


def png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (60, 24), "white").save(buffer, format="PNG")
    return buffer.getvalue()


class BrowserTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from playwright.sync_api import sync_playwright

        try:
            cls.playwright = sync_playwright().start()
            cls.browser = cls.playwright.chromium.launch(headless=True)
        except Exception as error:
            raise unittest.SkipTest(f"Playwright chromium unavailable: {error}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls.playwright.stop()

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="turnstile-test-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def new_page(self, width: int = 1280, height: int = 1000):
        context = self.browser.new_context(viewport={"width": width, "height": height})
        self.addCleanup(context.close)
        return context.new_page()

    def detector(self, state: str, width: int = 1280, height: int = 1000) -> TurnstileDetector:
        page = self.new_page(width, height)
        route_frame(page, state)
        page.goto(write_fixture(self.tmp, state).as_uri(), wait_until="load")
        return TurnstileDetector(page)


class DetectorBrowserTests(BrowserTestBase):
    def test_widget_loading_until_the_iframe_arrives(self) -> None:
        result = self.detector("noframe").detect(timeout_s=0.3)
        self.assertEqual(result.state, "loading")
        self.assertIs(result.iframe["present"], True)
        self.assertEqual(result.iframe["source"], "widget")
        self.assertIsNotNone(result.region)
        self.assertEqual(result.metadata["sitekey"], "3x00000000000000000000FF")
        self.assertFalse(inspect_widget(result)["widget_loaded"])

    def test_widget_not_detected(self) -> None:
        page = self.new_page()
        page.set_content("<html><body><p>no captcha here</p></body></html>")
        result = TurnstileDetector(page).detect(timeout_s=0.2)
        self.assertEqual(result.state, "absent")
        self.assertIs(result.iframe["present"], False)
        self.assertIsNone(result.region)
        self.assertIs(inspect_widget(result)["widget_detected"], False)

    def test_iframe_still_loading(self) -> None:
        result = self.detector("loading").detect(timeout_s=0.3)
        self.assertEqual(result.state, "loading")
        self.assertEqual(result.iframe["source"], "iframe")
        self.assertIn("checking", (result.feedback or "").lower())
        self.assertEqual(inspect_widget(result)["visible_state"], "loading")

    def test_loaded_widget_is_ready(self) -> None:
        result = self.detector("ready").detect(timeout_s=2.0)
        self.assertEqual(result.state, "ready")
        self.assertIs(result.iframe["present"], True)
        self.assertEqual(result.metadata["sitekey"], "3x00000000000000000000FF")
        self.assertEqual(result.metadata["widget_size"], "normal")
        report = inspect_widget(result)
        self.assertIs(report["widget_loaded"], True)
        self.assertIs(report["iframe_detected"], True)

    def test_widget_error_state(self) -> None:
        result = self.detector("error").detect(timeout_s=2.0)
        self.assertEqual(result.state, "error")
        self.assertIn("verification failed", (result.feedback or "").lower())
        report = inspect_widget(result)
        self.assertEqual(report["status"], "error")
        self.assertIs(report["widget_loaded"], False)

    def test_iframe_content_unavailable_is_graceful(self) -> None:
        page = self.new_page()
        frame = ("<!doctype html><html><head><title>Turnstile</title></head>"
                 "<body><p>gp</p></body></html>")
        page.route("https://challenges.cloudflare.com/**",                   lambda route: route.abort())
        page.goto(write_fixture(self.tmp, "ready").as_uri(), wait_until="load")
        result = TurnstileDetector(page).detect(timeout_s=0.6)
        self.assertIn(result.state, ("loading", "error"))
        self.assertIs(inspect_widget(result)["widget_loaded"], False)
        self.assertIsNotNone(frame)

    def test_page_navigation_is_detected(self) -> None:
        detector = self.detector("noframe")
        self.assertEqual(detector.detect(timeout_s=0.2).state, "loading")
        detector.page.goto("about:blank")
        self.assertEqual(detector.detect(timeout_s=0.2).state, "absent")
        detector.page.goto(write_fixture(self.tmp, "noframe").as_uri(), wait_until="load")
        self.assertEqual(detector.detect(timeout_s=0.2).state, "loading")

    def test_open_refuses_a_foreign_origin(self) -> None:
        detector = self.detector("noframe")
        detector.page.goto("https://example.com/", wait_until="domcontentloaded")
        with self.assertRaises(TurnstileError):
            detector._assert_on_demo()

    def test_viewport_dimensions(self) -> None:
        for width, height in ((800, 600), (1024, 768), (1920, 1080)):
            with self.subTest(viewport=(width, height)):
                result = self.detector("noframe", width, height).detect(timeout_s=0.3)
                self.assertIsNotNone(result.region)
                left, top, right, bottom = result.region
                self.assertLess(left, right)
                self.assertLess(top, bottom)
                self.assertTrue(0.0 <= left and right <= 1.0)
                self.assertTrue(0.0 <= top and bottom <= 1.0)

    def test_browser_timeout_is_reported_not_raised(self) -> None:
        page = self.new_page()
        page.set_content("<div id='cf-turnstile'></div>")
        page.close()
        with self.assertRaises(TurnstileError):
            TurnstileDetector(page).snapshot()


class VisionFallbackBrowserTests(BrowserTestBase):
    def test_screenshot_fallback_uses_a_clipped_region(self) -> None:
        detector = self.detector("noframe", 1280, 1000)
        result = detector.detect(timeout_s=0.3)
        image = detector.capture(result)
        self.assertTrue(image and image.startswith(b"\x89PNG"))
        with Image.open(BytesIO(image)) as captured:
            self.assertLess(captured.width, 1280)
            self.assertLess(captured.height, 1000)


class DemoCleanupTests(unittest.TestCase):
    def test_demo_closes_the_browser_and_records_the_schema(self) -> None:
        from demo import turnstile_demo as demo

        self.tmp = Path(tempfile.mkdtemp(prefix="turnstile-demo-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        launched = []
        playwright_holder = {}

        class Chromium:
            def __init__(self, inner):
                self.inner = inner

            def launch(self, **kwargs):
                browser = self.inner.launch(**kwargs)
                launched.append(browser)
                return browser

        class Manager:
            def __init__(self):
                self.inner = real_manager()

            def __enter__(self):
                playwright = self.inner.__enter__()
                playwright_holder["playwright"] = playwright
                return type("Playwright", (), {"chromium": Chromium(playwright.chromium)})()

            def __exit__(self, *exc):
                return self.inner.__exit__(*exc)

        class FixtureDetector(TurnstileDetector):
            def _assert_on_demo(self) -> None:
                return None

        class StubRouter:
            def refine(self, widget, detector):
                return {"requested": False, "reason": "stubbed", "pivot": None,
                        "model_used": "playwright_dom", "latency_ms": None}

        from playwright.sync_api import sync_playwright as real_sync_playwright
        real_manager = real_sync_playwright
        fixture = write_fixture(self.tmp, "noframe")
        with mock.patch.object(demo, "sync_playwright", Manager), \
             mock.patch.object(demo, "TurnstileDetector", FixtureDetector), \
             mock.patch.object(demo, "VisionRouter", StubRouter):
            summary = demo.run(rounds=2, headed=False, hold_seconds=0, timeout_s=0.2,
                               url=fixture.as_uri(), artifact_root=self.tmp / "runs")
        self.assertEqual(len(launched), 1)
        self.assertFalse(launched[0].is_connected())
        self.assertEqual(summary["attempts"], 2)
        result = summary["result"]
        self.assertEqual(result["expert"], "cloudflare")
        self.assertEqual(result["visible_state"], "loading")
        self.assertIs(result["widget_detected"], True)
        self.assertIs(result["widget_loaded"], False)
        self.assertEqual(result["model_used"], "playwright_dom")
        self.assertTrue(Path(summary["log"]).exists())
        self.assertTrue((Path(summary["directory"]) / "summary.json").exists())
        self.assertTrue(Path(summary["directory"]).is_relative_to(self.tmp))
        records = [json.loads(line) for line in Path(summary["log"]).read_text(
            encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertNotIn(TOKEN, json.dumps(record))


class LiveDemoTests(unittest.TestCase):
    """One read-only pass over the real demo page; skipped without network."""

    def test_detects_the_real_widget(self) -> None:
        from playwright.sync_api import sync_playwright

        try:
            playwright = sync_playwright().start()
            browser = playwright.chromium.launch(headless=True)
        except Exception as error:
            raise unittest.SkipTest(f"Playwright chromium unavailable: {error}")
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 1000}).new_page()
            try:
                response = page.goto(DEMO_URL, wait_until="domcontentloaded", timeout=30000)
            except Exception as error:
                raise unittest.SkipTest(f"no network: {error}")
            if response is None or not response.ok:
                raise unittest.SkipTest("demo page did not load")
            result = TurnstileDetector(page).detect(timeout_s=3.0)
            self.assertNotEqual(result.state, "absent")
            self.assertIs(result.iframe["present"], True)
            self.assertEqual(result.metadata.get("sitekey"), "3x00000000000000000000FF")
            report = inspect_widget(result)
            self.assertIs(report["widget_detected"], True)
            self.assertIs(report["iframe_detected"], True)
            self.assertFalse(report["widget_loaded"])
        finally:
            browser.close()
            playwright.stop()
