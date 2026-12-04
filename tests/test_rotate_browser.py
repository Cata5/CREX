"""Integration test: screenshot -> rotation expert -> page interaction.

Runs the local fixture at three viewport/DPR combinations. The browser is only a
fixture driver; the expert sees nothing but the captured PNG.
"""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import sys
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
browsers = ROOT / ".venv" / "ms-playwright"
if browsers.is_dir():
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(browsers))

from playwright.sync_api import sync_playwright

from browser.pointer_controller import PointerController
from captcha_orchestrator import solve
from rotate_capture import capture_viewport
from benchmark_datasets.rotate_dataset import angle_error
from rotate_expert import RotateCaptchaExpert

FIXTURE = ROOT / "tests" / "fixtures" / "rotate_fixture.html"
CASES = [
    (800, 600, 1.0, 37.0),
    (1024, 768, 1.25, 143.0),
    (1280, 800, 2.0, 251.0),
]


class RotateBrowserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.playwright = sync_playwright().start()
            cls.browser = cls.playwright.chromium.launch(headless=True)
        except Exception as error:  
            cls.browser = None
            raise unittest.SkipTest(f"Playwright chromium unavailable: {error}")

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "browser", None) is not None:
            cls.browser.close()
            cls.playwright.stop()

    def solve_case(self, width: int, height: int, dpr: float, angle: float) -> dict:
        context = self.browser.new_context(
            viewport={"width": width, "height": height}, device_scale_factor=dpr
        )
        page = context.new_page()
        page.goto(FIXTURE.as_uri() + f"?angle={angle}", wait_until="load")
        page.locator("#challenge").scroll_into_view_if_needed()
        page.locator("canvas").scroll_into_view_if_needed()
        page.wait_for_timeout(120)
        controller = PointerController(page)
        capture = capture_viewport(page, controller)
        self.assertEqual(capture.method, "playwright")
        self.assertEqual(capture.viewport["device_pixel_ratio"], dpr)
        self.assertGreater(capture.viewport["scroll_y"], 0)

        result = RotateCaptchaExpert(use_detector=False).solve(
            "Rotate the arrow upright", capture.png
        )
        self.assertEqual(result.status, "success", result.as_dict())
        error = angle_error(result.orientation, angle)
        self.assertLessEqual(error, 6.0, result.as_dict())

        slider = ((float(result.required_rotation) + 180.0) % 360.0) - 180.0
        page.locator("#rotation").evaluate(
            "(element, value) => { element.value = String(value);"
            " element.dispatchEvent(new Event('input', { bubbles: true })); }",
            round(slider, 1),
        )
        page.locator("#verify").click()
        page.wait_for_function(
            "() => document.querySelector('#status').dataset.state !== 'pending'",
            timeout=10000,
        )
        state = page.locator("#status").get_attribute("data-state")
        message = page.locator("#status").inner_text()
        context.close()
        return {"state": state, "message": message, "error": error, "capture": capture}

    def test_orchestrator_end_to_end(self) -> None:
        from unittest.mock import patch

        page = self.browser.new_context(viewport={"width": 900, "height": 700}).new_page()
        page.goto(FIXTURE.as_uri() + "?angle=71", wait_until="load")
        page.locator("#challenge").scroll_into_view_if_needed()
        page.wait_for_timeout(100)
        capture = capture_viewport(page, PointerController(page))
        with patch("captcha_orchestrator.chat", side_effect=RuntimeError("offline")), \
             patch("rotate_expert.RotateCaptchaExpert",
                   lambda: RotateCaptchaExpert(use_detector=False)):
            decision = solve("Rotate the arrow upright", capture.png)
        self.assertIsNone(decision.error)
        self.assertEqual(decision.route.category, "rotation")
        self.assertEqual(decision.route.expert, "rotate")
        self.assertEqual(decision.prediction.details["status"], "success")
        self.assertLessEqual(
            angle_error(float(decision.prediction.details["orientation"]), 71.0), 6.0
        )
        page.context.close()

    def test_viewports(self) -> None:
        for width, height, dpr, angle in CASES:
            with self.subTest(viewport=(width, height, dpr)):
                outcome = self.solve_case(width, height, dpr, angle)
                self.assertEqual(outcome["state"], "success", outcome)
                self.assertIn("success", outcome["message"])
                shot = Image.open(BytesIO(outcome["capture"].png))
                self.assertAlmostEqual(shot.width, width * dpr, delta=2)
                self.assertAlmostEqual(shot.height, height * dpr, delta=2)


if __name__ == "__main__":
    unittest.main()
