"""Unit tests for the live ClickCaptcha visual helper and adapter guards."""

from __future__ import annotations

from io import BytesIO
import unittest

from PIL import Image

import click_visual
from click_captcha_adapter import (
    ClickChallenge, SUCCESS_TEXT, ERROR_TEXT, classify, is_demo_url,
)


def png_bytes(width: int = 200, height: int = 230) -> bytes:
    image = Image.new("RGB", (width, height), (120, 120, 120))
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class ScopeTests(unittest.TestCase):
    def test_exact_demo_url_only(self):
        self.assertTrue(is_demo_url("https://2captcha.com/demo/clickcaptcha"))
        self.assertTrue(is_demo_url("https://2captcha.com/demo/clickcaptcha/"))
        self.assertTrue(is_demo_url("https://2captcha.com/demo/clickcaptcha?x=1"))
        self.assertFalse(is_demo_url("http://2captcha.com/demo/clickcaptcha"))
        self.assertFalse(is_demo_url("https://evil.example/demo/clickcaptcha"))
        self.assertFalse(is_demo_url("https://2captcha.com/demo/rotatecaptcha"))
        self.assertFalse(is_demo_url("https://2captcha.com.evil/demo/clickcaptcha"))


class ClassifyTests(unittest.TestCase):
    def test_challenge(self):
        self.assertEqual(classify({"widget": True, "image_ready": True,
                                   "check_visible": True, "feedback": None}),
                         "challenge")

    def test_success_wins_over_missing_check(self):
        self.assertEqual(classify({"widget": True, "image_ready": True,
                                   "check_visible": False,
                                   "feedback": SUCCESS_TEXT}), "passed")

    def test_error_is_reported(self):
        self.assertEqual(classify({"widget": True, "image_ready": True,
                                   "check_visible": True,
                                   "feedback": ERROR_TEXT}), "error")

    def test_absent_and_unknown(self):
        self.assertEqual(classify({"widget": False}), "absent")
        self.assertEqual(classify({"widget": True, "image_ready": True,
                                   "check_visible": False, "feedback": None}),
                         "unknown")


class ParseTests(unittest.TestCase):
    def test_parses_fenced_json_sorts_and_deduplicates(self):
        raw = """```json
        {"objects": [{"x": 0.7, "y": 0.9}, {"x": 0.6, "y": 0.3, "confidence": 2},
                     {"x": 0.601, "y": 0.301}]}
        ```"""
        points = click_visual.parse_objects(raw)
        self.assertEqual([(p.x, p.y) for p in points], [(0.6, 0.3), (0.7, 0.9)])
        self.assertEqual(points[0].confidence, 1.0)

    def test_rejects_missing_or_empty_objects(self):
        with self.assertRaises(click_visual.ClickVisualError):
            click_visual.parse_objects("not json")
        with self.assertRaises(click_visual.ClickVisualError):
            click_visual.parse_objects('{"objects": []}')

    def test_rejects_coordinates_outside_the_image(self):
        with self.assertRaises(click_visual.ClickVisualError):
            click_visual.parse_objects('{"objects": [{"x": 1.2, "y": 0.5}]}')
        with self.assertRaises(click_visual.ClickVisualError):
            click_visual.parse_objects('{"objects": [{"x": 0.2, "y": -0.1}]}')

    def test_rejects_bad_numbers(self):
        with self.assertRaises(click_visual.ClickVisualError):
            click_visual.parse_objects('{"objects": [{"x": "nan", "y": 0.5}]}')


class CandidateOrderTests(unittest.TestCase):
    def test_model_order_is_first_and_all_permutations_are_unique(self):
        orders = click_visual.candidate_orders(3, limit=6)
        self.assertEqual(orders[0], (0, 1, 2))
        self.assertEqual(len(orders), 6)
        self.assertEqual(len(set(orders)), 6)
        self.assertIn((0, 2, 1), orders)

    def test_limit_is_respected(self):
        self.assertEqual(len(click_visual.candidate_orders(4, limit=3)), 3)

    def test_bad_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            click_visual.candidate_orders(0)
        with self.assertRaises(ValueError):
            click_visual.candidate_orders(3, limit=0)


class WorkingImageTests(unittest.TestCase):
    def test_upscales_a_small_challenge(self):
        image = click_visual.working_image(png_bytes(), scale=3)
        with Image.open(BytesIO(image)) as result:
            self.assertEqual(result.size, (600, 690))

    def test_locate_objects_passes_upscaled_png_to_the_model(self):
        seen = {}

        def fake_chat(prompt, *, image_png, timeout):
            seen["prompt"] = prompt
            seen["timeout"] = timeout
            with Image.open(BytesIO(image_png)) as image:
                seen["size"] = image.size
            return '{"objects": [{"x": 0.2, "y": 0.4, "confidence": 0.8}]}'

        points = click_visual.locate_objects(png_bytes(), chat=fake_chat,
                                             timeout=12, scale=2)
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0].as_dict(), {"x": 0.2, "y": 0.4, "confidence": 0.8})
        self.assertEqual(seen["size"], (400, 460))
        self.assertEqual(seen["timeout"], 12)
        self.assertIn("white line drawings", seen["prompt"])


class ChallengeTests(unittest.TestCase):
    def test_as_dict_omits_image_bytes(self):
        challenge = ClickChallenge(state="challenge", image_png=b"png",
                                   image_id="abc", size=(200, 230),
                                   element_rect={"x": 1, "y": 2, "width": 3, "height": 4},
                                   device_pixel_ratio=2.0)
        data = challenge.as_dict()
        self.assertEqual(data["width"], 200)
        self.assertEqual(data["height"], 230)
        self.assertNotIn("image_png", data)
        self.assertEqual(data["device_pixel_ratio"], 2.0)


if __name__ == "__main__":
    unittest.main()

