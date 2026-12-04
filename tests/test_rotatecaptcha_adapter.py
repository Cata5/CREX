"""Unit tests for the live RotateCaptcha demo adapter and visual panel helper."""

import json
from pathlib import Path
import unittest

from PIL import Image
from io import BytesIO

import rotate_visual
from rotate_captcha_adapter import (
    classify,
    is_blank_png,
    is_demo_url,
    normalize_angle,
    parse_css_angle,
    rotation_plan,
    snap_angle,
)
from rotate_visual import candidate_angles, coarse_upright, parse_panel_reply


class AngleTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_angle(360), 0)
        self.assertEqual(normalize_angle(-15), 345)
        self.assertAlmostEqual(normalize_angle(725), 5)

    def test_snap_to_detents(self):
        self.assertEqual(snap_angle(172), 165)
        self.assertEqual(snap_angle(173), 180)
        self.assertEqual(snap_angle(-2), 0)
        self.assertEqual(snap_angle(-8), 345)

    def test_shortest_click_plan(self):
        self.assertEqual(rotation_plan(0, 165), ("right", 11, 165))
        self.assertEqual(rotation_plan(330, 15), ("right", 3, 15))
        self.assertEqual(rotation_plan(15, 330), ("left", 3, 330))
        self.assertEqual(rotation_plan(0, 180)[1], 12)
        self.assertEqual(rotation_plan(90, 90), ("right", 0, 90))

    def test_parse_css_transform(self):
        self.assertEqual(parse_css_angle("transform: rotate(165deg);"), 165)
        self.assertEqual(parse_css_angle("transform:rotate(0deg)"), 0)
        self.assertEqual(parse_css_angle(None), 0)
        self.assertEqual(parse_css_angle("opacity: 1"), 0)


class ImageTests(unittest.TestCase):
    def test_blank_screenshot_is_rejected(self):
        white = BytesIO()
        Image.new("RGB", (32, 32), "white").save(white, "PNG")
        self.assertTrue(is_blank_png(white.getvalue()))

        marked = BytesIO()
        image = Image.new("RGB", (32, 32), "white")
        for x in range(14, 18):
            for y in range(14, 18):
                image.putpixel((x, y), (0, 0, 0))
        image.save(marked, "PNG")
        self.assertFalse(is_blank_png(marked.getvalue()))
        self.assertTrue(is_blank_png(b"not a png"))


class ScopeTests(unittest.TestCase):
    def test_only_vendor_demo(self):
        self.assertTrue(is_demo_url("https://2captcha.com/demo/rotatecaptcha"))
        self.assertTrue(is_demo_url("https://2captcha.com/demo/rotatecaptcha/"))
        self.assertFalse(is_demo_url("http://2captcha.com/demo/rotatecaptcha"))
        self.assertFalse(is_demo_url("https://2captcha.com/demo/mtcaptcha"))
        self.assertFalse(is_demo_url("https://2captcha.com.evil.test/demo/rotatecaptcha"))
        self.assertFalse(is_demo_url("https://evil.test/demo/rotatecaptcha"))


class ClassifyTests(unittest.TestCase):
    def test_states(self):
        base = {"widget": True, "image_ready": True, "check_visible": True}
        self.assertEqual(classify({}), "absent")
        self.assertEqual(classify(base), "challenge")
        self.assertEqual(classify({**base, "feedback": "Captcha is passed successfully!"}), "passed")
        self.assertEqual(classify({**base, "feedback": "Incorrect captcha angle, please try again."}), "error")
        self.assertEqual(classify({"widget": True}), "unknown")


class CandidateTests(unittest.TestCase):
    def test_neighbours_are_ordered_and_unique(self):
        angles = candidate_angles(180)
        self.assertEqual(angles, [180.0, 165.0, 195.0, 150.0, 210.0, 135.0, 225.0])

    def test_wrap_around(self):
        self.assertEqual(
            candidate_angles(0),
            [0.0, 345.0, 15.0, 330.0, 30.0, 315.0, 45.0],
        )

    def test_every_detent_is_reachable_from_a_quadrant(self):
        reachable = set()
        for quadrant in (0.0, 90.0, 180.0, 270.0):
            reachable.update(candidate_angles(quadrant))
        self.assertEqual(reachable, {float(angle) for angle in range(0, 360, 15)})

    def test_diagonal_detents_are_covered(self):
        self.assertIn(45.0, candidate_angles(0.0))
        self.assertIn(135.0, candidate_angles(90.0))
        self.assertIn(225.0, candidate_angles(180.0))
        self.assertIn(315.0, candidate_angles(270.0))

    def test_panel_reply(self):
        parsed = parse_panel_reply('Sure: {"panel":"c","confidence":0.9,"rationale":"level back"}')
        self.assertEqual(parsed["panel"], "C")
        self.assertEqual(parsed["angle"], 180)
        self.assertAlmostEqual(parsed["confidence"], 0.9)
        with self.assertRaises(ValueError):
            parse_panel_reply('{"panel":"E"}')
        with self.assertRaises(ValueError):
            parse_panel_reply("no json")

    def test_coarse_upright_uses_panel_angle(self):
        buffer = BytesIO()
        Image.new("RGB", (40, 30), "white").save(buffer, "PNG")
        original = rotate_visual.backend.chat
        captured = {}

        def fake_chat(prompt, image_png=None, timeout=120):
            captured["prompt"] = prompt
            captured["image_png"] = image_png
            return '{"panel":"C","confidence":0.88,"rationale":"standing"}'

        rotate_visual.backend.chat = fake_chat
        try:
            angle, metadata = coarse_upright(buffer.getvalue(), base_angle=15)
        finally:
            rotate_visual.backend.chat = original
        self.assertEqual(angle, 195.0)
        self.assertEqual(metadata["panel"], "C")
        self.assertAlmostEqual(metadata["confidence"], 0.88)
        self.assertTrue(captured["image_png"].startswith(b"\x89PNG"))
        self.assertIn("four panels", captured["prompt"])


if __name__ == "__main__":
    unittest.main()
