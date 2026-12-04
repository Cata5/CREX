"""Unit tests for the click expert, its coordinate utilities, dataset and orchestrator wiring."""

from __future__ import annotations

from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import captcha_orchestrator
import click_coordinates as coords
from benchmark_datasets import click_dataset
import click_expert
from demo import click_demo
from click_expert import ClickExpert, LFM_CONFIDENCE_CAP


def png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class CoordinateTests(unittest.TestCase):
    def test_normalize_and_pixels_round_trip(self):
        nx, ny = coords.normalize(150, 75, 300, 200)
        self.assertEqual((nx, ny), (0.5, 0.375))
        self.assertEqual(coords.to_pixels(nx, ny, 300, 200), (150, 75))

    def test_out_of_range_points_are_clamped_inside_image(self):
        self.assertEqual(coords.normalize(-5, 999, 100, 100), (0.0, 1.0))
        self.assertEqual(coords.to_pixels(1.5, -0.2, 100, 100), (99, 0))

    def test_invalid_size_is_rejected(self):
        with self.assertRaises(ValueError):
            coords.normalize(1, 1, 0, 10)

    def test_image_to_element_applies_scale_and_offset(self):
        element = {"x": 40, "y": 30, "width": 240, "height": 160}
        self.assertEqual(coords.image_to_element(0.5, 0.25, element), (160.0, 70.0))

    def test_scroll_is_invariant_in_document_space(self):
        before = coords.client_to_document((100, 200), scroll_x=0, scroll_y=0)
        after = coords.client_to_document((100, 50), scroll_x=0, scroll_y=150)
        self.assertEqual(before, after)

    def test_device_pixel_ratio_conversion(self):
        self.assertEqual(coords.client_to_device((10, 20), 2.0), (20.0, 40.0))
        with self.assertRaises(ValueError):
            coords.client_to_device((1, 1), 0)

    def test_in_viewport(self):
        self.assertFalse(coords.in_viewport((0, 799), 800, 600))
        self.assertTrue(coords.in_viewport((10, 500), 800, 600))


class DatasetTests(unittest.TestCase):
    def test_benchmark_labels_are_controlled_and_files_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = click_dataset.build_benchmark(root, range(2))
            self.assertEqual(len(labels), 2 * len(click_dataset.KINDS))
            for label in labels:
                self.assertTrue(label["controlled"])
                self.assertTrue((root / label["file"]).exists())
                for target in label["targets"]:
                    self.assertTrue(target["valid_centers"])

    def test_same_seed_renders_identical_scene(self):
        first, _ = click_dataset.render_scene(3, "ordered")
        second, _ = click_dataset.render_scene(3, "ordered")
        self.assertEqual(first.tobytes(), second.tobytes())


class ClickExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expert = ClickExpert(use_detector=False)

    def _solve(self, kind: str, seed: int, **kwargs):
        image, label = click_dataset.render_scene(seed, kind)
        options = {"element_rect": click_demo._element_rect(*image.size),
                   "device_pixel_ratio": click_demo.DEVICE_PIXEL_RATIO}
        options.update(kwargs)
        result = self.expert.solve(png_bytes(image), label["instruction"], controlled=True,
                                   allow_vision=False, **options)
        return result, label

    def test_every_kind_hits_ground_truth(self):
        for kind in click_dataset.KINDS:
            for seed in range(4):
                with self.subTest(kind=kind, seed=seed):
                    result, label = self._solve(kind, seed)
                    outcome, problems = click_demo._score(label, result.to_dict())
                    self.assertEqual(outcome, "passed", problems)

    def test_ambiguous_scene_reports_alternatives_and_lowers_confidence(self):
        result, _ = self._solve("ambiguous", 0)
        self.assertEqual(result.status, "ambiguous")
        self.assertGreater(result.predicted_points[0]["alternatives"], 1)
        self.assertLessEqual(result.confidence, 0.5)

    def test_uncontrolled_image_reports_detections_without_points(self):
        image, label = click_dataset.render_scene(1, "single")
        result = self.expert.solve(png_bytes(image), label["instruction"], controlled=False,
                                   allow_vision=False)
        self.assertEqual(result.status, "detected_only")
        self.assertEqual(result.predicted_points, [])
        self.assertTrue(result.objects_detected)

    def test_unsupported_instruction(self):
        image, _ = click_dataset.render_scene(1, "single")
        result = self.expert.solve(png_bytes(image), "Click.",
                                   controlled=True, allow_vision=False)
        self.assertEqual(result.status, "unsupported")
        self.assertEqual(result.predicted_points, [])

    def test_element_rect_adds_client_and_device_coordinates(self):
        element = {"x": 40, "y": 30, "width": 240, "height": 160}
        result, _ = self._solve("single", 2, element_rect=element, device_pixel_ratio=2.0)
        point = result.predicted_points[0]
        self.assertIn("client", point)
        self.assertIn("device", point)
        self.assertAlmostEqual(point["device"]["x"], point["client"]["x"] * 2.0, places=1)

    def test_vision_escalation_for_absent_target_needs_review(self):
        image, _ = click_dataset.render_scene(5, "single")
        reply = [{"x": 0.5, "y": 0.5}]

        def fake_points(image_png, instruction, specs, timeout):
            return {0: {"x": reply[0]["x"], "y": reply[0]["y"], "confidence": 0.9}}

        with patch.object(click_expert, "_vision_points", side_effect=fake_points):
            result = ClickExpert(use_detector=False).solve(
                png_bytes(image), "Click the blue star.", controlled=True, allow_vision=True)
        self.assertEqual(result.status, "needs_review")
        self.assertIn("lfm3-vl", result.model_used)
        self.assertLessEqual(result.confidence, LFM_CONFIDENCE_CAP)
        self.assertTrue(result.needs_visual_reasoning)

    def test_vision_failure_is_reported_and_never_faked(self):
        image, _ = click_dataset.render_scene(5, "single")

        def broken(*args, **kwargs):
            raise ConnectionError("backend down")

        with patch.object(click_expert, "_vision_points", side_effect=broken):
            result = ClickExpert(use_detector=False).solve(
                png_bytes(image), "Click the blue star.", controlled=True, allow_vision=True)
        self.assertEqual(result.status, "needs_review")
        self.assertEqual(result.predicted_points, [])
        self.assertNotIn("lfm3-vl", result.model_used)
        self.assertTrue(any("unavailable" in r for r in result.uncertainty["reasons"]))

    def test_result_has_required_response_fields(self):
        image, label = click_dataset.render_scene(0, "single")
        payload = self.expert.solve(png_bytes(image), label["instruction"],
                                    controlled=True, allow_vision=False).to_dict()
        for key in ("expert", "status", "model_used", "objects_detected", "predicted_points",
                    "confidence", "needs_visual_reasoning", "image_dimensions",
                    "execution_time_ms"):
            self.assertIn(key, payload)
        self.assertEqual(payload["expert"], "click")


class OrchestratorWiringTests(unittest.TestCase):
    def test_click_route_is_registered(self):
        self.assertEqual(captcha_orchestrator.ROUTES["click_target"], "click")
        self.assertIn("click", captcha_orchestrator.EXPERTS)

    def test_fallback_router_sends_click_targets_to_click(self):
        route = captcha_orchestrator._fallback_route
        self.assertEqual(route("Click the red circle.").category, "click_target")
        self.assertEqual(route("click the blue star then the green square").category,
                         "click_target")
        self.assertEqual(route("Click on the grid cells").category, "grid_selection")
        self.assertEqual(route("select all the shapes").category, "shape_boxes")

    def test_orchestrator_click_path_is_uncontrolled(self):
        image, label = click_dataset.render_scene(0, "single")
        prediction = captcha_orchestrator._click_expert(label["instruction"], png_bytes(image))
        self.assertEqual(prediction.details["status"], "detected_only")
        self.assertEqual(prediction.details["predicted_points"], [])

    def test_orchestrator_click_requires_image(self):
        with self.assertRaises(ValueError):
            captcha_orchestrator._click_expert("Click the red circle.", None)


if __name__ == "__main__":
    unittest.main()
