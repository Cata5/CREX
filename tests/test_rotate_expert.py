"""Unit tests for the rotation expert, dataset and orchestrator wiring."""

from __future__ import annotations

from io import BytesIO
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from benchmark_datasets import rotate_dataset
import rotate_expert
from captcha_orchestrator import Route, solve, solve_rotation_benchmark
from rotate_expert import RotateCaptchaExpert, RotateResult


def png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def scene_for(kind: str, start: int = 1) -> tuple[bytes, dict]:
    for seed in range(start, start + 200):
        image, label = rotate_dataset.render_scene(seed)
        if label["shape"] == kind:
            return png_bytes(image), label
    raise AssertionError(f"no {kind} scene found")


class AngleHelperTests(unittest.TestCase):
    def test_normalize_and_signed(self) -> None:
        self.assertEqual(rotate_expert.normalize_angle(-90), 270.0)
        self.assertEqual(rotate_expert.normalize_angle(450), 90.0)
        self.assertEqual(rotate_expert.signed_rotation(350), -10.0)
        self.assertEqual(rotate_expert.signed_rotation(10), 10.0)
        self.assertEqual(rotate_expert.signed_rotation(180), 180.0)


class TaskDetectionTests(unittest.TestCase):
    def test_rotation_instructions(self) -> None:
        for text in ("Rotate the image upright", "Turn the object to its correct orientation",
                     "Set the rotation so the arrow points up"):
            self.assertTrue(rotate_expert.is_rotation_task(text), text)

    def test_non_rotation_instructions(self) -> None:
        for text in ("Type the characters in the image", "Select all traffic lights",
                     "Drag the slider to align the two images", ""):
            self.assertFalse(rotate_expert.is_rotation_task(text), text)


class OrientationTests(unittest.TestCase):
    def test_directional_scene_is_measured(self) -> None:
        expert = RotateCaptchaExpert(use_detector=False)
        for kind in ("arrow", "pointer"):
            png, label = scene_for(kind)
            result = expert.solve("Rotate the object upright", png)
            self.assertEqual(result.status, "success", label)
            self.assertLessEqual(
                rotate_dataset.angle_error(result.orientation, label["angle_deg"]), 5.0
            )
            self.assertAlmostEqual(result.required_rotation,
                                   rotate_expert.normalize_angle(-result.orientation), places=2)

    def test_blank_image_has_no_object(self) -> None:
        image = Image.new("RGB", (320, 240), (20, 20, 20))
        result = RotateCaptchaExpert(use_detector=False).solve(
            "Rotate the object upright", png_bytes(image)
        )
        self.assertEqual(result.status, "no_object")
        self.assertIsNone(result.orientation)
        self.assertTrue(result.needs_visual_reasoning)
        self.assertEqual(result.confidence, 0.0)

    def test_non_rotation_instruction_is_rejected(self) -> None:
        png, _ = scene_for("arrow")
        result = RotateCaptchaExpert(use_detector=False).solve("Type the characters", png)
        self.assertEqual(result.status, "not_rotation")

    def test_result_is_json_ready(self) -> None:
        png, _ = scene_for("arrow")
        result = RotateCaptchaExpert(use_detector=False).solve(
            "Rotate the object upright", png
        )
        payload = result.as_dict()
        json.dumps(payload, allow_nan=False)
        for key in ("expert", "status", "object_detected", "orientation",
                    "required_rotation", "confidence", "needs_visual_reasoning",
                    "model_used", "latency_ms"):
            self.assertIn(key, payload)

    def test_glyph_defers_to_vision_when_allowed(self) -> None:
        png, _ = scene_for("glyph")
        expert = RotateCaptchaExpert(use_detector=False, vision_threshold=0.9)
        geometry = expert.solve("Rotate the object upright", png)
        self.assertLess(geometry.confidence, 0.9)
        reply = json.dumps({"angle_deg": 42.0, "object": "letter", "confidence": 0.8,
                            "rationale": "upright letter"})
        with patch.object(rotate_expert.backend, "chat", return_value=reply) as chat:
            result = expert.solve("Rotate the object upright", png, allow_vision=True)
        chat.assert_called_once()
        self.assertEqual(result.model_used, "lfm3-vl")
        self.assertAlmostEqual(result.orientation, 42.0)
        self.assertTrue(result.needs_visual_reasoning)

    def test_confident_geometry_does_not_call_vision(self) -> None:
        png, _ = scene_for("arrow")
        with patch.object(rotate_expert.backend, "chat", side_effect=AssertionError("called")):
            result = RotateCaptchaExpert(use_detector=False).solve(
                "Rotate the object upright", png, allow_vision=True
            )
        self.assertEqual(result.model_used, "orientation_expert")


class DetectorContractTests(unittest.TestCase):
    def test_crop_box_is_reported_in_original_coordinates(self) -> None:
        image = Image.new("RGB", (200, 200), "black")
        ImageDraw.Draw(image).polygon([(130, 45), (110, 125), (150, 125)], fill="white")
        buffer = BytesIO()
        image.save(buffer, "PNG")
        expert = RotateCaptchaExpert(use_detector=False)
        crop = np.asarray(image)[25:150, 90:170]
        with patch.object(
            expert, "_localize",
            return_value=(crop, {"used": True, "box": [90, 25, 170, 150]}, "triangle"),
        ):
            result = expert.solve("Rotate upright", buffer.getvalue())
        self.assertGreater(result.bounding_box[0], 90)
        self.assertAlmostEqual(result.normalized_box[0], result.bounding_box[0] / 200, places=5)


class DatasetTests(unittest.TestCase):
    def test_build_splits_have_no_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            manifest = rotate_dataset.build_dataset(
                rotate_dataset.Path(folder) / "set", counts=(4, 2, 2), seed=11, force=True
            )
            labels = rotate_dataset.load_labels(rotate_dataset.Path(folder) / "set")
        self.assertEqual(manifest["images"], 8)
        self.assertEqual({row["split"] for row in labels}, {"train", "val", "test"})
        per_split = {}
        for row in labels:
            per_split.setdefault(row["split"], set()).add(row["seed"])
        self.assertFalse(per_split["train"] & per_split["val"])
        self.assertFalse(per_split["train"] & per_split["test"])
        self.assertFalse(per_split["val"] & per_split["test"])
        hashes = [row["sha256"] for row in labels]
        self.assertEqual(len(hashes), len(set(hashes)))
        for row in labels:
            self.assertGreaterEqual(row["angle_deg"], 0.0)
            self.assertLess(row["angle_deg"], 360.0)

    def test_render_is_deterministic(self) -> None:
        first, first_label = rotate_dataset.render_scene(1234)
        second, second_label = rotate_dataset.render_scene(1234)
        self.assertEqual(first_label, second_label)
        self.assertEqual(first.tobytes(), second.tobytes())


class OrchestratorWiringTests(unittest.TestCase):
    def test_rotation_route_produces_structured_prediction(self) -> None:
        result = RotateResult(
            status="success", object_detected=True, orientation=270.0,
            required_rotation=90.0, confidence=0.9, uncertainty=0.1,
            model_used="orientation_expert", latency_ms=12.5,
        )
        route = Route("rotation", "rotate", 0.97, "test", 1.0)
        with patch("captcha_orchestrator.route", return_value=route), \
             patch.object(rotate_expert.RotateCaptchaExpert, "solve", return_value=result):
            decision = solve("Rotate the image upright", b"png")
        self.assertIsNone(decision.error)
        self.assertEqual(decision.route.expert, "rotate")
        self.assertEqual(decision.prediction.answer, "90.0")
        self.assertEqual(decision.prediction.details["orientation"], 270.0)
        self.assertEqual(decision.as_dict()["prediction"]["details"]["status"], "success")

    def test_benchmark_entry_point_returns_decision_envelope(self) -> None:
        png, _ = scene_for("arrow")
        with patch("rotate_expert.expert_models.get_detector", side_effect=RuntimeError("unavailable")):
            payload = solve_rotation_benchmark("Rotate upright", png)
        self.assertEqual(payload["route"]["expert"], "rotate")
        self.assertEqual(payload["prediction"]["expert"], "rotate")
        self.assertEqual(payload["prediction"]["status"], "success")

    def test_fallback_router_recognizes_rotation(self) -> None:
        with patch("captcha_orchestrator.chat", side_effect=RuntimeError("offline")):
            select = rotate_expert.is_rotation_task("Rotate the image upright")
            self.assertTrue(select)
            from captcha_orchestrator import _fallback_route
            routed = _fallback_route("Rotate the image upright")
        self.assertEqual(routed.category, "rotation")
        self.assertEqual(routed.expert, "rotate")


if __name__ == "__main__":
    unittest.main()
