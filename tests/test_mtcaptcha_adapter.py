"""Fixture tests for the MTCaptcha adapter and the shared OCR wiring."""

from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest import mock

from PIL import Image

import backend
import captcha_orchestrator
import image_preprocessing
import ocr_expert
from mtcaptcha_adapter import Widget, classify, parse_widget_src


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def snapshot(name: str) -> dict:
    data = json.loads((FIXTURES / "mtcaptcha_snapshots.json").read_text(encoding="utf-8"))
    return data[name]


class ClassifyTests(unittest.TestCase):
    def test_fixture_states(self) -> None:
        expected = {
            "absent": "absent",
            "loading": "loading",
            "placeholder": "loading",
            "challenge": "challenge",
            "verified": "verified",
            "error": "error",
            "hidden_error": "challenge",
        }
        for name, state in expected.items():
            with self.subTest(name=name):
                self.assertEqual(classify(snapshot(name)), state)

    def test_missing_keys_are_loading_not_a_crash(self) -> None:
        self.assertEqual(classify({"iframe": True}), "loading")

    def test_widget_metadata(self) -> None:
        src = (
            "https://service.mtcaptcha.com/mtcv1/client/iframe.html?sitekey=MTPublic-KzqLY1cKH"
            "&iframeId=mtcaptcha-iframe-1&widgetSize=standard&challengeType=standard"
            "&host=https%3A%2F%2F2captcha.com&serviceDomain=service.mtcaptcha.com"
        )
        metadata = parse_widget_src(src)
        self.assertEqual(metadata["sitekey"], "MTPublic-KzqLY1cKH")
        self.assertEqual(metadata["widget_id"], "mtcaptcha-iframe-1")
        self.assertEqual(metadata["widget_size"], "standard")
        self.assertEqual(metadata["challenge_type"], "standard")
        self.assertEqual(metadata["host"], "https://2captcha.com")

    def test_widget_as_dict_has_no_image_bytes(self) -> None:
        widget = Widget(
            state="challenge",
            metadata={"sitekey": "MTPublic-test"},
            image_png=b"image",
            image_id="abcd1234",
            instruction="Read the text",
        )
        record = widget.as_dict()
        self.assertEqual(record["state"], "challenge")
        self.assertEqual(record["image_id"], "abcd1234")
        self.assertTrue(record["token_present"] is False)
        self.assertNotIn("image_png", record)


class PreprocessingTests(unittest.TestCase):
    @staticmethod
    def gif_bytes() -> bytes:
        buffer = BytesIO()
        Image.new("RGB", (60, 24), "red").save(buffer, format="GIF")
        return buffer.getvalue()

    def test_gif_is_normalised_to_png(self) -> None:
        png = image_preprocessing.to_png(self.gif_bytes())
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_variants_are_png_and_primary_is_gray(self) -> None:
        png = image_preprocessing.to_png(self.gif_bytes())
        variants = image_preprocessing.ocr_variants(png)
        self.assertEqual([name for name, _ in variants],
                         ["gray", "rgb", "red", "value", "contrast"])
        for _, payload in variants:
            self.assertTrue(payload.startswith(b"\x89PNG\r\n\x1a\n"))


class ConsensusTests(unittest.TestCase):
    def test_majority_text_wins(self) -> None:
        results = [
            ocr_expert.OCRResult("ABc", 0.9, 1.0, "paddleocr"),
            ocr_expert.OCRResult("ABC", 0.8, 1.0, "paddleocr"),
            ocr_expert.OCRResult("ABD", 0.95, 1.0, "paddleocr"),
        ]
        with mock.patch.object(ocr_expert, "read_image", side_effect=results):
            consensus = ocr_expert.read_consensus([b"1", b"2", b"3"])
        self.assertEqual(consensus.text, "ABc")
        self.assertAlmostEqual(consensus.confidence, 0.85)
        self.assertEqual(consensus.latency_ms, 3.0)

    def test_empty_results_raise(self) -> None:
        empty = [ocr_expert.OCRResult("", 0.0, 1.0, "paddleocr") for _ in range(3)]
        with mock.patch.object(ocr_expert, "read_image", side_effect=empty):
            with self.assertRaises(ocr_expert.OCRUnavailable):
                ocr_expert.read_consensus([b"1", b"2", b"3"])


class OrchestratorWiringTests(unittest.TestCase):
    def test_ocr_route_uses_consensus_over_all_variants(self) -> None:
        routed = captcha_orchestrator.Route("ocr_text", "ocr", 0.9, "fixture", 1.0)
        result = ocr_expert.OCRResult("ABC123", 0.9, 2.0, "paddleocr")
        with mock.patch.object(captcha_orchestrator, "route", return_value=routed) as router, \
             mock.patch.object(captcha_orchestrator.ocr_expert, "read_consensus",
                               return_value=result) as consensus:
            decision = captcha_orchestrator.solve(
                "Read the text shown in the captcha image", b"primary", [b"extra"]
            )
        router.assert_called_once_with("Read the text shown in the captcha image", b"primary")
        consensus.assert_called_once_with([b"primary", b"extra"])
        self.assertEqual(decision.route.expert, "ocr")
        self.assertEqual(decision.prediction.answer, "ABC123")
        self.assertIsNone(decision.error)

    def test_supplied_image_overrides_text_route(self) -> None:
        routed = captcha_orchestrator.Route("text_question", "direct_text", 0.9, "fixture", 1.0)
        ocr = ocr_expert.OCRResult("ABC123", 0.9, 2.0, "paddleocr")
        with mock.patch.object(captcha_orchestrator, "route", return_value=routed), \
             mock.patch.object(captcha_orchestrator.ocr_expert, "read_image", return_value=ocr):
            decision = captcha_orchestrator.solve("Answer the captcha", b"image")
        self.assertEqual(decision.route.category, "ocr_text")
        self.assertEqual(decision.prediction.answer, "ABC123")

    def test_ocr_route_without_image_falls_back_to_text(self) -> None:
        routed = captcha_orchestrator.Route("ocr_text", "ocr", 0.9, "fixture", 1.0)
        with mock.patch.object(captcha_orchestrator, "route", return_value=routed), \
             mock.patch.object(captcha_orchestrator, "chat",
                               return_value='{"answer": "Friday", "confidence": 0.9}'):
            decision = captcha_orchestrator.solve("If tomorrow is Saturday, what day is today?")
        self.assertEqual(decision.route.category, "text_question")
        self.assertEqual(decision.prediction.answer, "Friday")

    def test_fallback_route_catches_mtcaptcha_instruction(self) -> None:
        routed = captcha_orchestrator._fallback_route(
            "Read the text shown in the captcha image. Widget hint: enter text from captcha"
        )
        self.assertEqual(routed.category, "ocr_text")
        self.assertEqual(routed.expert, "ocr")


class BackendImageTests(unittest.TestCase):
    def test_empty_image_is_rejected_before_any_request(self) -> None:
        settings = ("http://127.0.0.1:8888/v1", "LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M", "key")
        with mock.patch.object(backend, "_read_settings", return_value=settings):
            with self.assertRaises(ValueError):
                backend.chat("prompt", image_png=b"")


if __name__ == "__main__":
    unittest.main()
