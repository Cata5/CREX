"""Route a captcha instruction to a specialist expert and return a structured prediction.

The browser automation in `demo_text_captcha` never calls a model, and this module
never touches a page: it only turns (instruction, image) into a routed answer.

Experts load on demand and stay independent of the LFM model: the OCR expert is a
pretrained CPU pipeline (`ocr_expert`), so routing never costs training budget.
"""

from dataclasses import asdict, dataclass
import json
import re
from time import perf_counter
from typing import Callable

from backend import chat
import ocr_expert


# Instruction category -> specialized expert. Experts are registered independently
# so each one can be swapped or retrained without touching routing or the browser.
ROUTES = {
    "text_question": "direct_text",
    "ocr_text": "ocr",
    "grid_selection": "cellnet",
    "shape_boxes": "yolo26n",
    "slider_alignment": "alignnet",
}

ROUTER_PROMPT = """You are the LFM orchestrator for a captcha solving system.
Classify the captcha from its instruction text and, when one is attached, from the
challenge image, then choose the specialized expert that can answer it.

Rules:
- If the instruction asks to read characters, letters, a word or an expression shown
  in an image, choose ocr_text even when it is phrased as "read the text".
- When a challenge image is attached, use it only to confirm the category; the
  specialist expert produces the answer.

Categories and their experts:
- text_question    -> direct_text (the question is written in text; no OCR needed)
- ocr_text         -> ocr        (characters, words or an expression in an image;
                                  pretrained PaddleOCR runs on CPU, no training)
- grid_selection   -> cellnet     (pick cells of a grid)
- shape_boxes      -> yolo26n     (locate or classify objects in an image)
- slider_alignment -> alignnet    (drag a slider or rotate a block)

Respond with JSON only, no prose:
{"category": "<one of the categories>", "expert": "<its expert>",
 "confidence": <0..1>, "reason": "<short justification>"}"""

TEXT_PROMPT = """Answer the captcha question below. It is a short commonsense or
arithmetic question written in plain text.

Respond with JSON only, no prose:
{"answer": "<the answer itself, as short as possible>", "confidence": <0..1>}"""


class ExpertUnavailable(RuntimeError):
    """Raised when a routed expert has no trained checkpoint yet."""


@dataclass(frozen=True)
class Route:
    category: str
    expert: str
    confidence: float
    reason: str
    latency_ms: float


@dataclass(frozen=True)
class Prediction:
    answer: str
    confidence: float
    latency_ms: float


@dataclass(frozen=True)
class Decision:
    route: Route
    prediction: Prediction | None
    error: str | None

    def as_dict(self) -> dict:
        return asdict(self)


def _json_object(raw: str) -> dict:
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("the model did not return a JSON object")
    value = json.loads(raw[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("the model did not return a JSON object")
    return value


def _unit_interval(value: object) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _fallback_route(instruction: str) -> Route:
    """Deterministic regex router, used only if the orchestrator reply is unusable."""
    text = instruction.lower()
    if re.search(r"\b(?:click|select|pick)\b.*\bgrid\b", text):
        category = "grid_selection"
    elif re.search(r"\b(?:rotate|slider|slide|align)\b", text):
        category = "slider_alignment"
    elif re.search(r"\b(?:darkest|brightest|shapes?)\b", text):
        category = "shape_boxes"
    elif re.search(r"\b(?:characters?|letters?|words?|expression|image)\b", text):
        category = "ocr_text"
    else:
        category = "text_question"
    return Route(category, ROUTES[category], 0.0, "deterministic fallback", 0.0)


def route(instruction: str, image_png: bytes | None = None) -> Route:
    """Ask the local LFM model for a category and map it to its expert.

    The configured model is LFM3-VL, so the challenge image is attached when the
    caller has one; the image only grounds the category, the specialist still answers.
    """
    started = perf_counter()
    try:
        raw = chat(f"{ROUTER_PROMPT}\n\ninstruction: {instruction}",
                   image_png=image_png, timeout=300)
    except Exception as error:
        fallback = _fallback_route(instruction)
        return Route(fallback.category, fallback.expert, 0.0,
                     f"router unavailable: {error}",
                     round((perf_counter() - started) * 1000, 2))

    try:
        reply = _json_object(raw)
    except (ValueError, json.JSONDecodeError) as error:
        fallback = _fallback_route(instruction)
        return Route(fallback.category, fallback.expert, 0.0,
                     f"unparseable route reply ({error})",
                     round((perf_counter() - started) * 1000, 2))

    category = str(reply.get("category", "")).strip().lower()
    if category not in ROUTES:
        fallback = _fallback_route(instruction)
        return Route(fallback.category, fallback.expert, 0.0,
                     f"unknown category {category!r} in route reply",
                     round((perf_counter() - started) * 1000, 2))

    reason = str(reply.get("reason", "")).strip()
    expert = str(reply.get("expert", "")).strip()
    if expert != ROUTES[category]:
        reason = f"{reason} (expert {expert!r} overridden to {ROUTES[category]!r})"
    return Route(
        category,
        ROUTES[category],
        _unit_interval(reply.get("confidence")),
        reason,
        round((perf_counter() - started) * 1000, 2),
    )


def _direct_text_expert(instruction: str, image_png: bytes | None,
                        image_variants: list[bytes] | None = None) -> Prediction:
    started = perf_counter()
    raw = chat(f"{TEXT_PROMPT}\n\nquestion: {instruction}", timeout=300)
    reply = _json_object(raw)
    answer = str(reply.get("answer", "")).strip().strip("\"'")
    if not answer:
        raise ValueError("the text expert returned an empty answer")
    return Prediction(answer, _unit_interval(reply.get("confidence")),
                      round((perf_counter() - started) * 1000, 2))


def _ocr_expert(instruction: str, image_png: bytes | None,
                image_variants: list[bytes] | None = None) -> Prediction:
    """Pretrained PaddleOCR on CPU; no training, no third-party service.

    When the adapter supplies extra renderings of the same challenge (see
    `image_preprocessing.ocr_variants`), one pretrained engine reads all of them and
    the majority text wins. That is still a single OCR model, just less noise.
    """
    if image_png is None:
        raise ValueError("the OCR expert needs the challenge image")
    started = perf_counter()
    if image_variants:
        result = ocr_expert.read_consensus([image_png, *image_variants])
    else:
        result = ocr_expert.read_image(image_png)
    if not result.text:
        raise ValueError("the OCR engine returned no text")
    return Prediction(result.text, result.confidence,
                      round((perf_counter() - started) * 1000, 2))


def _unavailable(name: str) -> Callable[[str, bytes | None, list[bytes] | None], Prediction]:
    def expert(instruction: str, image_png: bytes | None,
               image_variants: list[bytes] | None = None) -> Prediction:
        raise ExpertUnavailable(f"expert {name!r} has no trained checkpoint yet")
    return expert


EXPERTS: dict[str, Callable[[str, bytes | None, list[bytes] | None], Prediction]] = {
    "direct_text": _direct_text_expert,
    "ocr": _ocr_expert,
    "cellnet": _unavailable("cellnet"),
    "yolo26n": _unavailable("yolo26n"),
    "alignnet": _unavailable("alignnet"),
}


def solve(instruction: str, image_png: bytes | None = None,
          image_variants: list[bytes] | None = None) -> Decision:
    """Route with the image; the (optional) image is forwarded to the chosen expert.

    `image_variants` carries additional renderings of the same image, used only by
    the OCR expert for majority voting. Other experts ignore it.
    """
    routed = route(instruction, image_png)
    if image_png is None and routed.category == "ocr_text":
        # OCR cannot run without pixels; keep a text-worded challenge answerable
        # instead of failing on a router mistake.
        routed = Route(
            "text_question",
            ROUTES["text_question"],
            routed.confidence,
            f"{routed.reason} (no image supplied; ocr route overridden to text_question)",
            routed.latency_ms,
        )
    if image_png is not None and routed.category == "text_question":
        # A challenge image means the answer is visual: never let a text-only route
        # answer in prose when the adapter has already captured the picture.
        routed = Route(
            "ocr_text",
            ROUTES["ocr_text"],
            routed.confidence,
            f"{routed.reason} (image supplied; text route overridden to ocr_text)",
            routed.latency_ms,
        )
    try:
        prediction = EXPERTS[routed.expert](instruction, image_png, image_variants)
    except Exception as error:
        return Decision(routed, None, f"{type(error).__name__}: {error}")
    return Decision(routed, prediction, None)
