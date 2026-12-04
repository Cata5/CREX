"""Route a captcha instruction to a specialist expert and return a structured prediction.

The browser automation in `demo_text_captcha` never calls a model, and this module
never touches a page: it only turns (instruction, image) into a routed answer.

Experts load on demand and stay independent of the LFM model: the OCR expert is a
pretrained CPU pipeline (`ocr_expert`), so routing never costs training budget.
"""

from dataclasses import asdict, dataclass
import json
import os
import re
from time import perf_counter
from typing import Callable

from backend import chat
import click_expert
import ocr_expert
import rotate_expert




ROUTES = {
    "text_question": "direct_text",
    "ocr_text": "ocr",
    "grid_selection": "cellnet",
    "shape_boxes": "yolo26n",
    "slider_alignment": "alignnet",
    "rotation": "rotate",
    "click_target": "click",
    "cloudflare": "cloudflare",
}

# Categories that describe widget state rather than an answer: the router returns a
# caption (what the widget shows) and no expert is run on it.
CAPTION_CATEGORIES = ("cloudflare",)
STATE_VALUES = ("absent", "loading", "ready", "error", "timeout", "unknown")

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
- rotation         -> rotate      (turn an object or image to an upright or target
                                   orientation; return the clockwise angle in degrees;
                                   choose this even when a slider performs the turn)
- click_target     -> click      (click the named objects, in order, e.g. "click the red
                                   circle, then the blue star"; locate them in the image)
- slider_alignment -> alignnet    (drag a slider to align two images; no rotation angle)
- cloudflare       -> cloudflare  (a Cloudflare Turnstile widget that is loading, ready
                                   or showing an error; describe what is visible, never
                                   read, repeat or guess a verification token)

Respond with JSON only, no prose:
{"category": "<one of the categories>", "expert": "<its expert>",
 "confidence": <0..1>, "reason": "<short justification>"}

When the category is cloudflare, also include
"caption": {"state": "<loading|ready|error|unknown>",
            "visible_text": "<short text visible in the widget, or empty>",
            "confidence": <0..1>}

Reply with exactly one JSON object and stop. Keep "reason" under 10 words and
do not add commentary, alternatives or a second object."""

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
    caption: dict | None = None


@dataclass(frozen=True)
class Prediction:
    answer: str
    confidence: float
    latency_ms: float
    details: dict | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Decision:
    route: Route
    prediction: Prediction | None
    error: str | None

    def as_dict(self) -> dict:
        return asdict(self)


def solve_rotation_benchmark(instruction: str, image_png: bytes, *,
                             allow_vision: bool = False, device: str = "cpu",
                             use_detector: bool = False) -> dict:
    """Run the rotation expert on a controlled benchmark image.

    This explicit entry point keeps existing routes and their prediction schema intact.
    The caller enables vision escalation when additional reasoning is appropriate.
    """
    from rotate_expert import RotateCaptchaExpert

    result = RotateCaptchaExpert(device=device, use_detector=use_detector).solve(
        instruction, image_png, allow_vision
    )
    return {
        "route": asdict(Route("rotation", "rotate", 1.0, "explicit benchmark task", 0.0)),
        "prediction": result.as_dict(),
        "error": result.error,
    }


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
    if re.search(r"\b(?:cloudflare|turnstile)\b", text):
        category = "cloudflare"
    elif re.search(r"\b(?:click|select|pick)\b.*\bgrid\b", text):
        category = "grid_selection"
    elif re.search(r"\bclick\b.*\b(?:red|green|blue|yellow|orange|purple|black|white|circles?|squares?|triangles?|stars?)\b", text):
        category = "click_target"
    elif re.search(r"\b(?:rotate|rotation|rotated|upright|orientation)\b", text):
        category = "rotation"
    elif re.search(r"\b(?:slider|slide|align)\b", text):
        category = "slider_alignment"
    elif re.search(r"\b(?:darkest|brightest|shapes?)\b", text):
        category = "shape_boxes"
    elif re.search(r"\b(?:characters?|letters?|words?|expression|image)\b", text):
        category = "ocr_text"
    else:
        category = "text_question"
    return Route(category, ROUTES[category], 0.0, "deterministic fallback", 0.0)


# The router answer is ~70 tokens. With reasoning left on, the local model emits
# thousands of thinking tokens first (30-60 s per call); disabling thinking and
# capping the reply brings a routing call down to about a second.
ROUTER_MAX_TOKENS = 256
ROUTER_RETRY_MAX_TOKENS = 512


def route(instruction: str, image_png: bytes | None = None) -> Route:
    """Ask the local LFM model for a category and map it to its expert.

    The configured model is LFM3-VL, so the challenge image is attached when the
    caller has one; the image only grounds the category, the specialist still answers.
    """
    started = perf_counter()
    prompt = f"{ROUTER_PROMPT}\n\ninstruction: {instruction}"
    try:
        raw = chat(prompt, image_png=image_png, timeout=300,
                   max_tokens=ROUTER_MAX_TOKENS, thinking=False)
        try:
            reply = _json_object(raw)
        except (ValueError, json.JSONDecodeError):
            # The cap cut the object short: one retry with room to finish.
            raw = chat(prompt, image_png=image_png, timeout=300,
                       max_tokens=ROUTER_RETRY_MAX_TOKENS, thinking=False)
            reply = _json_object(raw)
    except Exception as error:
        fallback = _fallback_route(instruction)
        return Route(fallback.category, fallback.expert, 0.0,
                     f"router unavailable: {error}",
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
    caption = _caption(reply.get("caption")) if category in CAPTION_CATEGORIES else None
    return Route(
        category,
        ROUTES[category],
        _unit_interval(reply.get("confidence")),
        reason,
        round((perf_counter() - started) * 1000, 2),
        caption,
    )


def _caption(value: object) -> dict | None:
    """Validate a router caption: state plus visible text, never anything token-like."""
    if not isinstance(value, dict):
        return None
    state = str(value.get("state", "")).strip().lower()
    return {
        "state": state if state in ("loading", "ready", "error", "unknown") else "unknown",
        "visible_text": str(value.get("visible_text", "")).strip()[:120],
        "confidence": _unit_interval(value.get("confidence")),
    }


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


def _rotate_expert(instruction: str, image_png: bytes | None,
                   image_variants: list[bytes] | None = None) -> Prediction:
    """RotateCaptchaExpert on the captured challenge image.

    The expert returns a clockwise angle; the browser adapter maps the required
    rotation onto the page's slider or drag control. Vision escalation is off unless
    AGENTPASS_ROTATE_VISION=1, so the LFM3-VL model stays unloaded by default.
    """
    if image_png is None:
        raise ValueError("the rotation expert needs the challenge image")
    allow_vision = os.environ.get("AGENTPASS_ROTATE_VISION", "0").strip() == "1"
    result = rotate_expert.RotateCaptchaExpert().solve(
        instruction, image_png, allow_vision=allow_vision
    )
    if result.orientation is None:
        raise ValueError(result.error or f"rotation failed with status {result.status}")
    return Prediction(
        answer=str(round(result.required_rotation or 0.0, 2)),
        confidence=result.confidence,
        latency_ms=result.latency_ms,
        details=result.as_dict(),
    )


def _click_expert(instruction: str, image_png: bytes | None,
                  image_variants: list[bytes] | None = None) -> Prediction:
    """ClickExpert on the captured image; points are reported only for controlled images.

    The orchestrator never marks an arbitrary page as controlled, so the answer carries
    detections and an uncertainty indicator but no predicted points. LFM3-VL escalation
    stays off unless AGENTPASS_CLICK_VISION=1.
    """
    if image_png is None:
        raise ValueError("the click expert needs the challenge image")
    allow_vision = os.environ.get("AGENTPASS_CLICK_VISION", "0").strip() == "1"
    started = perf_counter()
    result = click_expert.ClickExpert().solve(
        image_png, instruction, controlled=False, allow_vision=allow_vision
    )
    return Prediction(
        answer=json.dumps(result.to_dict()),
        confidence=result.confidence,
        latency_ms=round((perf_counter() - started) * 1000, 2),
        details=result.to_dict(),
    )


def _cloudflare_expert(instruction: str, image_png: bytes | None,
                       image_variants: list[bytes] | None = None) -> Prediction:
    raise ExpertUnavailable(
        "the cloudflare expert is a widget inspector; call inspect_widget() instead"
    )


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
    "rotate": _rotate_expert,
    "click": _click_expert,
    "cloudflare": _cloudflare_expert,
}


def solve(instruction: str, image_png: bytes | None = None,
          image_variants: list[bytes] | None = None, *,
          routed: Route | None = None) -> Decision:
    """Route with the image; the (optional) image is forwarded to the chosen expert.

    `image_variants` carries additional renderings of the same image, used only by
    the OCR expert for majority voting. Other experts ignore it. `routed` supplies
    an already-resolved route (the caller already paid for the model call), which
    skips a second routing round trip for the same instruction.
    """
    routed = routed or route(instruction, image_png)
    if routed.category in CAPTION_CATEGORIES:
        return Decision(routed, None, f"category {routed.category!r} describes widget state")
    if image_png is None and routed.category == "ocr_text":
        
        
        routed = Route(
            "text_question",
            ROUTES["text_question"],
            routed.confidence,
            f"{routed.reason} (no image supplied; ocr route overridden to text_question)",
            routed.latency_ms,
        )
    if image_png is not None and routed.category == "text_question":
        
        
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

def inspect_widget(widget, *, vision=None) -> dict:
    """Turn an observed widget into the orchestrator's structured inspection result.

    The browser layer (a `turnstile_detector.TurnstileDetector`) and the model layer
    stay separate: this function only maps an observation onto the project schema.
    `widget` is duck-typed (state/metadata/region/token_present/feedback) so any
    adapter that observes a widget can use it and the mapping stays fixture-testable.
    Every field is derived from the observation; nothing about success is hardcoded.
    """
    state = str(getattr(widget, "state", "absent") or "absent")
    metadata = dict(getattr(widget, "metadata", {}) or {})
    iframe = dict(getattr(widget, "iframe", {}) or {})
    visible_state = state if state in STATE_VALUES else "unknown"
    return {
        "expert": ROUTES["cloudflare"],
        "status": "error" if state == "error" else "success",
        "widget_detected": state != "absent",
        "widget_loaded": state == "ready",
        "visible_state": visible_state,
        "iframe_detected": bool(iframe.get("present")),
        "screenshot_requested": bool(getattr(vision, "requested", False)),
        "model_used": str(getattr(vision, "model_used", "playwright_dom")),
        "sitekey": metadata.get("sitekey"),
        "widget_id": metadata.get("widget_id"),
        "widget_size": metadata.get("widget_size"),
        "region": list(getattr(widget, "region", None) or []) or None,
        "amplitude": getattr(widget, "amplitude", None),
        "dynamic": bool(getattr(widget, "dynamic", False)),
        "token_present": bool(getattr(widget, "token_present", False)),
        "feedback": getattr(widget, "feedback", None),
        "pivot": getattr(vision, "pivot", None),
        "vision_reason": getattr(vision, "reason", None),
        "vision_latency_ms": getattr(vision, "latency_ms", None),
        "error": str(getattr(widget, "error", "") or "") or None,
    }
