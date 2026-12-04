"""ClickExpert: locate the objects an instruction asks the user to click.

Pipeline, cheapest first:

1. Parse the instruction into ordered targets ("the red circle, then the blue star").
2. Localize candidates with two sources:
   * colour and shape segmentation (HSV masks + contour classification) for
     synthetic and icon-style scenes;
   * the repository's YOLO26n detector (expert_models.get_detector) for real object
     names found in the instruction.
3. Resolve each target to candidates. One candidate resolves it; several make the
   result ambiguous, and every valid candidate is returned as an alternative.
4. Only when a target is still unresolved and the caller allows it, ask LFM3-VL
   (backend.chat) for normalized points. The reply is snapped to a matching
   segmented candidate when one is close, so the model cannot invent a target.

Predicted points are returned only for controlled benchmark images (controlled=True).
All coordinates are normalized image coordinates; click_coordinates.py converts them
to element, client, document and device pixels. Nothing here opens a browser.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

import backend
import click_coordinates as coords
import expert_models

MAX_PIXELS = 8_000_000
MIN_BLOB_AREA = 150
CIRCULARITY_CIRCLE = 0.84
SNAP_DISTANCE = 0.10  # normalized distance within which an LFM point snaps to a blob
LFM_CONFIDENCE_CAP = 0.5  # unsnapped model points are never reported as confident

# OpenCV hue runs 0..179; saturation and value gates keep grey background out.
COLOR_HUE = {
    "red": ((0, 8), (170, 179)),
    "orange": ((9, 21),),
    "yellow": ((22, 34),),
    "green": ((35, 85),),
    "blue": ((86, 130),),
    "purple": ((131, 169),),
}
SHAPE_PATTERNS = {
    "circle": r"circles?|round|balls?|discs?",
    "square": r"squares?|boxes?",
    "triangle": r"triangles?",
    "star": r"stars?",
}
FILLER = {"click", "select", "tap", "choose", "pick", "the", "a", "an", "on", "in",
          "of", "one", "and", "order", "then", "next", "after", "that", "all", "each",
          "every", "any", "please", "image", "picture", "object", "objects"}

VISION_PROMPT = """This is a synthetic, organizer-controlled click benchmark image.
Locate the requested objects. Coordinates are normalized: x and y run from 0.0
(left/top edge) to 1.0 (right/bottom edge) of the image.

Instruction: {instruction}
Targets, in the order to click: {targets}

Reply with JSON only:
{{"points": [{{"target": "<target text>", "x": <0..1>, "y": <0..1>,
  "confidence": <0..1>}}]}}"""


@dataclass(frozen=True)
class TargetSpec:
    """One phrase of the instruction, parsed into attributes."""

    text: str
    color: str | None
    shape: str | None
    noun: str | None
    select_all: bool = False


@dataclass(frozen=True)
class Candidate:
    """A localized object that a target may refer to (normalized coordinates)."""

    label: str
    color: str | None
    shape: str | None
    box: tuple[float, float, float, float]
    center: tuple[float, float]
    confidence: float
    source: str


@dataclass
class ClickResult:
    """JSON-safe result in the LFM Orchestrator response format."""

    expert: str = "click"
    status: str = "success"
    model_used: list[str] = field(default_factory=list)
    objects_detected: list[dict] = field(default_factory=list)
    predicted_points: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    needs_visual_reasoning: bool = False
    image_dimensions: dict = field(default_factory=lambda: {"width": 0, "height": 0})
    execution_time_ms: float = 0.0
    uncertainty: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "expert": self.expert,
            "status": self.status,
            "model_used": list(self.model_used),
            "objects_detected": list(self.objects_detected),
            "predicted_points": list(self.predicted_points),
            "confidence": round(self.confidence, 4),
            "needs_visual_reasoning": self.needs_visual_reasoning,
            "image_dimensions": dict(self.image_dimensions),
            "execution_time_ms": round(self.execution_time_ms, 2),
            "uncertainty": dict(self.uncertainty),
            "details": dict(self.details),
        }


def parse_targets(instruction: str) -> list[TargetSpec]:
    """Split an instruction into target phrases, in the order they must be clicked."""
    text = (instruction or "").lower()
    specs: list[TargetSpec] = []
    for part in re.split(r"\bthen\b|\bafter that\b|\bnext\b|[,;.]", text):
        part = part.strip()
        if not part:
            continue
        color = next((c for c in COLOR_HUE if re.search(rf"\b{c}\b", part)), None)
        shape = next((s for s, pattern in SHAPE_PATTERNS.items()
                      if re.search(rf"\b(?:{pattern})\b", part)), None)
        words = [w for w in re.findall(r"[a-z]+", part)
                 if w not in FILLER and w not in COLOR_HUE
                 and not any(re.fullmatch(p, w) for p in SHAPE_PATTERNS.values())]
        noun = " ".join(words) or None
        if color or shape or noun:
            select_all = bool(re.search(r"\b(all|each|every)\b", part))
            specs.append(TargetSpec(part, color, shape, noun, select_all))
    return specs


def _decode(image_png: bytes) -> np.ndarray:
    with Image.open(BytesIO(image_png), formats=("PNG",)) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("The image exceeds the eight megapixel limit.")
        return np.asarray(source.convert("RGB"))


def _classify(contour: np.ndarray) -> tuple[str, float]:
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return "unknown", 0.0
    circularity = 4 * math.pi * area / (perimeter * perimeter)
    if circularity >= CIRCULARITY_CIRCLE:
        return "circle", circularity
    vertices = len(cv2.approxPolyDP(contour, 0.04 * perimeter, True))
    if vertices == 3:
        return "triangle", circularity
    if vertices == 4:
        return "square", circularity
    if vertices >= 8:
        return "star", circularity
    return "unknown", circularity


def segment_shapes(rgb: np.ndarray) -> list[Candidate]:
    """Find coloured, classifiable blobs; returns normalized candidates."""
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = cv2.split(hsv)
    gate = (sat >= 110) & (val >= 70)
    kernel = np.ones((3, 3), np.uint8)
    found: list[Candidate] = []
    for color, ranges in COLOR_HUE.items():
        mask = np.zeros((height, width), bool)
        for low, high in ranges:
            mask |= gate & (hue >= low) & (hue <= high)
        binary = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) < MIN_BLOB_AREA:
                continue
            shape, circularity = _classify(contour)
            x, y, w, h = cv2.boundingRect(contour)
            box = coords.normalize_box([x, y, x + w, y + h], width, height)
            center = coords.normalize(x + w / 2, y + h / 2, width, height)
            confidence = 0.9 if shape != "unknown" else 0.4
            found.append(Candidate(f"{color} {shape}", color, shape, tuple(box),
                                   center, confidence, "segmentation"))
    return found


def _detect_objects(image_png: bytes, device: str) -> list[Candidate]:
    """YOLO26n detections as candidates (real object names, normalized boxes)."""
    detector = expert_models.get_detector(device)
    if device.startswith("cuda"):
        # The detector resets CUDA peak stats per call, which fails until CUDA is initialised.
        detector.torch.cuda.init()
    detections, _ = detector.detect(image_png)
    candidates = []
    for item in detections:
        box = tuple(item["xyxy"])
        candidates.append(Candidate(str(item["label"]), None, None, box,
                                    tuple(coords.box_center(box)),
                                    float(item["confidence"]), "yolo"))
    return candidates


def _matches(spec: TargetSpec, candidate: Candidate) -> bool:
    if candidate.source == "yolo":
        if not spec.noun:
            return False
        label = candidate.label.lower()
        return any(word and word in label for word in spec.noun.split()) or label in spec.noun
    if spec.color is None and spec.shape is None:
        return False
    if spec.color and candidate.color != spec.color:
        return False
    if spec.shape and candidate.shape != spec.shape:
        return False
    return True


def _level(confidence: float) -> str:
    if confidence >= 0.75:
        return "low"
    if confidence >= 0.5:
        return "medium"
    return "high"


def _vision_points(image_png: bytes, instruction: str, specs: list[TargetSpec],
                   timeout: float) -> dict[int, dict]:
    targets = "; ".join(spec.text for spec in specs)
    raw = backend.chat(VISION_PROMPT.format(instruction=instruction, targets=targets),
                       image_png=image_png, timeout=timeout)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("vision reply had no JSON object")
    reply = json.loads(raw[start : end + 1])
    points: dict[int, dict] = {}
    for item in reply.get("points", []):
        index = next((i for i, spec in enumerate(specs)
                      if spec.text in str(item.get("target", "")).lower()
                      or str(item.get("target", "")).lower() in spec.text), None)
        if index is None or index in points:
            continue
        x, y = float(item["x"]), float(item["y"])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        points[index] = {"x": min(1.0, max(0.0, x)), "y": min(1.0, max(0.0, y)),
                         "confidence": min(1.0, max(0.0, float(item.get("confidence", 0.5))))}
    return points


class ClickExpert:
    """Controlled click expert with lazy YOLO and optional LFM3-VL escalation."""

    def __init__(self, use_detector: bool = True, device: str = "cpu",
                 vision_timeout: float = 120.0) -> None:
        self.use_detector = use_detector
        self.device = device
        self.vision_timeout = vision_timeout

    def solve(self, image_png: bytes, instruction: str, *, controlled: bool = False,
              metadata: dict | None = None, allow_vision: bool = True,
              element_rect: dict | None = None,
              device_pixel_ratio: float = 1.0) -> ClickResult:
        started = perf_counter()
        rgb = _decode(image_png)
        height, width = rgb.shape[:2]
        result = ClickResult(image_dimensions={"width": width, "height": height})
        specs = parse_targets(instruction)
        result.details = {"instruction": instruction, "metadata": dict(metadata or {}),
                          "targets": [spec.text for spec in specs]}
        if not specs:
            result.status = "unsupported"
            result.needs_visual_reasoning = True
            result.uncertainty = {"level": "high", "score": 1.0,
                                  "reasons": ["instruction names no target"]}
            return self._finish(result, started)

        candidates = segment_shapes(rgb)
        result.model_used.append("color-shape-segmentation")
        if self.use_detector:
            candidates += _detect_objects(image_png, self.device)
            result.model_used.append("yolo")
        result.objects_detected = [self._as_object(c) for c in candidates]

        reasons: list[str] = []
        resolved: dict[int, dict] = {}
        unresolved: list[int] = []
        for index, spec in enumerate(specs):
            found = [c for c in candidates if _matches(spec, c)]
            if not found:
                unresolved.append(index)
                continue
            multiple = len(found) > 1 and not spec.select_all
            if multiple:
                reasons.append(f"{spec.text}: {len(found)} valid candidates")
            resolved[index] = {"candidates": found, "ambiguous": multiple}

        if unresolved:
            reasons.append(f"{len(unresolved)} target(s) not found by deterministic localizers")
            result.needs_visual_reasoning = True
            if controlled and allow_vision:
                try:
                    points = _vision_points(image_png, instruction,
                                            [specs[i] for i in unresolved], self.vision_timeout)
                except Exception as error:  # the model is optional; report, do not fake
                    reasons.append(f"lfm3-vl unavailable: {type(error).__name__}")
                else:
                    result.model_used.append("lfm3-vl")
                    for local_index, point in points.items():
                        index = unresolved[local_index]
                        snapped = self._snap(point, specs[index], candidates)
                        resolved[index] = {"lfm": snapped}
                    unresolved = [i for i in unresolved if i not in resolved]

        result.predicted_points = []
        confidences = []
        if controlled:
            for index, spec in enumerate(specs):
                if index in resolved and "lfm" in resolved[index]:
                    entry = resolved[index]["lfm"]
                    result.predicted_points.append(self._point(
                        spec, index, entry["point"], entry["confidence"], entry["source"],
                        1, element_rect, device_pixel_ratio))
                    confidences.append(entry["confidence"])
                elif index in resolved:
                    chosen = resolved[index]["candidates"]
                    for candidate in chosen:
                        result.predicted_points.append(self._point(
                            spec, index, candidate.center, candidate.confidence,
                            candidate.source, len(chosen), element_rect,
                            device_pixel_ratio))
                    confidences.append(max(c.confidence for c in chosen))
            if len(result.predicted_points) and unresolved:
                reasons.append("some targets still unresolved; points are partial")
        else:
            reasons.append("image is not a controlled benchmark; no predicted points")

        ambiguous = any(entry.get("ambiguous") for entry in resolved.values())
        if not controlled:
            result.status = "detected_only"
        elif unresolved or any("lfm" in entry for entry in resolved.values()):
            # Points that only the model proposed are not verified by a deterministic localizer.
            result.status = "needs_review"
        elif ambiguous:
            result.status = "ambiguous"
        else:
            result.status = "success"

        base = min(confidences) if confidences and not unresolved else 0.0
        if ambiguous:
            base *= 0.5
        result.confidence = base
        result.uncertainty = {"level": _level(base), "score": round(1.0 - base, 4),
                              "reasons": reasons}
        return self._finish(result, started)

    @staticmethod
    def _as_object(candidate: Candidate) -> dict:
        return {"label": candidate.label, "color": candidate.color, "shape": candidate.shape,
                "box": [round(v, 5) for v in candidate.box],
                "center": [round(v, 5) for v in candidate.center],
                "confidence": round(candidate.confidence, 4), "source": candidate.source}

    @staticmethod
    def _snap(point: dict, spec: TargetSpec, candidates: list[Candidate]) -> dict:
        """Prefer the nearest matching segmented blob; else keep the capped model point."""
        target = (point["x"], point["y"])
        near = [c for c in candidates if c.source == "segmentation" and _matches(spec, c)]
        if near:
            best = min(near, key=lambda c: math.dist(c.center, target))
            if math.dist(best.center, target) <= SNAP_DISTANCE:
                return {"point": best.center, "confidence": min(point["confidence"], 0.85),
                        "source": "lfm3-vl+segmentation"}
        return {"point": target, "confidence": min(point["confidence"], LFM_CONFIDENCE_CAP),
                "source": "lfm3-vl"}

    @staticmethod
    def _point(spec: TargetSpec, order: int, center: tuple[float, float], confidence: float,
               source: str, alternatives: int, element_rect: dict | None,
               device_pixel_ratio: float) -> dict:
        entry = {"target": spec.text, "order": order, "x": round(center[0], 6),
                 "y": round(center[1], 6), "confidence": round(confidence, 4),
                 "source": source, "alternatives": alternatives}
        if element_rect is not None:
            client = coords.image_to_element(center[0], center[1], element_rect)
            entry["client"] = {"x": client[0], "y": client[1]}
            entry["device"] = dict(zip(("x", "y"), coords.client_to_device(
                client, device_pixel_ratio)))
        return entry

    def _finish(self, result: ClickResult, started: float) -> ClickResult:
        result.execution_time_ms = (perf_counter() - started) * 1000
        return result
