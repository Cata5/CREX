"""RotateCaptchaExpert: locate a rotated object and estimate its orientation.

The expert is deliberately modular:

* object localization reuses the repository's YOLO26n detector when it finds a
  plausible box, then falls back to a saliency contour;
* orientation comes from a deterministic geometric estimator (PCA axis plus the
  farthest contour cluster), not from a second model;
* LFM3-VL is called only when the geometric result is uncertain and the caller
  explicitly allows vision, so the model is not resident and costs no VRAM at rest.

Angle convention: 0 degrees points up (12 o'clock), 90 points right, and angles grow
clockwise on screen. This is the angle of the object as painted; required_rotation is
the clockwise rotation still needed to make it point up.

The module never opens a page. Screenshots come from the caller (Playwright or
PyAutoGUI through rotate_capture.py).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from io import BytesIO
import json
import math
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

import backend
import expert_models


ROTATE_HINTS = (
    "rotate", "rotation", "rotated", "upright", "orientation",
    "turn the image", "turn this image", "straighten", "align the object",
)
NOT_ROTATION = ("select all", "click each", "enter the text", "type the characters")

VISION_PROMPT = """This is a synthetic or otherwise authorized rotation benchmark image.
Read the instruction and inspect the object's orientation.

Instruction: {instruction}

Reply with JSON only:
{{"angle_deg": <clockwise degrees from up, 0..360>,
  "object": "<short object description>",
  "confidence": <0..1>,
  "rationale": "<one short sentence>"}}"""


@dataclass(frozen=True)
class RotateResult:
    """Structured, JSON-safe result shared by every caller."""

    expert: str = "rotate"
    status: str = "success"
    object_detected: bool = False
    orientation: float | None = None
    required_rotation: float | None = None
    confidence: float = 0.0
    uncertainty: float = 1.0
    needs_visual_reasoning: bool = False
    model_used: str = "orientation_expert"
    object_label: str | None = None
    bounding_box: list[int] | None = None
    normalized_box: list[float] | None = None
    method: str = "contour-pca"
    latency_ms: float = 0.0
    error: str | None = None
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def is_rotation_task(instruction: str | None) -> bool:
    """Cheap deterministic gate: does the instruction ask for a rotation?"""
    text = (instruction or "").strip().lower()
    if not text:
        return False
    if any(hint in text for hint in NOT_ROTATION):
        return False
    return any(hint in text for hint in ROTATE_HINTS)


def normalize_angle(angle: float) -> float:
    return round(float(angle) % 360.0, 3)


def signed_rotation(angle: float) -> float:
    """Shortest clockwise rotation in (-180, 180]."""
    value = (float(angle) + 180.0) % 360.0 - 180.0
    return round(180.0 if value == -180.0 else value, 3)


def _decode(image_png: bytes) -> np.ndarray:
    if not image_png:
        raise ValueError("the rotation expert needs an image")
    with Image.open(BytesIO(image_png)) as source:
        if source.width * source.height > 8_000_000:
            raise ValueError("the image exceeds the eight megapixel limit")
        rgb = source.convert("RGB")
    return np.asarray(rgb)


def _segmentation_mask(rgb: np.ndarray) -> np.ndarray:
    
    
    
    value = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    value = cv2.GaussianBlur(value, (5, 5), 0)
    otsu, _ = cv2.threshold(value, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    
    _, mask = cv2.threshold(value, max(170.0, otsu), 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def _largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.003 * mask.size:
        return None
    return contour


def _reflection_matrix(angle_deg: float, center: tuple[float, float]) -> np.ndarray:
    theta = math.radians(angle_deg)
    cos2, sin2 = math.cos(2 * theta), math.sin(2 * theta)
    cx, cy = center
    return np.array([[cos2, sin2, cx - cx * cos2 - cy * sin2],
                     [sin2, -cos2, cy - cx * sin2 + cy * cos2]], dtype=np.float64)


def _symmetry_axis(contour: np.ndarray, filled: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Find the bilateral symmetry axis with complementary fill and outline scores.

    Area overlap alone can prefer a diagonal on an open chevron; outline Chamfer
    alone can drift on a solid arrow. The two scores are averaged so each cue
    covers the other's failure mode.
    """
    points = contour.reshape(-1, 2).astype(np.float64)
    if len(points) < 8:
        return None, 0.0
    step = max(1, len(points) // 200)
    points = points[::step]
    center = points.mean(axis=0)
    centered = points - center
    scale = max(math.sqrt(float(cv2.contourArea(contour))), 1.0)

    height, width = filled.shape[:2]
    shrink = 96.0 / max(height, width)
    small = cv2.resize(filled, (max(8, int(width * shrink)), max(8, int(height * shrink))),
                       interpolation=cv2.INTER_AREA)
    small = (small > 127).astype(np.uint8)
    ys, xs = np.nonzero(small)
    small_center = (float(xs.mean()), float(ys.mean())) if xs.size else (0.0, 0.0)

    def score(angle_deg: float) -> float:
        theta = math.radians(angle_deg)
        cos2, sin2 = math.cos(2 * theta), math.sin(2 * theta)
        reflected = np.column_stack((cos2 * centered[:, 0] + sin2 * centered[:, 1],
                                     sin2 * centered[:, 0] - cos2 * centered[:, 1]))
        distances = np.linalg.norm(reflected[:, None, :] - centered[None, :, :], axis=2)
        chamfer = 0.5 * (distances.min(axis=1).mean() + distances.min(axis=0).mean())
        outline_score = math.exp(-chamfer / (0.06 * scale))
        warped = cv2.warpAffine(small, _reflection_matrix(angle_deg, small_center),
                                (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST)
        union = np.logical_or(small, warped).sum()
        area_score = float(np.logical_and(small, warped).sum() / union) if union else 0.0
        return 0.5 * (outline_score + area_score)

    best_angle, best_score = 0.0, -1.0
    for angle_deg in range(0, 180, 3):
        value = score(angle_deg)
        if value > best_score:
            best_angle, best_score = float(angle_deg), value
    for delta in range(-3, 4):
        candidate = (best_angle + delta) % 180.0
        value = score(candidate)
        if value > best_score:
            best_angle, best_score = candidate, value
    radians = math.radians(best_angle)
    return np.array([math.cos(radians), math.sin(radians)]), best_score


def estimate_orientation(rgb: np.ndarray) -> tuple[float | None, float, dict]:
    """Return (orientation, confidence, diagnostics) for the dominant object."""
    mask = _segmentation_mask(rgb)
    contour = _largest_contour(mask)
    if contour is None:
        return None, 0.0, {"reason": "no foreground object"}

    area = float(cv2.contourArea(contour))
    moments = cv2.moments(contour)
    if moments["m00"] <= 0:
        return None, 0.0, {"reason": "degenerate contour"}
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]

    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    axis, symmetry = _symmetry_axis(contour, filled)
    if axis is None:
        return None, 0.0, {"reason": "no stable object axis"}

    coordinates = np.argwhere(filled > 0)[:, ::-1].astype(np.float64)
    centered = coordinates - np.array([cx, cy])
    projection = centered @ axis
    perpendicular = centered @ np.array([-axis[1], axis[0]])
    low, high = float(projection.min()), float(projection.max())
    span = max(high - low, 1e-6)
    end_widths = []
    for limit, low_end in ((low + 0.12 * span, True), (high, False)):
        band = perpendicular[(projection <= limit) if low_end
                             else (projection >= limit - 0.12 * span)]
        end_widths.append(float(np.percentile(band, 97) - np.percentile(band, 3))
                          if band.size else 0.0)
    low_width, high_width = end_widths
    
    
    if high_width <= low_width:
        direction = axis
        tip_width, base_width = high_width, low_width
    else:
        direction = -axis
        tip_width, base_width = low_width, high_width
    angle = math.degrees(math.atan2(direction[0], -direction[1])) % 360.0
    sharpness = 1.0 - tip_width / max(base_width, 1e-6)

    hull_area = float(cv2.contourArea(cv2.convexHull(contour))) or 1.0
    solidity = min(1.0, area / hull_area)
    (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(contour)
    short, long = sorted((float(rect_w), float(rect_h)))
    elongation = min(1.0, (long - short) / max(long, 1.0))

    normalized_area = area / float(mask.size)
    confidence = 0.15 + 0.40 * symmetry + 0.30 * sharpness + 0.15 * solidity
    
    
    confidence *= min(1.0, sharpness / 0.25)
    confidence *= min(1.0, symmetry / 0.60)
    
    
    confidence *= min(1.0, solidity / 0.70) ** 2
    confidence *= min(1.0, normalized_area / 0.02) ** 0.2
    confidence = round(min(0.99, max(0.0, confidence)), 4)

    x, y, w, h = cv2.boundingRect(contour)
    diagnostics = {
        "area_px": round(area, 1),
        "area_fraction": round(normalized_area, 5),
        "solidity": round(solidity, 4),
        "elongation": round(elongation, 4),
        "symmetry": round(symmetry, 4),
        "tip_sharpness": round(sharpness, 4),
        "box": [int(x), int(y), int(x + w), int(y + h)],
        "mask_fraction": round(float(mask.mean()) / 255.0, 4),
    }
    return round(angle, 3), confidence, diagnostics


def _parse_json(raw: str) -> dict:
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("vision reply had no JSON object")
    value = json.loads(raw[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("vision reply was not an object")
    return value


def _vision_orientation(image_png: bytes, instruction: str, timeout: float) -> RotateResult:
    started = perf_counter()
    raw = backend.chat(VISION_PROMPT.format(instruction=instruction or "rotate the object upright"),
                       image_png=image_png, timeout=timeout)
    reply = _parse_json(raw)
    angle = normalize_angle(float(reply["angle_deg"]))
    confidence = max(0.0, min(1.0, float(reply.get("confidence", 0.5))))
    return RotateResult(
        status="success",
        object_detected=True,
        orientation=angle,
        required_rotation=normalize_angle(-angle),
        confidence=round(confidence, 4),
        uncertainty=round(1.0 - confidence, 4),
        needs_visual_reasoning=True,
        model_used="lfm3-vl",
        object_label=str(reply.get("object") or "object")[:80],
        method="lfm3-vl",
        latency_ms=round((perf_counter() - started) * 1000, 2),
        details={"rationale": str(reply.get("rationale", ""))[:240]},
    )


class RotateCaptchaExpert:
    """Controlled rotation expert with lazy YOLO and optional LFM3-VL escalation."""

    def __init__(self, use_detector: bool = True, device: str = "cpu",
                 vision_threshold: float = 0.55, vision_timeout: float = 120.0) -> None:
        self.use_detector = use_detector
        self.device = device
        self.vision_threshold = vision_threshold
        self.vision_timeout = vision_timeout

    def _localize(self, image_png: bytes, rgb: np.ndarray) -> tuple[np.ndarray, dict, str | None]:
        if not self.use_detector:
            return rgb, {}, None
        try:
            detector = expert_models.get_detector(self.device)
            detections, _ = detector.detect(image_png)
        except Exception as error:
            return rgb, {"detector_error": f"{type(error).__name__}: {error}"}, None
        if not detections:
            return rgb, {"detections": 0}, None
        best = max(detections, key=lambda item: item["confidence"])
        x0, y0, x1, y1 = best["xyxy"]
        if not (0.01 <= (x1 - x0) * (y1 - y0) <= 0.95) or best["confidence"] < 0.5:
            return rgb, {"detections": len(detections), "used": False}, None
        height, width = rgb.shape[:2]
        pad_x, pad_y = 0.05 * (x1 - x0), 0.05 * (y1 - y0)
        left = max(0, int((x0 - pad_x) * width))
        top = max(0, int((y0 - pad_y) * height))
        right = min(width, int((x1 + pad_x) * width) + 1)
        bottom = min(height, int((y1 + pad_y) * height) + 1)
        if right - left < 16 or bottom - top < 16:
            return rgb, {"detections": len(detections), "used": False}, None
        return rgb[top:bottom, left:right], {
            "detections": len(detections),
            "used": True,
            "label": best["label"],
            "score": best["confidence"],
            "box": [left, top, right, bottom],
        }, best["label"]

    def solve(self, instruction: str | None, image_png: bytes,
              allow_vision: bool = False) -> RotateResult:
        started = perf_counter()
        if not is_rotation_task(instruction):
            return RotateResult(
                status="not_rotation",
                needs_visual_reasoning=False,
                latency_ms=round((perf_counter() - started) * 1000, 2),
                error="the instruction does not describe a rotation task",
            )
        try:
            rgb = _decode(image_png)
        except (OSError, ValueError) as error:
            return RotateResult(status="error", error=f"{type(error).__name__}: {error}",
                                latency_ms=round((perf_counter() - started) * 1000, 2))

        cropped, detector_info, label = self._localize(image_png, rgb)
        angle, confidence, diagnostics = estimate_orientation(cropped)
        if diagnostics.get("box") and detector_info.get("used"):
            left, top, _, _ = detector_info["box"]
            x0, y0, x1, y1 = diagnostics["box"]
            diagnostics["box"] = [x0 + left, y0 + top, x1 + left, y1 + top]
        elapsed = round((perf_counter() - started) * 1000, 2)
        model_used = "yolo26n+orientation" if detector_info.get("used") else "orientation_expert"

        if angle is None:
            result = RotateResult(status="no_object", confidence=0.0, uncertainty=1.0,
                                  needs_visual_reasoning=True,
                                  model_used=model_used, latency_ms=elapsed,
                                  details={"detector": detector_info, "orientation": diagnostics})
        else:
            result = RotateResult(
                status="success" if (confidence >= 0.5
                                     and diagnostics.get("tip_sharpness", 0.0) >= 0.15
                                     and diagnostics.get("solidity", 0.0) >= 0.70) else "ambiguous",
                object_detected=True,
                orientation=angle,
                required_rotation=normalize_angle(-angle),
                confidence=confidence,
                uncertainty=round(1.0 - confidence, 4),
                needs_visual_reasoning=confidence < self.vision_threshold,
                model_used=model_used,
                object_label=label,
                bounding_box=diagnostics.get("box"),
                normalized_box=self._normalize_box(diagnostics.get("box"), rgb.shape),
                method="contour-pca",
                latency_ms=elapsed,
                details={"detector": detector_info, "orientation": diagnostics},
            )

        if allow_vision and (result.status != "success" or result.confidence < self.vision_threshold):
            try:
                return _vision_orientation(image_png, instruction or "", self.vision_timeout)
            except Exception as error:
                result.details["vision_error"] = f"{type(error).__name__}: {error}"
        return result

    @staticmethod
    def _normalize_box(box: list[int] | None, shape) -> list[float] | None:
        if not box:
            return None
        height, width = shape[:2]
        x0, y0, x1, y1 = box
        return [round(x0 / width, 5), round(y0 / height, 5),
                round(x1 / width, 5), round(y1 / height, 5)]


_DEFAULT: RotateCaptchaExpert | None = None


def default_expert() -> RotateCaptchaExpert:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = RotateCaptchaExpert()
    return _DEFAULT


def solve(instruction: str | None, image_png: bytes, allow_vision: bool = False,
          use_detector: bool = True) -> dict:
    """Convenience entry point returning the structured dictionary."""
    if use_detector:
        return default_expert().solve(instruction, image_png, allow_vision).as_dict()
    expert = RotateCaptchaExpert(use_detector=False)
    return expert.solve(instruction, image_png, allow_vision).as_dict()
