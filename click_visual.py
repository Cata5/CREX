"""Visual localization and ordering helpers for the ClickCaptcha demo.

The page shows a legend in the required click order and a photo containing the same
objects as white line drawings. This module asks the local LFM3-VL model for the
centers of the drawings only; it does not know the answer or the target names.

The model can reliably find the drawings but not always their legend order, so the
demo resolves that ambiguity with page feedback (see candidate_orders). Nothing here
opens a browser or clicks anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import itertools
import json
import math
from typing import Callable

from PIL import Image

import backend

MAX_OBJECTS = 12
MAX_VISION_PIXELS = 4_000_000
DEFAULT_SCALE = 5

PROMPT = """This is an authorized ClickCaptcha demo image. The top strip is a legend
showing the required click order. The lower photo contains the same objects, drawn as
separate white line drawings. Ignore the legend icons and the text.

Locate every distinct white line drawing in the lower photo. Return one center per
drawing, ordered top-to-bottom, then left-to-right. Do not invent objects.

Coordinates are normalized to the whole image: x=0 is the left edge, x=1 the right
edge, y=0 the top, y=1 the bottom.

Reply with JSON only:
{"objects": [{"x": <0..1>, "y": <0..1>, "confidence": <0..1>}, ...]}"""


class ClickVisualError(RuntimeError):
    """The model reply or challenge image cannot be used."""


@dataclass(frozen=True)
class VisualPoint:
    """One object center in normalized image coordinates."""

    x: float
    y: float
    confidence: float = 0.5

    def as_dict(self) -> dict:
        return {"x": round(self.x, 6), "y": round(self.y, 6),
                "confidence": round(self.confidence, 4)}


def _json_object(raw: str) -> dict:
    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ClickVisualError("vision reply had no JSON object")
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ClickVisualError(f"vision reply was not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ClickVisualError("vision reply JSON was not an object")
    return value


def parse_objects(raw: str) -> list[VisualPoint]:
    """Parse and validate the model reply into top-to-bottom points."""
    reply = _json_object(raw)
    items = reply.get("objects", reply.get("targets"))
    if not isinstance(items, list) or not items:
        raise ClickVisualError("vision reply listed no objects")

    points: list[VisualPoint] = []
    for item in items:
        if not isinstance(item, dict):
            raise ClickVisualError("an object entry was not a JSON object")
        try:
            x, y = float(item["x"]), float(item["y"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ClickVisualError("an object entry had no numeric x/y") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ClickVisualError("an object coordinate was not finite")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ClickVisualError(f"object coordinate outside 0..1: ({x}, {y})")
        try:
            confidence = float(item.get("confidence", 0.5))
        except (TypeError, ValueError) as exc:
            raise ClickVisualError("an object confidence was not numeric") from exc
        if not math.isfinite(confidence):
            raise ClickVisualError("an object confidence was not finite")
        confidence = min(1.0, max(0.0, confidence))
        point = VisualPoint(x, y, confidence)
        duplicate = next((old for old in points
                          if math.hypot(old.x - x, old.y - y) < 0.02), None)
        if duplicate is None:
            points.append(point)
        elif confidence > duplicate.confidence:
            points[points.index(duplicate)] = point

    if len(points) > MAX_OBJECTS:
        raise ClickVisualError(f"vision reply listed too many objects: {len(points)}")
    return sorted(points, key=lambda point: (point.y, point.x))


def candidate_orders(count: int, limit: int = 24) -> list[tuple[int, ...]]:
    """Return the model order first, then distinct permutations for feedback search.

    The demo has three objects, so a failed first guess costs at most five more
    checks. The cap keeps a misread challenge from turning into a long loop.
    """
    if count < 1:
        raise ValueError("count must be positive")
    if limit < 1:
        raise ValueError("limit must be positive")
    base = tuple(range(count))
    orders = [base]
    for order in itertools.permutations(range(count)):
        if order != base:
            orders.append(order)
        if len(orders) >= limit:
            break
    return orders


def working_image(image_png: bytes, scale: int = DEFAULT_SCALE) -> bytes:
    """Upscale the tiny challenge so the local model can see the line drawings."""
    try:
        with Image.open(BytesIO(image_png)) as image:
            image = image.convert("RGB")
            width, height = image.size
    except (OSError, ValueError) as exc:
        raise ClickVisualError(f"challenge image could not be opened: {exc}") from exc
    if width <= 0 or height <= 0 or width * height > MAX_VISION_PIXELS:
        raise ClickVisualError(f"unsupported challenge size: {width}x{height}")
    scale = max(1, min(int(scale), 8))
    while scale > 1 and width * height * scale * scale > MAX_VISION_PIXELS:
        scale -= 1
    image = image.resize((width * scale, height * scale), Image.Resampling.LANCZOS)
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def locate_objects(image_png: bytes, *, chat: Callable | None = None,
                   timeout: float = 240.0, scale: int = DEFAULT_SCALE) -> list[VisualPoint]:
    """Ask LFM3-VL for the centers of all white drawings in the challenge."""
    caller = chat or backend.chat
    raw = caller(PROMPT, image_png=working_image(image_png, scale), timeout=timeout)
    return parse_objects(raw)

