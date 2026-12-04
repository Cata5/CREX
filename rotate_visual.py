"""Coarse visual upright estimate for rotation challenges.

The geometric rotation expert is excellent for synthetic arrows but a natural
drawing or photograph has no single low-level tip to follow. This module builds a
four-panel contact sheet (0/90/180/270 degrees) and asks the local LFM3-VL model
which panel is upright. It returns a coarse angle only; the browser adapter checks
that angle and nearby 15-degree detents against the page's own feedback.

Model inference lives here, not in the browser adapter.
"""

from __future__ import annotations

from io import BytesIO
import json
from time import perf_counter
from typing import Any

from PIL import Image, ImageDraw, ImageOps

import backend


PANEL_ANGLES = (0.0, 90.0, 180.0, 270.0)
PANEL_LETTERS = "ABCD"
PROMPT = """This is an authorized rotation-captcha example. The same image is shown in four panels, each rotated clockwise by a different amount. Exactly one panel shows the object in its natural upright pose (for an animal: standing on its legs, back level, head raised; for an object: its usual orientation). Choose that panel.

Reply with JSON only:
{{"panel": "A"|"B"|"C"|"D", "confidence": <0..1>, "rationale": "<one short sentence>"}}"""


def _sheet(image_png: bytes) -> bytes:
    base = Image.open(BytesIO(image_png)).convert("RGB")
    side = max(base.size)
    base = ImageOps.pad(base, (side, side), color="white", centering=(0.5, 0.5))
    panel = base.resize((236, 236), Image.LANCZOS)
    sheet = Image.new("RGB", (512, 552), "white")
    draw = ImageDraw.Draw(sheet)
    for index, angle in enumerate(PANEL_ANGLES):
        x = 12 + (index % 2) * 250
        y = 12 + (index // 2) * 270
        sheet.paste(panel.rotate(-angle, expand=False, fillcolor="white"), (x, y))
        draw.text((x + 8, y + 240), f"{PANEL_LETTERS[index]}  ({int(angle)} deg)", fill="black")
    buffer = BytesIO()
    sheet.save(buffer, "PNG")
    return buffer.getvalue()


def parse_panel_reply(raw: str) -> dict[str, Any]:
    """Parse the model's panel reply, tolerating prose around the JSON object."""
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("vision reply had no JSON object")
    value = json.loads(raw[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("vision reply was not an object")
    panel = str(value.get("panel", "")).strip().upper()
    if panel not in PANEL_LETTERS:
        raise ValueError(f"unknown panel {panel!r}")
    confidence = float(value.get("confidence", 0.5))
    return {
        "panel": panel,
        "angle": PANEL_ANGLES[PANEL_LETTERS.index(panel)],
        "confidence": max(0.0, min(1.0, confidence)),
        "rationale": str(value.get("rationale", ""))[:240],
    }


def candidate_angles(coarse: float, step: float = 15.0) -> list[float]:
    """Coarse estimate plus nearby detents, nearest first, deduplicated.

    A quadrant can be up to 45 degrees from the true detent (for example 45
    degrees is 45 away from both 0 and 90). Three steps in each direction is
    therefore the smallest symmetric window that reaches every 15-degree
    heading; two steps only covered the cardinal neighbourhoods.
    """
    offsets = (0.0, -step, step, -2 * step, 2 * step, -3 * step, 3 * step)
    seen: set[float] = set()
    ordered: list[float] = []
    for offset in offsets:
        angle = round((coarse + offset) % 360.0, 3)
        if angle not in seen:
            seen.add(angle)
            ordered.append(angle)
    return ordered


def coarse_upright(image_png: bytes, timeout: float = 240.0,
                   base_angle: float = 0.0) -> tuple[float | None, dict[str, Any]]:
    """Return an absolute target angle and metadata, or (None, error metadata)."""
    started = perf_counter()
    try:
        sheet = _sheet(image_png)
        raw = backend.chat(PROMPT, image_png=sheet, timeout=timeout)
        parsed = parse_panel_reply(raw)
        target = round((base_angle + parsed["angle"]) % 360.0, 3)
        return target, {
            "method": "lfm3-vl-panel",
            "panel": parsed["panel"],
            "panel_angle": parsed["angle"],
            "confidence": parsed["confidence"],
            "rationale": parsed["rationale"],
            "latency_ms": round((perf_counter() - started) * 1000.0, 2),
        }
    except Exception as error:
        return None, {
            "method": "lfm3-vl-panel",
            "error": f"{type(error).__name__}: {error}",
            "latency_ms": round((perf_counter() - started) * 1000.0, 2),
        }
