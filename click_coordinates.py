"""Shared coordinate conversions for click targets.

Every click module speaks normalized image coordinates (0..1 on both axes) and
converts to pixels only through the helpers here, so no caller hardcodes a pixel
position. The spaces, in the order a click travels through them:

* image    - pixels of the PNG the expert saw (original dimensions preserved);
* element  - CSS pixels of the box that displays the image (scaling + offset);
* client   - CSS pixels in the layout viewport (what Playwright's mouse uses);
* document - client plus scroll offset (stable when the page scrolls);
* device   - physical pixels (client times devicePixelRatio).

Scrolling changes client coordinates but not document coordinates; re-measure the
element after any scroll and the normalized point still lands on the same content.
"""

from __future__ import annotations

from typing import Sequence


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def normalize(x_px: float, y_px: float, width: int, height: int) -> tuple[float, float]:
    """Image pixels to normalized coordinates, clamped to the image."""
    _check_size(width, height)
    return round(_clamp01(x_px / width), 6), round(_clamp01(y_px / height), 6)


def to_pixels(nx: float, ny: float, width: int, height: int) -> tuple[int, int]:
    """Normalized coordinates to image pixels (rounded, kept inside the image)."""
    _check_size(width, height)
    x = min(width - 1, max(0, round(_clamp01(nx) * width)))
    y = min(height - 1, max(0, round(_clamp01(ny) * height)))
    return int(x), int(y)


def normalize_box(box: Sequence[float], width: int, height: int) -> list[float]:
    """Pixel xyxy box to normalized xyxy."""
    x0, y0, x1, y1 = box
    nx0, ny0 = normalize(x0, y0, width, height)
    nx1, ny1 = normalize(x1, y1, width, height)
    return [nx0, ny0, nx1, ny1]


def box_center(box: Sequence[float]) -> tuple[float, float]:
    """Center of an xyxy box in the same space as the box."""
    x0, y0, x1, y1 = box
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def image_to_element(nx: float, ny: float, element: dict) -> tuple[float, float]:
    """Normalized image point to client CSS pixels inside a displayed element.

    `element` is a client rectangle {"x", "y", "width", "height"} as returned by
    getBoundingClientRect or Playwright's bounding_box(); the image is stretched to it.
    """
    return (
        round(float(element["x"]) + _clamp01(nx) * float(element["width"]), 2),
        round(float(element["y"]) + _clamp01(ny) * float(element["height"]), 2),
    )


def client_to_document(point: tuple[float, float], scroll_x: float,
                       scroll_y: float) -> tuple[float, float]:
    """Client point to document coordinates (invariant under scrolling)."""
    return round(point[0] + scroll_x, 2), round(point[1] + scroll_y, 2)


def client_to_device(point: tuple[float, float], device_pixel_ratio: float) -> tuple[float, float]:
    """Client CSS pixels to physical device pixels."""
    if device_pixel_ratio <= 0:
        raise ValueError("device_pixel_ratio must be positive")
    return round(point[0] * device_pixel_ratio, 2), round(point[1] * device_pixel_ratio, 2)


def in_viewport(point: tuple[float, float], viewport_width: float,
                viewport_height: float) -> bool:
    """True when a client point lies inside the layout viewport."""
    x, y = point
    return 0.0 <= x <= viewport_width and 0.0 <= y <= viewport_height


def _check_size(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
