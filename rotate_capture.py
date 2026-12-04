"""Screenshot capture shared by the rotation demo and its integration test.

The browser viewport is the unit of capture: Playwright's own screenshot is the
primary path because it is pixel-exact for the content area under any DPR. The
PyAutoGUI path exists for real desktop sessions and is used only when explicitly
requested; it crops the browser viewport out of a full-screen grab using the same
viewport metrics as browser/pointer_controller.py.

Both paths return PNG bytes in the browser's viewport coordinate system, which is what
RotateCaptchaExpert expects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from time import perf_counter

from PIL import Image


@dataclass
class Capture:
    png: bytes
    method: str
    viewport: dict
    region: list[int] | None = None
    scale: float = 1.0
    latency_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "viewport": self.viewport,
            "region": self.region,
            "scale": self.scale,
            "latency_ms": self.latency_ms,
            "warnings": self.warnings,
            "bytes": len(self.png),
        }


def _png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def _metrics(page, controller=None) -> dict:
    if controller is not None:
        return controller.observe().as_dict()
    return page.evaluate("""() => ({
        inner_width: window.innerWidth,
        inner_height: window.innerHeight,
        visual_width: window.visualViewport ? window.visualViewport.width : window.innerWidth,
        visual_height: window.visualViewport ? window.visualViewport.height : window.innerHeight,
        zoom: window.visualViewport ? window.visualViewport.scale : 1,
        visual_offset_left: window.visualViewport ? window.visualViewport.offsetLeft : 0,
        visual_offset_top: window.visualViewport ? window.visualViewport.offsetTop : 0,
        scroll_x: window.scrollX,
        scroll_y: window.scrollY,
        device_pixel_ratio: window.devicePixelRatio,
        screen_x: window.screenX,
        screen_y: window.screenY,
        outer_width: window.outerWidth,
        outer_height: window.outerHeight
    })""")


def _desktop_capture(metrics: dict) -> tuple[bytes, list[int], float, list[str]]:
    import pyautogui

    warnings: list[str] = []
    shot = pyautogui.screenshot()
    logical = pyautogui.size()
    scale = shot.width / max(1, logical.width)
    if abs(scale - metrics["device_pixel_ratio"]) > 0.05:
        warnings.append(f"desktop scale {scale:.3f} differs from DPR {metrics['device_pixel_ratio']}")
    chrome = max(0.0, metrics["outer_height"] - metrics["inner_height"])
    left = metrics["screen_x"] * scale
    top = (metrics["screen_y"] + chrome) * scale
    width = min(metrics["visual_width"] * metrics["zoom"] * scale, shot.width - left)
    height = min(metrics["visual_height"] * metrics["zoom"] * scale, shot.height - top)
    region = [int(round(left)), int(round(top)), int(round(left + width)), int(round(top + height))]
    if width < 16 or height < 16:
        raise RuntimeError("the browser viewport is outside the desktop capture")
    image = shot.crop(tuple(region))
    if abs(image.width - metrics["inner_width"] * scale) > 0.25 * image.width:
        warnings.append("desktop crop width differs from the viewport by more than 25%")
    return _png(image), region, scale, warnings


def capture_viewport(page, controller=None, prefer_desktop: bool = False) -> Capture:
    """Capture the visible viewport as PNG, with a PyAutoGUI path when requested."""
    started = perf_counter()
    metrics = _metrics(page, controller)
    warnings: list[str] = []
    if prefer_desktop:
        try:
            png, region, scale, warnings = _desktop_capture(metrics)
            return Capture(png, "pyautogui", metrics, region, scale,
                           round((perf_counter() - started) * 1000, 2), warnings)
        except Exception as error:
            warnings.append(f"desktop capture unavailable: {type(error).__name__}: {error}")
    png = page.screenshot(type="png")
    return Capture(png, "playwright", metrics, None, metrics["device_pixel_ratio"],
                   round((perf_counter() - started) * 1000, 2), warnings)
