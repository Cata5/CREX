"""Shared image helpers for captcha adapters and the OCR expert.

Captcha widgets do not all hand over clean PNGs: MTCaptcha embeds a GIF, some pages
serve JPEG, and OCR accuracy improves when the same pretrained model sees a few cheap
channel/contrast variants. This module only normalises and re-renders pixels; it never
runs a model, so it is safe to use from browser adapters and from pytest/unittest.
"""

from io import BytesIO

from PIL import Image, ImageOps


def to_png(image_bytes: bytes) -> bytes:
    """Decode any Pillow-readable image (GIF, JPEG, WebP, PNG...) into plain RGB PNG."""
    with Image.open(BytesIO(image_bytes)) as image:
        rgb = image.convert("RGB")
    buffer = BytesIO()
    rgb.save(buffer, format="PNG")
    return buffer.getvalue()


def ocr_variants(image_png: bytes, scale: int = 2) -> list[tuple[str, bytes]]:
    """Return named, upscaled PNG variants that help the pretrained OCR model read
    low-contrast or colour-clipped challenge images. The first item is the primary."""
    with Image.open(BytesIO(image_png)) as image:
        rgb = image.convert("RGB")
    rgb.info.pop("transparency", None)
    gray = rgb.convert("L")
    red, green, blue = rgb.split()
    value = rgb.convert("HSV").split()[2]
    channels = [
        ("gray", gray),
        ("rgb", rgb),
        ("red", red),
        ("value", value),
        ("contrast", ImageOps.autocontrast(gray)),
    ]
    variants: list[tuple[str, bytes]] = []
    for name, channel in channels:
        if scale != 1:
            channel = channel.resize(
                (channel.width * scale, channel.height * scale), Image.LANCZOS
            )
        if channel.mode != "RGB":
            channel = channel.convert("RGB")
        buffer = BytesIO()
        channel.save(buffer, format="PNG")
        variants.append((name, buffer.getvalue()))
    return variants
