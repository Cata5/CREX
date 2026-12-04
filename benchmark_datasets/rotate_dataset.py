r"""Synthetic rotation benchmark with controlled angles and leak-free splits.

Each scene is rendered from one seed: a single object, pointing up, is rotated
clockwise by a known angle and composited on a generated background. A scene belongs
to exactly one split, so train/val/test never share a seed, a background or an image.
Hashes are recorded so duplicate pixels across splits can be detected and rejected.

Usage (from the repository root):

    .venv\Scripts\python.exe -m benchmark_datasets.rotate_dataset \
        --root datasets/rotate/synthetic-v1
    .venv\Scripts\python.exe -m benchmark_datasets.rotate_dataset \
        --counts 240 80 80 --seed 20261204

The module is imported by benchmark_rotate.py and by the unit tests; nothing here
loads a model or touches a browser.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
DEFAULT_ROOT = ROOT / "datasets" / "rotate" / "synthetic-v1"
SPLITS = ("train", "val", "test")
DEFAULT_COUNTS = (240, 80, 80)
RESOLUTIONS = ((240, 240), (320, 240), (320, 320), (360, 360), (480, 360), (512, 512))
FONTS = (
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/georgiab.ttf"),
    Path("C:/Windows/Fonts/consolab.ttf"),
    Path("C:/Windows/Fonts/impact.ttf"),
)
GLYPHS = ("F", "R", "K", "T")
POLYGONS = ("arrow", "pointer", "chevron", "dart", "key")
SHAPES = POLYGONS + ("glyph",)
DISCRETE_ANGLES = (0, 90, 180, 270)


def _font(size: int, rng: Random) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    choices = [path for path in FONTS if path.is_file()]
    if not choices:
        return ImageFont.load_default()
    return ImageFont.truetype(str(rng.choice(choices)), size)


def _scene_angle(rng: Random) -> tuple[float, int]:
    if rng.random() < 0.4:
        angle = float(rng.choice(DISCRETE_ANGLES))
    else:
        angle = round(rng.uniform(0.0, 359.0), 2)
    return angle, int(round(angle / 90.0) * 90) % 360


def _background(rng: Random, width: int, height: int) -> Image.Image:
    top = np.array([rng.randint(18, 120) for _ in range(3)], dtype=np.float32)
    bottom = top + np.array([rng.randint(-30, 30) for _ in range(3)], dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    canvas = top[None, None, :] * (1.0 - ramp) + bottom[None, None, :] * ramp
    canvas = np.repeat(canvas, width, axis=1)
    canvas += np.random.default_rng(rng.randrange(1 << 32)).normal(0.0, 4.0, canvas.shape)
    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(image)
    for _ in range(rng.randint(1, 4)):
        x0, y0 = rng.randint(-width // 3, width), rng.randint(-height // 3, height)
        x1 = x0 + rng.randint(width // 5, width)
        y1 = y0 + rng.randint(height // 5, height)
        shade = rng.randint(0, 40)
        draw.ellipse((x0, y0, x1, y1), fill=(shade, shade, shade))
    return image.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 5.0)))


def _polygon_points(shape: str, size: float, rng: Random) -> list[tuple[float, float]]:
    s = size
    wobble = lambda: rng.uniform(-0.02, 0.02) * s
    if shape == "arrow":
        return [(-0.12 * s + wobble(), 0.42 * s), (0.12 * s + wobble(), 0.42 * s),
                (0.12 * s, 0.02 * s), (0.30 * s, 0.02 * s), (0.0, -0.48 * s),
                (-0.30 * s, 0.02 * s), (-0.12 * s, 0.02 * s)]
    if shape == "pointer":
        return [(0.0, -0.48 * s), (0.34 * s, 0.40 * s), (0.0, 0.24 * s),
                (-0.34 * s, 0.40 * s)]
    if shape == "chevron":
        return [(-0.34 * s, 0.30 * s), (0.0, -0.42 * s), (0.34 * s, 0.30 * s),
                (0.34 * s, 0.06 * s), (0.0, -0.18 * s), (-0.34 * s, 0.06 * s)]
    if shape == "dart":
        return [(0.0, -0.48 * s), (0.24 * s, -0.04 * s), (0.0, 0.16 * s),
                (-0.24 * s, -0.04 * s)]
    if shape == "key":
        return [(-0.10 * s, -0.46 * s), (0.10 * s, -0.46 * s), (0.10 * s, 0.18 * s),
                (0.30 * s, 0.18 * s), (0.30 * s, 0.30 * s), (0.10 * s, 0.30 * s),
                (0.10 * s, 0.46 * s), (-0.10 * s, 0.46 * s), (-0.10 * s, 0.30 * s),
                (-0.26 * s, 0.30 * s), (-0.26 * s, 0.18 * s), (-0.10 * s, 0.18 * s)]
    return []


def _object_layer(shape: str, size: int, rng: Random) -> Image.Image:
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    s = size * 0.86
    cx = cy = size / 2.0
    if shape == "glyph":
        glyph = rng.choice(GLYPHS)
        font = _font(int(size * 0.72), rng)
        draw.text((cx, cy), glyph, font=font, anchor="mm", fill=(255, 255, 255, 255))
    else:
        points = [(cx + x, cy + y) for x, y in _polygon_points(shape, s, rng)]
        hue = rng.random()
        rgb = tuple(int(255 * channel) for channel in _hsv_to_rgb(hue, 0.85, 1.0))
        draw.polygon(points, fill=(*rgb, 255))
        outline = tuple(max(0, channel - 90) for channel in rgb)
        draw.line(points + [points[0]], fill=(*outline, 255),
                  width=max(2, int(size * rng.uniform(0.008, 0.02))), joint="curve")
    if rng.random() < 0.6:
        shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        shadow.paste(layer, (int(size * 0.02), int(size * 0.03)), layer)
        shadow = shadow.filter(ImageFilter.GaussianBlur(size * 0.015))
        return Image.alpha_composite(shadow, layer)
    return layer


def _hsv_to_rgb(hue: float, saturation: float, value: float) -> tuple[float, float, float]:
    index = int(hue * 6.0) % 6
    fraction = hue * 6.0 - int(hue * 6.0)
    p = value * (1.0 - saturation)
    q = value * (1.0 - saturation * fraction)
    t = value * (1.0 - saturation * (1.0 - fraction))
    return ((value, t, p), (q, value, p), (p, value, t),
            (p, q, value), (t, p, value), (value, p, q))[index]


def render_scene(seed: int) -> tuple[Image.Image, dict]:
    """Render one labelled scene. The seed alone determines every pixel."""
    rng = Random(seed)
    width, height = rng.choice(RESOLUTIONS)
    shape = rng.choice(SHAPES)
    angle, discrete = _scene_angle(rng)
    image = _background(rng, width, height)

    side = min(width, height)
    layer = _object_layer(shape, side, rng)
    rotated = layer.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=False)
    image.paste(rotated, ((width - side) // 2, (height - side) // 2), rotated)

    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 0.8)))
    if rng.random() < 0.5:
        array = np.asarray(image, dtype=np.float32)
        array *= rng.uniform(0.82, 1.08)
        image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), "RGB")

    label = {
        "shape": shape,
        "kind": ("glyph" if shape == "glyph" else
                 "ambiguous" if shape == "key" else "directional"),
        "angle_deg": round(angle, 2),
        "discrete_deg": discrete,
        "width": width,
        "height": height,
        "seed": seed,
    }
    return image, label


def build_dataset(root: Path = DEFAULT_ROOT, counts: tuple[int, int, int] = DEFAULT_COUNTS,
                  seed: int = 20261204, force: bool = False) -> dict:
    """Render the three splits and write images plus labels.csv and dataset.json."""
    root = Path(root)
    if root.exists() and any(root.iterdir()) and not force:
        manifest = root / "dataset.json"
        if manifest.is_file():
            return json.loads(manifest.read_text(encoding="utf-8"))
        raise FileExistsError(f"{root} already contains files; pass force=True to rebuild")

    total = sum(counts)
    if total < 3 or any(count < 1 for count in counts):
        raise ValueError("each split needs at least one scene")
    rng = Random(seed)
    scene_seeds = rng.sample(range(1, 1 << 31), total)

    offsets = (0, counts[0], counts[0] + counts[1])
    rows: list[dict] = []
    hashes: dict[str, str] = {}
    for split, offset, count in zip(SPLITS, offsets, counts, strict=True):
        directory = root / split
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            scene_seed = scene_seeds[offset + index]
            image, label = render_scene(scene_seed)
            relative = Path(split) / f"{split}-{index:04d}-{scene_seed}.png"
            destination = root / relative
            image.save(destination, "PNG", optimize=True)
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            if digest in hashes:
                raise RuntimeError(f"duplicate image across splits: {relative} and {hashes[digest]}")
            hashes[digest] = str(relative)
            rows.append({
                "path": relative.as_posix(),
                "split": split,
                "shape": label["shape"],
                "kind": label["kind"],
                "angle_deg": label["angle_deg"],
                "discrete_deg": label["discrete_deg"],
                "width": label["width"],
                "height": label["height"],
                "seed": scene_seed,
                "sha256": digest,
            })

    with (root / "labels.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "root": str(root.resolve()),
        "seed": seed,
        "counts": dict(zip(SPLITS, counts, strict=True)),
        "shapes": list(SHAPES),
        "resolutions": [list(item) for item in RESOLUTIONS],
        "images": len(rows),
        "splits": {split: sum(row["split"] == split for row in rows) for split in SPLITS},
    }
    (root / "dataset.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_labels(root: Path = DEFAULT_ROOT, split: str | None = None) -> list[dict]:
    root = Path(root)
    with (root / "labels.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["angle_deg"] = float(row["angle_deg"])
        row["discrete_deg"] = int(row["discrete_deg"])
        row["width"] = int(row["width"])
        row["height"] = int(row["height"])
        row["seed"] = int(row["seed"])
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


def angle_error(predicted: float, expected: float) -> float:
    """Smallest absolute difference on the circle, in degrees."""
    return abs((predicted - expected + 180.0) % 360.0 - 180.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--counts", type=int, nargs=3, default=DEFAULT_COUNTS,
                        metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = build_dataset(args.root, tuple(args.counts), args.seed, args.force)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
