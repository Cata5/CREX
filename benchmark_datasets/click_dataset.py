"""Synthetic, organizer-controlled click benchmark with exact ground truth.

Each scene is rendered from one seed: coloured shapes on a low-saturation noisy
background, one instruction, and the pixel centre of every valid answer. Three kinds:

* single    - one unambiguous target among distractors;
* ordered   - two targets that must be clicked in the order the instruction gives;
* ambiguous - two identical targets, so either centre is a correct answer.

Scenes are marked ``controlled: true``; only controlled scenes may receive predicted
target points from the expert. Nothing here loads a model or opens a browser.

Run it through the demo, which renders a set and scores the expert against it:

    .venv\\Scripts\\python.exe demo\\click_demo.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageDraw

COLORS = {
    "red": (215, 35, 35),
    "green": (35, 165, 70),
    "blue": (35, 85, 215),
    "yellow": (235, 205, 35),
    "purple": (135, 45, 165),
    "orange": (245, 135, 25),
}
SHAPES = ("circle", "square", "triangle", "star")
KINDS = ("single", "ordered", "ambiguous")
IMAGE_SIZE = (480, 320)
GRID = (4, 3)  # columns, rows; one object per cell keeps shapes from overlapping
MIN_SIZE, MAX_SIZE = 44, 66


def _background(rng: Random, width: int, height: int) -> Image.Image:
    base = rng.randint(196, 232)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, 9, (height, width))
    gray = np.clip(base + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(np.stack([gray, gray, gray], axis=-1), "RGB")
    draw = ImageDraw.Draw(image)
    for _ in range(14):
        tone = rng.randint(150, 200)
        draw.line(
            [(rng.randrange(width), rng.randrange(height)),
             (rng.randrange(width), rng.randrange(height))],
            fill=(tone, tone, tone), width=rng.randint(1, 3),
        )
    return image


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, center: tuple[float, float],
                size: float, color: tuple[int, int, int]) -> list[float]:
    """Draw one shape and return the bounding box of the painted pixels."""
    cx, cy = center
    half = size / 2.0
    if shape == "circle":
        extent = [cx - half, cy - half, cx + half, cy + half]
        draw.ellipse(extent, fill=color)
    elif shape == "square":
        side = half * 0.9
        extent = [cx - side, cy - side, cx + side, cy + side]
        draw.rectangle(extent, fill=color)
    elif shape == "triangle":
        points = [(cx, cy - half), (cx + half, cy + half), (cx - half, cy + half)]
        draw.polygon(points, fill=color)
        extent = _extent(points)
    elif shape == "star":
        points = []
        for index in range(10):
            radius = half if index % 2 == 0 else half * 0.45
            angle = -math.pi / 2 + index * math.pi / 5
            points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
        draw.polygon(points, fill=color)
        extent = _extent(points)
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return extent


def _extent(points: list[tuple[float, float]]) -> list[float]:
    xs, ys = zip(*points)
    return [min(xs), min(ys), max(xs), max(ys)]


def _plan(rng: Random, kind: str) -> tuple[list[dict], list[dict], str]:
    """Choose objects, target specs and instruction for a kind.

    Distractors never reuse a target's (colour, shape) pair, and they prefer near
    misses that share one attribute with a target, which makes the task harder.
    """
    pairs = [(color, shape) for color in COLORS for shape in SHAPES]
    rng.shuffle(pairs)
    first = pairs[0]
    if kind == "ordered":
        second = next(p for p in pairs[1:] if p[0] != first[0] and p[1] != first[1])
        targets = [first, second]
        instruction = (f"Click the {first[0]} {first[1]}, then the "
                       f"{second[0]} {second[1]}.")
    else:
        targets = [first]
        instruction = f"Click the {first[0]} {first[1]}."
    if kind == "ambiguous":
        targets = [first, first]  # two identical objects: either one is correct

    others = [p for p in pairs if p not in targets]
    colors = {t[0] for t in targets}
    shapes = {t[1] for t in targets}
    near = [p for p in others if p[0] in colors or p[1] in shapes]
    distractors = (near + [p for p in others if p not in near])[:3]

    objects = [{"color": c, "shape": s, "role": "target"} for c, s in targets]
    objects += [{"color": c, "shape": s, "role": "distractor"} for c, s in distractors]
    specs = [{"color": c, "shape": s, "text": f"the {c} {s}"}
             for c, s in dict.fromkeys(targets)]
    rng.shuffle(objects)
    return objects, specs, instruction


def render_scene(seed: int, kind: str = "single") -> tuple[Image.Image, dict]:
    """Render one controlled scene and its ground-truth label."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rng = Random(f"click:{kind}:{seed}")
    width, height = IMAGE_SIZE
    objects, target_specs, instruction = _plan(rng, kind)
    cells = [(column, row) for column in range(GRID[0]) for row in range(GRID[1])]
    rng.shuffle(cells)
    cell_w, cell_h = width / GRID[0], height / GRID[1]
    image = _background(rng, width, height)
    draw = ImageDraw.Draw(image)
    records = []
    for spec, cell in zip(objects, cells):
        size = rng.uniform(MIN_SIZE, MAX_SIZE)
        center = (cell[0] * cell_w + cell_w / 2 + rng.uniform(-0.12, 0.12) * cell_w,
                  cell[1] * cell_h + cell_h / 2 + rng.uniform(-0.12, 0.12) * cell_h)
        extent = _draw_shape(draw, spec["shape"], center, size, COLORS[spec["color"]])
        box = [round(v) for v in extent]
        records.append({"color": spec["color"], "shape": spec["shape"], "role": spec["role"],
                        "box": box,
                        "center": [round((box[0] + box[2]) / 2, 2),
                                   round((box[1] + box[3]) / 2, 2)]})

    targets = []
    for order, spec in enumerate(target_specs):
        valid = [r["center"] for r in records
                 if r["role"] == "target" and r["color"] == spec["color"]
                 and r["shape"] == spec["shape"]]
        targets.append({**spec, "valid_centers": valid, "order": order})
    label = {
        "seed": seed,
        "kind": kind,
        "controlled": True,
        "instruction": instruction,
        "ordered": kind == "ordered",
        "image_size": [width, height],
        "objects": records,
        "targets": targets,
    }
    return image, label


def build_benchmark(root: Path, seeds: range, kinds: tuple[str, ...] = KINDS) -> list[dict]:
    """Write PNG scenes and labels.json under root; returns the label records."""
    root.mkdir(parents=True, exist_ok=True)
    labels = []
    for kind in kinds:
        for seed in seeds:
            image, label = render_scene(seed, kind)
            name = f"{kind}-{seed:04d}.png"
            image.save(root / name, "PNG")
            labels.append({**label, "file": name})
    (root / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return labels
