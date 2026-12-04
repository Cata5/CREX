r"""Run the Click Expert on the controlled synthetic benchmark and score it.

    .venv\Scripts\python.exe demo\click_demo.py                 # 8 seeds per kind
    .venv\Scripts\python.exe demo\click_demo.py --seeds 40 --no-vision

Scenes are rendered by `click_dataset` with exact ground truth (object boxes and the
valid click centres for each target). Each scene is solved with the shared YOLO
detector, and LFM3-VL is consulted only for targets the classical localizer cannot
resolve. Predictions are scored in pixels against the ground truth, and every
predicted point is round-tripped through the displayed-element coordinate mapping
(scale, offset, device pixel ratio) to confirm the conversions are consistent.

Outputs under runs/click: benchmark/ (PNG scenes and labels.json), overlays/ (boxes,
predicted points and status drawn over each scene) and results.json. The benchmark
is synthetic; no third-party page is contacted or interacted with.
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw

import click_coordinates as coords
from benchmark_datasets.click_dataset import KINDS, build_benchmark
from click_expert import ClickExpert
from demo.summary import summarize
from expert_models import release_models

ARTIFACTS = ROOT / "runs" / "click"
PIXEL_TOLERANCE = 6.0  # predicted centre must land within this many image pixels
# Simulated page layout: the image is shown at 80% scale, offset inside the page at a
# device pixel ratio of 2, so the coordinate mapping is exercised on every run.
ELEMENT_RECT = {"x": 40.0, "y": 30.0}
ELEMENT_SCALE = 0.8
DEVICE_PIXEL_RATIO = 2.0
COLORS = {"success": (34, 197, 94), "ambiguous": (245, 158, 11), "other": (239, 68, 68)}


def _element_rect(width: int, height: int) -> dict:
    return {**ELEMENT_RECT, "width": round(width * ELEMENT_SCALE, 2),
            "height": round(height * ELEMENT_SCALE, 2)}


def _score(label: dict, result: dict) -> tuple[str, list[str]]:
    """Return (outcome, problems) for one scene against its exact ground truth."""
    width, height = label["image_size"]
    expected_status = "ambiguous" if label["kind"] == "ambiguous" else "success"
    problems: list[str] = []
    if result["status"] != expected_status:
        problems.append(f"status {result['status']} != {expected_status}")

    points = result["predicted_points"]
    targets = label["targets"]
    if label["kind"] == "ambiguous":
        # Every valid candidate must be reported, not just one of them.
        needed = [tuple(center) for target in targets for center in target["valid_centers"]]
        reported = [(p["x"] * width, p["y"] * height) for p in points]
        for center in needed:
            if not any(_close(center, got) for got in reported):
                problems.append(f"candidate {center} not reported")
    else:
        ordered = sorted(points, key=lambda p: p["order"])
        if len(ordered) != len(targets):
            problems.append(f"{len(ordered)} points for {len(targets)} targets")
        for target, point in zip(targets, ordered):
            got = (point["x"] * width, point["y"] * height)
            if not any(_close(tuple(center), got) for center in target["valid_centers"]):
                problems.append(f"{target['text']} missed at {tuple(round(v, 1) for v in got)}")

    for point in points:
        if "client" not in point:
            problems.append("predicted point missing element coordinates")
            continue
        element = _element_rect(width, height)
        back = coords.image_to_element(point["x"], point["y"], element)
        if max(abs(back[0] - point["client"]["x"]), abs(back[1] - point["client"]["y"])) > 0.05:
            problems.append("client coordinates do not round-trip")
        device = coords.client_to_device((point["client"]["x"], point["client"]["y"]),
                                         DEVICE_PIXEL_RATIO)
        if abs(device[0] - point["client"]["x"] * DEVICE_PIXEL_RATIO) > 0.05:
            problems.append("device coordinates inconsistent with pixel ratio")
    return ("passed" if not problems else "failed"), problems


def _close(expected: tuple[float, float], got: tuple[float, float]) -> bool:
    return abs(expected[0] - got[0]) <= PIXEL_TOLERANCE and abs(expected[1] - got[1]) <= PIXEL_TOLERANCE


def _overlay(scene: Image.Image, label: dict, result: dict, outcome: str, path: Path) -> None:
    canvas = scene.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for obj in label["objects"]:
        draw.rectangle(obj["box"], outline=(148, 163, 184), width=1)
    colour = COLORS.get(result["status"], COLORS["other"])
    width, height = canvas.size
    for point in result["predicted_points"]:
        x, y = point["x"] * width, point["y"] * height
        draw.line([(x - 9, y), (x + 9, y)], fill=colour, width=2)
        draw.line([(x, y - 9), (x, y + 9)], fill=colour, width=2)
        draw.text((x + 10, y - 12), f"{point['order'] + 1}", fill=colour)
    draw.rectangle([0, 0, width, 16], fill=(15, 23, 42))
    draw.text((4, 3), f"{outcome} | {result['status']} | {label['instruction']}"[:120],
              fill=(248, 250, 252))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, "PNG")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=8, help="scenes per kind")
    parser.add_argument("--device", default="cuda:0", help="YOLO device (cpu or cuda:0)")
    parser.add_argument("--no-vision", action="store_true",
                        help="never escalate to LFM3-VL, even for unresolved targets")
    args = parser.parse_args()

    labels = build_benchmark(ARTIFACTS / "benchmark", range(args.seeds), KINDS)
    expert = ClickExpert(use_detector=True, device=args.device)
    try:
        import torch
        cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    except ImportError:
        torch, cuda = None, False
    attempts, rows, peak_vram_mb = [], [], None
    for label in labels:
        png_path = ARTIFACTS / "benchmark" / label["file"]
        image_png = png_path.read_bytes()
        width, height = label["image_size"]
        started = perf_counter()
        result = expert.solve(image_png, label["instruction"], controlled=True,
                              allow_vision=not args.no_vision,
                              element_rect=_element_rect(width, height),
                              device_pixel_ratio=DEVICE_PIXEL_RATIO).to_dict()
        wall_ms = (perf_counter() - started) * 1000
        if cuda:  # the detector resets peak stats per call, so keep the running maximum
            scene_mb = torch.cuda.max_memory_allocated(args.device) / 2**20
            peak_vram_mb = round(max(peak_vram_mb or 0.0, scene_mb), 1)
        outcome, problems = _score(label, result)
        _overlay(Image.open(png_path), label, result, outcome,
                 ARTIFACTS / "overlays" / f"{label['kind']}-{label['seed']:04d}.png")
        attempts.append({"category": label["kind"], "instruction": label["instruction"],
                         "prediction": result["status"], "outcome": outcome,
                         "route_ms": None, "predict_ms": wall_ms})
        rows.append({"file": label["file"], "instruction": label["instruction"],
                     "status": result["status"], "outcome": outcome, "problems": problems,
                     "model_used": result["model_used"],
                     "confidence": result["confidence"],
                     "execution_time_ms": result["execution_time_ms"]})
        print(f"{outcome:6} {result['status']:11} {label['file']:20} "
              f"{result['execution_time_ms']:8.1f} ms  {'; '.join(problems)}")

    release_models()

    summary = summarize(attempts)
    summary["peak_vram_mb"] = peak_vram_mb
    summary["vision_escalation"] = "disabled" if args.no_vision else "on unresolved targets"
    summary["device"] = args.device if cuda else "cpu"
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "results.json").write_text(
        json.dumps({"summary": summary, "scenes": rows}, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("attempts", "passed", "accuracy",
                                              "per_category", "mean_predict_ms",
                                              "peak_vram_mb")}, indent=2))
    return 0 if summary["passed"] == summary["attempts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
