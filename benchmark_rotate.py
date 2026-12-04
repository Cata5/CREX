r"""Benchmark RotateCaptchaExpert on the synthetic, labeled rotation benchmark.

Reports orientation accuracy (continuous MAE and within 5/10 degrees), discrete
accuracy, calibration (ECE), coverage, latency and peak VRAM. The dataset is
generated with leak-free splits by benchmark_datasets/rotate_dataset.py.

Examples (repository root):

    .venv\Scripts\python.exe benchmark_rotate.py --device cpu
    .venv\Scripts\python.exe benchmark_rotate.py --device cuda:0 --no-detector
    .venv\Scripts\python.exe benchmark_rotate.py --vision --limit 20

The output is machine-readable JSON plus a short Markdown summary. Vision escalation
is opt-in; when enabled it calls the configured local LFM3-VL server only for samples
whose geometric confidence is below the threshold.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from benchmark_datasets.rotate_dataset import (
    DEFAULT_ROOT,
    angle_error,
    build_dataset,
    load_labels,
)
from rotate_expert import RotateCaptchaExpert, signed_rotation


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return round(ordered[index], 2)


def _ece(records: list[dict], bins: int = 10) -> float:
    usable = [record for record in records if record["kind"] == "directional"]
    if not usable:
        return 0.0
    total = len(usable)
    error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        bucket = [record for record in usable
                  if low <= record["confidence"] < high or (index == bins - 1 and record["confidence"] == 1.0)]
        if not bucket:
            continue
        accuracy = sum(record["correct"] for record in bucket) / len(bucket)
        confidence = mean(record["confidence"] for record in bucket)
        error += abs(accuracy - confidence) * len(bucket) / total
    return round(error, 4)


def _metric_block(records: list[dict]) -> dict:
    if not records:
        return {"count": 0}
    errors = [record["error_deg"] for record in records]
    accepted = [record for record in records if record["status"] == "success"]
    accepted_errors = [record["error_deg"] for record in accepted]
    return {
        "count": len(records),
        "accepted": len(accepted),
        "coverage": round(len(accepted) / len(records), 4),
        "mae_accepted_deg": round(mean(accepted_errors), 2) if accepted_errors else None,
        "within_5_deg": round(sum(value <= 5 for value in accepted_errors) / len(accepted_errors), 4)
        if accepted_errors else None,
        "within_10_deg": round(sum(value <= 10 for value in accepted_errors) / len(accepted_errors), 4)
        if accepted_errors else None,
        "mae_all_deg": round(mean(errors), 2),
        "errors_deg": [round(value, 2) for value in errors],
    }


def evaluate(expert: RotateCaptchaExpert, rows: list[dict], root: Path,
             allow_vision: bool = False) -> list[dict]:
    records: list[dict] = []
    for row in rows:
        image = (root / row["path"]).read_bytes()
        started = perf_counter()
        result = expert.solve("Rotate the object upright", image, allow_vision=allow_vision)
        wall_ms = round((perf_counter() - started) * 1000, 2)
        orientation = result.orientation
        error = angle_error(orientation, row["angle_deg"]) if orientation is not None else 180.0
        predicted_discrete = (int(round((orientation or 0.0) / 90.0)) * 90) % 360
        records.append({
            "path": row["path"],
            "shape": row["shape"],
            "kind": row["kind"],
            "true_deg": row["angle_deg"],
            "discrete_deg": row["discrete_deg"],
            "predicted_deg": orientation,
            "required_rotation_deg": result.required_rotation,
            "signed_rotation_deg": signed_rotation(result.orientation or 0.0),
            "predicted_discrete_deg": predicted_discrete,
            "error_deg": round(float(error), 3),
            "status": result.status,
            "confidence": result.confidence,
            "correct": bool(error <= 10.0),
            "model": result.model_used,
            "latency_ms": result.latency_ms,
            "wall_ms": wall_ms,
            "details": result.details,
        })
    return records


def summarize(records: list[dict], manifest: dict, args) -> dict:
    directional = [record for record in records if record["kind"] == "directional"]
    accepted_directional = [record for record in directional if record["status"] == "success"]
    discrete = [record for record in accepted_directional
                if abs(record["true_deg"] - record["discrete_deg"]) < 0.01]
    per_shape: dict[str, dict] = {}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record["shape"]].append(record)
    for shape, values in sorted(grouped.items()):
        per_shape[shape] = _metric_block(values)

    latencies = [record["latency_ms"] for record in records]
    wall = [record["wall_ms"] for record in records]
    vram = None
    if args.device.startswith("cuda"):
        try:
            import torch

            vram = {
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(args.device)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(args.device)),
                "total_bytes": int(torch.cuda.get_device_properties(args.device).total_memory),
            }
        except Exception as error:
            vram = {"error": f"{type(error).__name__}: {error}"}

    return {
        "expert": "rotate",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": manifest,
        "split": args.split,
        "device": args.device,
        "detector": not args.no_detector,
        "vision_escalation": args.vision,
        "metrics": {
            "directional": _metric_block(directional),
            "all_shapes": _metric_block(records),
            "selective": {
                "threshold": 0.5,
                "accepted": len(accepted_directional),
                "coverage": round(len(accepted_directional) / len(directional), 4) if directional else 0.0,
                "accuracy_within_10_deg": round(
                    sum(record["correct"] for record in accepted_directional) / len(accepted_directional), 4
                ) if accepted_directional else None,
            },
            "discrete_accuracy": round(
                sum(record["predicted_discrete_deg"] == record["discrete_deg"] for record in discrete)
                / len(discrete), 4
            ) if discrete else None,
            "ece_10_bins": _ece(records),
            "latency_ms": {
                "mean": round(mean(latencies), 2) if latencies else 0.0,
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
                "max": round(max(latencies), 2) if latencies else 0.0,
                "wall_mean": round(mean(wall), 2) if wall else 0.0,
            },
            "peak_vram": vram,
        },
        "per_shape": per_shape,
        "failures": [
            {"path": record["path"], "shape": record["shape"],
             "true_deg": record["true_deg"], "predicted_deg": record["predicted_deg"],
             "status": record["status"], "error_deg": record["error_deg"],
             "confidence": record["confidence"]}
            for record in records
            if not record["correct"] and record["kind"] == "directional"
        ],
    }


def render_markdown(report: dict) -> str:
    metrics = report["metrics"]
    directional = metrics["directional"]
    selective = metrics["selective"]
    lines = [
        "# RotateCaptchaExpert benchmark",
        "",
        f"Split: {report['split']} | device: {report['device']} | detector: {report['detector']} | "
        f"vision escalation: {report['vision_escalation']}",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| images | {metrics['all_shapes']['count']} |",
        f"| directional coverage | {directional['coverage']} |",
        f"| directional MAE (accepted) | {directional['mae_accepted_deg']} deg |",
        f"| directional within 5 deg | {directional['within_5_deg']} |",
        f"| directional within 10 deg | {directional['within_10_deg']} |",
        f"| selective accuracy at 0.5 | {selective['accuracy_within_10_deg']} |",
        f"| discrete accuracy | {metrics['discrete_accuracy']} |",
        f"| ECE (10 bins) | {metrics['ece_10_bins']} |",
        f"| latency p50 / p95 | {metrics['latency_ms']['p50']} / {metrics['latency_ms']['p95']} ms |",
        f"| peak VRAM | {(metrics['peak_vram'] or {}).get('peak_allocated_bytes')} bytes |",
        "",
        "## Per shape",
        "",
        "| shape | count | accepted | MAE accepted | within 10 deg |",
        "|---|---:|---:|---:|---:|",
    ]
    for shape, block in report["per_shape"].items():
        lines.append(f"| {shape} | {block['count']} | {block.get('accepted', 0)} | "
                     f"{block.get('mae_accepted_deg')} | {block.get('within_10_deg')} |")
    if report["failures"]:
        lines.extend(["", "## Directional failures", ""])
        for failure in report["failures"]:
            lines.append(f"- {failure['shape']} {failure['true_deg']} -> {failure['predicted_deg']} "
                         f"({failure['status']}, conf {failure['confidence']}): {failure['path']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--no-detector", action="store_true")
    parser.add_argument("--vision", action="store_true",
                        help="allow LFM3-VL escalation for low-confidence samples")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/rotate_benchmark"))
    args = parser.parse_args()

    if not (args.data / "labels.csv").is_file():
        print(f"building {args.data} ...")
        build_dataset(args.data)
    manifest = json.loads((args.data / "dataset.json").read_text(encoding="utf-8"))
    rows = load_labels(args.data, args.split)
    if args.limit:
        rows = rows[: args.limit]
    expert = RotateCaptchaExpert(use_detector=not args.no_detector, device=args.device)
    if rows and not args.no_detector:  
        expert.solve("Rotate the object upright", (args.data / rows[0]["path"]).read_bytes())
    records = evaluate(expert, rows, args.data, allow_vision=args.vision)
    report = summarize(records, manifest, args)
    report["predictions"] = records

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    (args.output / "report.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("split", "metrics", "per_shape")},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
