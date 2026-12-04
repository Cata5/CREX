"""Object detection on ordinary photos with the repository's local checkpoint."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

from PIL import Image


class ObjectDetector:
    def __init__(self, device: str = "cpu") -> None:
        started = perf_counter()
        weights = Path(__file__).resolve().parents[1] / "yolo26n.pt"
        if not weights.is_file():
            raise FileNotFoundError("Put the trusted yolo26n.pt checkpoint in the project root.")
        import torch
        from ultralytics import YOLO

        if device == "cuda:0" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.model = YOLO(str(weights), task="detect")
        self.torch = torch
        self.load_ms = round((perf_counter() - started) * 1000, 2)

    def detect(self, image_png: bytes) -> tuple[list[dict], int | None]:
        with Image.open(BytesIO(image_png), formats=("PNG",)) as source:
            if source.width * source.height > 8_000_000:
                raise ValueError("The image exceeds the eight megapixel limit.")
            image = source.convert("RGB")
        cuda = self.device == "cuda:0"
        if cuda:
            self.torch.cuda.reset_peak_memory_stats(self.device)
        result = self.model.predict(image, device=self.device, verbose=False,
                                    conf=0.25, max_det=100)[0]
        boxes = result.boxes.cpu()
        detections = []
        for label, score, coordinates in zip(boxes.cls.tolist(), boxes.conf.tolist(),
                                             boxes.xyxyn.tolist(), strict=True):
            bounds = [round(min(1.0, max(0.0, x)), 5) for x in coordinates]
            if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
                detections.append({"label": result.names[int(label)],
                                   "confidence": round(score, 4), "xyxy": bounds})
        peak = self.torch.cuda.max_memory_allocated(self.device) if cuda else None
        return detections, peak

    def close(self) -> None:
        self.model = None
        if self.device == "cuda:0":
            self.torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="A local PNG or JPEG photograph")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    try:
        png = BytesIO()
        with Image.open(args.photo, formats=("PNG", "JPEG")) as image:
            if image.width * image.height > 8_000_000:
                raise ValueError("The image exceeds the eight megapixel limit.")
            image.convert("RGB").save(png, "PNG")
        detector = ObjectDetector(args.device)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{error}\n")
    try:
        started = perf_counter()
        detections, peak = detector.detect(png.getvalue())
        print(json.dumps({
            "expert": "YOLO26n", "device": detector.device,
            "coordinate_space": "normalized image xyxy", "detections": detections,
            "load_ms": detector.load_ms, "prediction_ms": round((perf_counter() - started) * 1000, 2),
            "peak_allocated_vram_bytes": peak,
        }, indent=2, allow_nan=False))
    finally:
        detector.close()


if __name__ == "__main__":
    main()
