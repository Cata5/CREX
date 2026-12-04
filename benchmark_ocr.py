r"""Benchmark the OCR expert on the live demo page and on synthetic/local data.

By default it first solves https://2captcha.com/demo/normal end to end: Chromium
opens, the captcha image is read by the routed OCR expert, and the text is typed into
the form, so you can watch it fill in and see the success message. Then it measures
latency, character accuracy and memory for the pretrained PaddleOCR engine and the
optional Tesseract baseline on synthetic and authorized local data.

    .venv\Scripts\python.exe benchmark_ocr.py                 # page + offline
    .venv\Scripts\python.exe benchmark_ocr.py --skip-offline  # just the page
    .venv\Scripts\python.exe benchmark_ocr.py --no-page

Nothing is trained and no third-party captcha service is contacted: the page is the
vendor's own public demo, synthetic images are rendered locally, and the rest comes
from the project's own `datasets/crnn` samples.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import statistics
from time import perf_counter

import psutil
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import ocr_expert


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "runs" / "ocr_benchmark"
CLASSIC = ROOT / "datasets" / "crnn" / "classic character CAPTCHA"
DISTORTED = ROOT / "datasets" / "crnn" / "distorted‐word CAPTCHA"
ARITHMETIC = ROOT / "datasets" / "crnn" / "arithmetic‐character CAPTCHA"
FONT_DIR = Path("C:/Windows/Fonts")
FONTS = ("arialbd.ttf", "arial.ttf", "times.ttf", "cour.ttf", "georgia.ttf", "impact.ttf", "calibri.ttf")
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789"


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            current.append(min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def normalize(text: str) -> str:
    return "".join(text.split()).lower()


def character_error_rate(truth: str, prediction: str) -> float:
    if not truth:
        return 0.0 if not prediction else 1.0
    return levenshtein(truth, prediction) / len(truth)


def _font(size: int, name: str) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


def make_synthetic(directory: Path, count: int, seed: int) -> list[dict]:
    """Render distorted six-character strings with known labels."""
    rng = random.Random(seed)
    directory.mkdir(parents=True, exist_ok=True)
    samples = []
    for index in range(count):
        truth = "".join(rng.choice(ALPHABET) for _ in range(6))
        size = rng.choice((120, 160, 200))
        image = Image.new("RGB", (size * 4, size), (250, 250, 250))
        draw = ImageDraw.Draw(image)
        x = size // 4
        for char in truth:
            font = _font(rng.randint(size - 20, size), rng.choice(FONTS))
            draw.text((x, rng.randint(0, size // 5)), char, font=font,
                      fill=tuple(rng.randint(20, 140) for _ in range(3)))
            x += int(font.getlength(char)) + rng.randint(0, 12)
        for _ in range(rng.randint(6, 18)):
            draw.line(
                (rng.randrange(image.width), rng.randrange(image.height),
                 rng.randrange(image.width), rng.randrange(image.height)),
                fill=tuple(rng.randint(120, 220) for _ in range(3)),
                width=rng.randint(1, 3),
            )
        image = image.rotate(rng.uniform(-6, 6), expand=True, fillcolor=(250, 250, 250))
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.0, 0.8)))
        path = directory / f"{index:02d}_{truth}.png"
        image.save(path)
        samples.append({"dataset": "synthetic", "path": path, "truth": truth})
    return samples


def classic_samples(count: int, seed: int) -> list[dict]:
    """Classic captchas label themselves through the file name."""
    files = sorted(CLASSIC.glob("*.png")) if CLASSIC.is_dir() else []
    rng = random.Random(seed)
    return [{"dataset": "classic", "path": path, "truth": path.stem}
            for path in rng.sample(files, min(count, len(files)))]


def distorted_samples(count: int, seed: int) -> list[dict]:
    """Distorted-word samples keep the words to render on the last label line."""
    directories = sorted(path for path in DISTORTED.iterdir() if path.is_dir()) if DISTORTED.is_dir() else []
    rng = random.Random(seed)
    samples = []
    for directory in rng.sample(directories, min(count, len(directories))):
        image, label = directory / "generated_image.png", directory / "generated_text.txt"
        if not image.is_file() or not label.is_file():
            continue
        lines = [line.strip() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            samples.append({"dataset": "distorted", "path": image, "truth": lines[-1]})
    return samples


def arithmetic_samples(count: int, seed: int) -> list[dict]:
    """Arithmetic captchas render '<expr>=?' and name their folder '<expr>=<result>'."""
    directories = sorted(path for path in ARITHMETIC.iterdir() if path.is_dir()) if ARITHMETIC.is_dir() else []
    rng = random.Random(seed)
    samples = []
    for directory in rng.sample(directories, min(count, len(directories))):
        image = directory / f"{directory.name}.png"
        if image.is_file():
            samples.append({"dataset": "arithmetic", "path": image,
                            "truth": f"{directory.name.split('=')[0]}=?"})
    return samples


def _latency_stats(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(values), 2),
        "p50": round(statistics.median(ordered), 2),
        "p95": round(ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))], 2),
    }


def _rss_mb(pid: int) -> float:
    return round(psutil.Process(pid).memory_info().rss / (1024 * 1024), 1)


def measure(engine, samples: list[dict]) -> dict:
    rows, latencies, peak_rss = [], [], 0.0
    pid = getattr(engine, "pid", None)
    for sample in samples:
        started = perf_counter()
        try:
            result = engine.read(sample["path"].read_bytes())
        except Exception as error:
            rows.append({"truth": sample["truth"], "prediction": None,
                         "error": f"{type(error).__name__}: {error}"})
            continue
        latencies.append((perf_counter() - started) * 1000)
        if pid:
            peak_rss = max(peak_rss, _rss_mb(pid))
        truth, prediction = normalize(sample["truth"]), normalize(result.text)
        rows.append({
            "truth": sample["truth"],
            "prediction": result.text,
            "confidence": round(result.confidence, 4),
            "latency_ms": round(latencies[-1], 2),
            "cer": round(character_error_rate(truth, prediction), 4),
            "exact": truth == prediction,
        })

    scored = [row for row in rows if "cer" in row]
    return {
        "samples": len(rows),
        "scored": len(scored),
        "exact_match": round(sum(1 for row in scored if row["exact"]) / len(scored), 4) if scored else None,
        "mean_cer": round(statistics.fmean(row["cer"] for row in scored), 4) if scored else None,
        "latency_ms": _latency_stats(latencies),
        "peak_rss_mb": peak_rss or None,
        "rows": rows,
    }


def benchmark(sample_count: int, seed: int, engines: list[str], directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    candidates = {
        "synthetic": make_synthetic(directory / "synthetic", sample_count, seed),
        "classic": classic_samples(sample_count, seed),
        "distorted": distorted_samples(sample_count, seed),
        "arithmetic": arithmetic_samples(sample_count, seed),
    }
    datasets = {name: samples for name, samples in candidates.items() if samples}

    report = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "engines": {},
        "datasets": {name: len(samples) for name, samples in datasets.items()},
        "results": {},
    }
    main_process = psutil.Process()
    baseline_rss = _rss_mb(main_process.pid)

    for name in engines:
        current = ocr_expert.engine(name)
        if not current.available():
            report["engines"][name] = {"available": False}
            print(f"{name}: unavailable, skipped")
            continue
        report["engines"][name] = {"available": True}

        current.read(datasets["synthetic"][0]["path"].read_bytes())  # load models before timing
        report["results"][name] = {}
        for dataset, samples in datasets.items():
            measurement = measure(current, samples)
            report["results"][name][dataset] = measurement
            print(f"{name} / {dataset}: exact={measurement['exact_match']} "
                  f"CER={measurement['mean_cer']} p50={measurement['latency_ms']['p50']}ms "
                  f"p95={measurement['latency_ms']['p95']}ms")
        current.close()

    report["main_process_rss_mb"] = {"baseline": baseline_rss,
                                     "after": _rss_mb(main_process.pid)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20, help="Samples per dataset.")
    parser.add_argument("--seed", type=int, default=7, help="Sampling and rendering seed.")
    parser.add_argument("--engines", default="paddleocr,tesseract",
                        help="Comma-separated engines to benchmark.")
    parser.add_argument("--page-rounds", type=int, default=1,
                        help="Challenges to solve on the live demo page.")
    parser.add_argument("--page-headless", action="store_true",
                        help="Hide the Chromium window for the live page run.")
    parser.add_argument("--no-page", action="store_true",
                        help="Skip the live demo page run.")
    parser.add_argument("--skip-offline", action="store_true",
                        help="Skip the synthetic/dataset accuracy benchmark.")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    directory = RESULTS / f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    directory.mkdir(parents=True, exist_ok=True)
    report = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "engines": {},
        "datasets": {},
        "results": {},
    }

    # Live page first: the demo opens https://2captcha.com/demo/normal, reads the
    # captcha through the routed OCR expert and types the text into the form.
    if not args.no_page:
        from demo import demo_ocr_captcha

        page_summary = demo_ocr_captcha.run(
            rounds=args.page_rounds, headed=not args.page_headless
        )
        report["page"] = page_summary
        print(f"page / live: passed={page_summary['passed']}/{page_summary['attempts']} "
              f"accuracy={page_summary['accuracy']} "
              f"mean_route_ms={page_summary['mean_route_ms']} "
              f"mean_predict_ms={page_summary['mean_predict_ms']}")

    if not args.skip_offline:
        engines = [name.strip() for name in args.engines.split(",") if name.strip()]
        report.update(benchmark(args.samples, args.seed, engines, directory))

        summary = {}
        for name, per_dataset in report["results"].items():
            scored = [entry for entry in per_dataset.values() if entry["mean_cer"] is not None]
            exact = [entry["exact_match"] for entry in scored if entry["exact_match"] is not None]
            latencies = [entry["latency_ms"]["mean"] for entry in scored if entry["latency_ms"]["mean"] is not None]
            summary[name] = {
                "samples": sum(entry["scored"] for entry in scored),
                "mean_cer": round(statistics.fmean(entry["mean_cer"] for entry in scored), 4) if scored else None,
                "exact_match": round(statistics.fmean(exact), 4) if exact else None,
                "mean_latency_ms": round(statistics.fmean(latencies), 2) if latencies else None,
                "peak_rss_mb": max((entry["peak_rss_mb"] or 0) for entry in scored) or None,
            }
        report["summary"] = summary
        print(json.dumps(summary, indent=2))

    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"report: {directory / 'report.json'}")
    ocr_expert.close()


if __name__ == "__main__":
    main()
