"""Live demo: solve the public 2Captcha ClickCaptcha page and show every step.

Run:
    .venv\\Scripts\\python.exe demo\\clickcaptcha_demo.py
    .venv\\Scripts\\python.exe demo\\clickcaptcha_demo.py --headed --rounds 2

The demo captures the challenge with Playwright, asks the local LFM3-VL model for
the white drawings, applies the model order, and uses the page feedback to resolve
the remaining order ambiguity. It never contains target names or coordinates.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from click_captcha_adapter import (  # noqa: E402
    ClickCaptchaAdapter, DEMO_URL, WIDGET,
)
from click_visual import (  # noqa: E402
    ClickVisualError, VisualPoint, candidate_orders, locate_objects,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headed", action="store_true", help="show Chromium")
    parser.add_argument("--rounds", type=int, default=1, help="challenges to run")
    parser.add_argument("--timeout", type=float, default=240.0,
                        help="per visual model call, seconds")
    parser.add_argument("--max-attempts", type=int, default=6,
                        help="permutation cap per challenge")
    parser.add_argument("--viewport", default="1280x1000")
    parser.add_argument("--pause", type=float, default=0.15,
                        help="delay between clicks, seconds")
    return parser.parse_args()


def viewport_size(value: str) -> dict[str, int]:
    try:
        width, height = value.lower().split("x", 1)
        width, height = int(width), int(height)
    except ValueError as exc:
        raise SystemExit(f"invalid --viewport {value!r}; use WIDTHxHEIGHT") from exc
    if width < 320 or height < 240:
        raise SystemExit("--viewport must be at least 320x240")
    return {"width": width, "height": height}


def annotate(image_png: bytes, points: list[VisualPoint], path: Path) -> None:
    """Draw numbered crosshairs so the human can see what the model predicted."""
    from io import BytesIO

    with Image.open(BytesIO(image_png)) as source:
        image = source.convert("RGB")
    image = image.resize((image.width * 3, image.height * 3), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=18)
    except TypeError:
        font = ImageFont.load_default()
    for index, point in enumerate(points, 1):
        x = point.x * image.width
        y = point.y * image.height
        radius = 14
        draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                     outline=(255, 40, 40), width=3)
        draw.line((x - 22, y, x + 22, y), fill=(255, 40, 40), width=2)
        draw.line((x, y - 22, x, y + 22), fill=(255, 40, 40), width=2)
        draw.text((x + 16, y - 24), str(index), fill=(255, 255, 0), font=font)
    image.save(path)


def main() -> int:
    args = parse_args()
    if args.rounds < 1:
        raise SystemExit("--rounds must be positive")
    if args.max_attempts < 1:
        raise SystemExit("--max-attempts must be positive")
    viewport = viewport_size(args.viewport)

    run_dir = ROOT / "runs" / "clickcaptcha" / (
        "run-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    attempts_path = run_dir / "attempts.jsonl"
    summary_path = run_dir / "summary.json"
    print(f"run: {run_dir}")

    summary: dict = {"page": DEMO_URL, "viewport": viewport, "rounds": [],
                     "passed": 0, "visual_ms": [], "attempt_counts": []}
    failures = 0

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=not args.headed)
        context = browser.new_context(viewport=viewport, device_scale_factor=1)
        page = context.new_page()
        adapter = ClickCaptchaAdapter(page)
        try:
            adapter.open()
            for round_number in range(1, args.rounds + 1):
                print(f"\n=== round {round_number}/{args.rounds} ===")
                challenge = adapter.challenge()
                width, height = challenge.size
                print(f"challenge: {width}x{height} image_id={challenge.image_id}")
                (run_dir / f"challenge-{round_number:02d}.png").write_bytes(
                    challenge.image_png
                )

                started = perf_counter()
                try:
                    points = locate_objects(challenge.image_png, timeout=args.timeout)
                except ClickVisualError as exc:
                    print(f"visual expert failed: {exc}")
                    failures += 1
                    summary["rounds"].append({"round": round_number, "passed": False,
                                              "error": f"visual: {exc}"})
                    break
                visual_ms = (perf_counter() - started) * 1000
                summary["visual_ms"].append(round(visual_ms, 2))
                print(f"visual: {len(points)} targets in {visual_ms:.0f} ms")
                for index, point in enumerate(points, 1):
                    print(f"  target {index}: x={point.x:.3f} y={point.y:.3f} "
                          f"conf={point.confidence:.2f}")
                annotate(challenge.image_png, points, run_dir / f"targets-{round_number:02d}.png")

                orders = candidate_orders(len(points), limit=args.max_attempts)
                round_record = {"round": round_number, "image_id": challenge.image_id,
                                "targets": [point.as_dict() for point in points],
                                "visual_ms": round(visual_ms, 2), "attempts": [],
                                "passed": False}
                passed = False
                for attempt_number, order in enumerate(orders, 1):
                    if attempt_number > 1 or challenge.snapshot.get("markers"):
                        adapter.reset()
                    print(f"attempt {attempt_number}: order {[i + 1 for i in order]}")
                    attempt_started = perf_counter()
                    clicks: list[dict] = []
                    try:
                        for point_index in order:
                            point = points[point_index]
                            click = adapter.click_point(point.x, point.y)
                            clicks.append(click)
                            print(f"  click target {point_index + 1} -> "
                                  f"client {click['client']['x']}, {click['client']['y']} "
                                  f"(marker {click['marker']})")
                            if args.pause:
                                page.wait_for_timeout(args.pause * 1000)
                        page.locator(WIDGET).screenshot(
                            path=str(run_dir / f"attempt-{round_number:02d}-{attempt_number:02d}.png")
                        )
                        outcome, feedback = adapter.submit()
                    except Exception as exc:
                        outcome, feedback = "error", str(exc)
                    attempt_ms = (perf_counter() - attempt_started) * 1000
                    record = {"round": round_number, "attempt": attempt_number,
                              "order": [i + 1 for i in order],
                              "clicks": clicks,
                              "outcome": outcome, "feedback": feedback,
                              "latency_ms": round(attempt_ms, 2)}
                    with attempts_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    round_record["attempts"].append(record)
                    print(f"  result: {outcome} ({feedback})")
                    if outcome == "passed":
                        passed = True
                        break
                    if outcome == "unknown":
                        print("  page feedback did not settle; stopping this round")
                        break

                if passed:
                    summary["passed"] += 1
                    round_record["passed"] = True
                    page.locator(WIDGET).screenshot(
                        path=str(run_dir / f"outcome-{round_number:02d}.png")
                    )
                    print("PASSED")
                else:
                    failures += 1
                    print("FAILED")
                    page.screenshot(path=str(run_dir / f"failure-{round_number:02d}.png"),
                                    full_page=False)
                summary["attempt_counts"].append(len(round_record["attempts"]))
                summary["rounds"].append(round_record)
                if not passed:
                    break
                if round_number < args.rounds:
                    adapter.reset()
        finally:
            context.close()
            browser.close()

    if summary["visual_ms"]:
        summary["mean_visual_ms"] = round(
            sum(summary["visual_ms"]) / len(summary["visual_ms"]), 2
        )
    if summary["attempt_counts"]:
        summary["mean_attempts"] = round(
            sum(summary["attempt_counts"]) / len(summary["attempt_counts"]), 2
        )
    summary["ok"] = failures == 0
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
    print(f"\nsummary: {summary['passed']}/{len(summary['rounds'])} passed, "
          f"mean visual {summary.get('mean_visual_ms', 0):.0f} ms, "
          f"mean attempts {summary.get('mean_attempts', 0):.2f}")
    print(f"artifacts: {run_dir}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

