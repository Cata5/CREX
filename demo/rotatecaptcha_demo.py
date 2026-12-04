r"""Solve 2Captcha's public RotateCaptcha demo end to end.

Run it with no arguments to watch Chromium open the vendor demo page, capture the
circular challenge image, ask the rotation expert for an angle, click the page's
15-degree left/right arrows, and press Check:

    .venv\Scripts\python.exe demo\rotatecaptcha_demo.py

The geometric expert is tried first. Natural drawings often have no low-level
"tip", so the demo can also ask the local LFM3-VL model which of four coarse
rotations looks upright. The page's own feedback then verifies the coarse angle and
nearby 15-degree detents (up to +/-45 degrees, enough to reach every detent); no
answer is hardcoded and the browser adapter never calls a model. Scope is limited to
https://2captcha.com/demo/rotatecaptcha, the vendor's public test page.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from playwright.sync_api import Error as PlaywrightError, sync_playwright

from captcha_orchestrator import Decision, solve
from demo.summary import summarize
from rotate_captcha_adapter import (
    RotateCaptchaAdapter,
    RotateCaptchaError,
    normalize_angle,
    snap_angle,
)
from rotate_visual import candidate_angles, coarse_upright


ARTIFACT_ROOT = ROOT / "runs" / "rotatecaptcha"
VIEWPORT = {"width": 1280, "height": 1000}
TIMEOUT_MS = 20000
MAX_CHECKS = 7


def _expert_angle(decision: Decision) -> tuple[float | None, float]:
    if decision.prediction is None:
        return None, 0.0
    try:
        angle = normalize_angle(float(decision.prediction.answer))
    except (TypeError, ValueError):
        return None, 0.0
    return snap_angle(angle), float(decision.prediction.confidence or 0.0)


def _candidates(expert: float | None, visual: float | None,
                expert_confidence: float) -> list[float]:
    ordered: list[float] = []
    def add(angle: float | None) -> None:
        if angle is None:
            return
        value = round(normalize_angle(angle), 3)
        if value not in ordered:
            ordered.append(value)

    if expert is not None and expert_confidence >= 0.5:
        add(expert)
    if visual is not None:
        for angle in candidate_angles(visual):
            add(angle)
    if expert is not None:
        add(expert)
    return ordered[:MAX_CHECKS]


def run(rounds: int = 1, headed: bool = True, use_vision: bool = True,
        hold_seconds: float = 3.0) -> dict:
    if rounds < 1:
        raise ValueError("rounds must be at least 1.")

    browsers = ROOT / ".venv" / "ms-playwright"
    if browsers.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(browsers))

    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="run-", dir=ARTIFACT_ROOT))
    log_path = directory / "attempts.jsonl"
    attempts: list[dict[str, Any]] = []
    started = perf_counter()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=not headed, slow_mo=80 if headed else 0)
        try:
            context = browser.new_context(viewport=VIEWPORT, accept_downloads=False)
            page = context.new_page()
            page.set_default_timeout(TIMEOUT_MS)
            adapter = RotateCaptchaAdapter(page)
            adapter.open()

            for index in range(rounds):
                round_started = perf_counter()
                decision: Decision | None = None
                widget = None
                visual_meta: dict[str, Any] = {}
                checks: list[dict[str, Any]] = []
                outcome, error = "error", None
                try:
                    widget = adapter.challenge()
                    (directory / f"{index:02d}_challenge.png").write_bytes(widget.image_png)
                    decision = solve(widget.instruction, widget.image_png)
                    expert, expert_confidence = _expert_angle(decision)
                    visual = None
                    if use_vision:
                        visual, visual_meta = coarse_upright(
                            widget.image_png, base_angle=widget.angle
                        )
                    candidates = _candidates(expert, visual, expert_confidence)
                    if not candidates:
                        error = "no angle candidate (expert and visual estimates both failed)"
                    else:
                        for candidate in candidates:
                            applied = adapter.set_angle(candidate)
                            check_started = perf_counter()
                            result, feedback = adapter.submit()
                            checks.append({
                                "angle": applied,
                                "outcome": result,
                                "feedback": feedback,
                                "latency_ms": round((perf_counter() - check_started) * 1000.0, 2),
                            })
                            if result == "passed":
                                outcome = "passed"
                                break
                        if outcome != "passed" and checks:
                            outcome = "failed"
                            error = f"all {len(checks)} candidate angles were rejected"
                    page.screenshot(path=directory / f"{index:02d}_outcome.png")
                except (RotateCaptchaError, PlaywrightError, ValueError) as failure:
                    error = f"{type(failure).__name__}: {failure}"
                    try:
                        adapter.open()
                    except (RotateCaptchaError, PlaywrightError):
                        pass

                record = {
                    "round": index + 1,
                    "expert_error": decision.error if decision else None,
                    "state": widget.state if widget else None,
                    "image_id": widget.image_id if widget else None,
                    "instruction": widget.instruction if widget else None,
                    "category": decision.route.category if decision else None,
                    "expert": decision.route.expert if decision else None,
                    "route_confidence": decision.route.confidence if decision else None,
                    "route_reason": decision.route.reason if decision else None,
                    "prediction": decision.prediction.answer if decision and decision.prediction else None,
                    "prediction_confidence": decision.prediction.confidence if decision and decision.prediction else None,
                    "route_ms": decision.route.latency_ms if decision else None,
                    "predict_ms": decision.prediction.latency_ms if decision and decision.prediction else None,
                    "visual": visual_meta,
                    "candidates": checks,
                    "outcome": outcome,
                    "error": error,
                    "duration_ms": round((perf_counter() - round_started) * 1000.0, 2),
                }
                attempts.append(record)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

                angles = ", ".join(str(check["angle"]) for check in checks) or "none"
                print(f"[{index + 1}/{rounds}] {record['category']} -> {record['expert']} "
                      f"| checks={angles} => {outcome}")

                if index + 1 < rounds:
                    try:
                        adapter.next_challenge()
                    except (RotateCaptchaError, PlaywrightError):
                        adapter.open()
            if headed and hold_seconds:
                page.wait_for_timeout(hold_seconds * 1000)
        finally:
            browser.close()

    summary = summarize(attempts)
    summary["duration_ms"] = round((perf_counter() - started) * 1000.0, 2)
    summary["mean_checks"] = round(
        sum(len(attempt["candidates"]) for attempt in attempts) / len(attempts), 2
    ) if attempts else 0.0
    visual_latencies = [
        attempt["visual"]["latency_ms"] for attempt in attempts
        if isinstance(attempt.get("visual"), dict)
        and isinstance(attempt["visual"].get("latency_ms"), (int, float))
    ]
    summary["mean_visual_ms"] = round(
        sum(visual_latencies) / len(visual_latencies), 2
    ) if visual_latencies else None
    summary["mean_round_ms"] = round(
        summary["duration_ms"] / len(attempts), 2
    ) if attempts else None
    summary["directory"] = str(directory)
    summary["log"] = str(log_path)
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1, help="Number of challenges to attempt.")
    parser.add_argument("--headless", action="store_true", help="Hide the Chromium window.")
    parser.add_argument("--no-vision", action="store_true",
                        help="Use only the geometric expert; skip the coarse visual panel.")
    parser.add_argument("--hold-seconds", type=float, default=3.0,
                        help="Keep a headed window open after the last attempt.")
    args = parser.parse_args()
    try:
        summary = run(rounds=args.rounds, headed=not args.headless,
                      use_vision=not args.no_vision, hold_seconds=args.hold_seconds)
    except (RotateCaptchaError, ValueError, PlaywrightError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
