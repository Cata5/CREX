"""Run the AgentPass demos in sequence and summarize the results."""

import argparse
import base64
from html import escape
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter


ROOT = Path(__file__).resolve().parent
NEAL_URL = "https://neal.fun/not-a-robot/"
DEMO_MODULES = {
    "text": ("demo.demo_text_captcha", "validated answer"),
    "ocr": ("demo.demo_ocr_captcha", "validated answer"),
    "mtcaptcha": ("demo.mtcaptcha_demo", "validated answer"),
    "rotate": ("demo.rotatecaptcha_demo", "validated answer"),
    "clickcaptcha": ("demo.clickcaptcha_demo", "validated answer"),
    "click-synthetic": ("demo.click_demo", "synthetic benchmark"),
    "recaptcha-v2": ("demo.recaptcha_v2_demo", "widget inspection"),
    "recaptcha-v3": ("demo.recaptcha_v3_demo", "Check button test"),
    "turnstile": ("demo.turnstile_demo", "widget inspection"),
}
NEAL_CAPTURES = (
    (1, "neal_lfm/level1.png", "recaptcha_v2"),
    (2, "neal_level2.png", "grid_selection"),
    (3, "neal_l3_full.png", "ocr_text"),
    (4, "neal_level4.png", "grid_selection"),
    (5, "neal_level5.png", "rotation"),
)


def check_neal(headed: bool, output: Path) -> dict:
    """Inspect the live page and classify the saved game captures."""
    from playwright.sync_api import Error as PlaywrightError, sync_playwright

    from captcha_orchestrator import route

    browsers = ROOT / ".venv" / "ms-playwright"
    if browsers.is_dir():
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(browsers))

    http_status = None
    live_error = None
    live_route = None
    live_checkbox = "not attempted"
    levels = []
    cards = []
    replay_path = output / "neal-replay.html"

    def update_replay() -> None:
        body = "".join(reversed(cards))
        replay_path.write_text(
            '<!doctype html><meta charset="utf-8"><title>Neal.fun · LFM replay</title>'
            '<style>body{font:16px system-ui;margin:2em auto;max-width:1000px;padding:0 1em}'
            'img{max-width:100%;border:1px solid #ccc}section{margin-bottom:3em}</style>'
            '<h1>Neal.fun · Saved captures</h1>'
            '<p>Local replay of the actual images sent to LFM.</p>'
            f'<p>Live page: HTTP {http_status}. Level 1 checkbox: {escape(live_checkbox)}.</p>'
            f'{body}', encoding="utf-8",
        )

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=not headed)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            try:
                response = page.goto(NEAL_URL, wait_until="domcontentloaded", timeout=20_000)
                http_status = response.status if response else None
                print(f"Neal.fun live: HTTP {http_status}", flush=True)
                if response and response.ok and page.url.rstrip("/") == NEAL_URL.rstrip("/"):
                    page.get_by_text("Level 1: Checkbox", exact=True).wait_for(timeout=7_000)
                    live_route = route(image_png=page.screenshot(animations="disabled")).category
                    if page.url.rstrip("/") != NEAL_URL.rstrip("/"):
                        raise PlaywrightError("The browser left the Neal.fun game.")
                    checkbox = page.get_by_role("checkbox", name="I'm not a robot", exact=True)
                    if not checkbox.count():
                        checkbox = page.get_by_text("I'm not a robot", exact=True)
                    checkbox.click(timeout=5_000)
                    live_checkbox = "clicked; level 2 not yet confirmed"
                    page.get_by_text("Level 2: Stop Signs", exact=True).wait_for(timeout=7_000)
                    live_checkbox = "passed; reached level 2"
                    print("Neal.fun live: clicked the game checkbox and reached level 2.", flush=True)
                    if headed:
                        page.wait_for_timeout(2_000)
            except PlaywrightError as error:
                live_error = str(error).splitlines()[0]

            replay = browser.new_page() if headed else None
            for level, filename, expected in NEAL_CAPTURES:
                capture = ROOT / "runs" / filename
                if not capture.is_file():
                    levels.append({"level": level, "status": "blocked", "reason": "capture missing"})
                    continue
                png = capture.read_bytes()
                data = base64.b64encode(png).decode("ascii")
                card = f'<section><h2>Level {level}</h2><img src="data:image/png;base64,{data}">'
                cards.append(card + '<p>LFM is analyzing this image…</p></section>')
                if replay:
                    update_replay()
                    replay.goto(replay_path.as_uri())
                result = route(image_png=png)
                status = "passed" if result.category == expected else "failed"
                levels.append({
                    "level": level, "status": status, "expected": expected,
                    "category": result.category, "expert": result.expert, "reason": result.reason,
                })
                message = (f"{result.category} -> {result.expert} (expected {expected}) | "
                           f"{status} | {result.reason}")
                cards[-1] = card + f"<p>{escape(message)}</p></section>"
                print(f"Neal.fun level {level}: {message}", flush=True)
                if replay:
                    update_replay()
                    replay.reload()
                    replay.wait_for_timeout(2_000)
        finally:
            browser.close()
    update_replay()

    passed = sum(level["status"] == "passed" for level in levels)
    if http_status is None or http_status >= 400 or live_checkbox == "not attempted":
        status = "blocked"
    elif any(level["status"] == "blocked" for level in levels):
        status = "blocked"
    else:
        status = "passed" if passed == len(levels) and live_checkbox.startswith("passed") else "failed"
    return {
        "status": status,
        "detail": f"HTTP {http_status}; {live_checkbox}; {passed}/{len(levels)} saved captures classified",
        "http_status": http_status, "live_error": live_error, "live_category": live_route,
        "live_checkbox": live_checkbox, "levels": levels, "replay": str(replay_path),
    }


def run_demo(name: str, rounds: int, headed: bool, output: Path) -> dict:
    if name == "neal.fun":
        return check_neal(headed, output)

    module, criterion = DEMO_MODULES[name]
    if name == "click-synthetic":
        # Isolate the CLI and keep its generated benchmark separate from earlier runs.
        worker = (
            "import sys; from pathlib import Path; from demo import click_demo;"
            "click_demo.ARTIFACTS = Path(sys.argv.pop(1)); sys.exit(click_demo.main())"
        )
        command = [
            sys.executable, "-u", "-c", worker, str(output / name),
            "--seeds", str(rounds), "--device", "cpu",
        ]
    elif name == "clickcaptcha":
        command = [sys.executable, "-u", "-m", module, "--rounds", str(rounds)]
        if headed:
            command.append("--headed")
    elif name == "recaptcha-v3":
        command = [sys.executable, "-u", "-m", module, "--hold-seconds", "2" if headed else "0"]
        if not headed:
            command.append("--headless")
    else:
        summary = import_module(module).run(
            rounds=rounds, headed=headed, hold_seconds=2 if headed else 0,
        )
        attempts, passed = summary["attempts"], summary["passed"]
        return {
            "status": "passed" if attempts and passed == attempts else "failed",
            "detail": f"{passed}/{attempts} | {criterion}",
            "artifact_directory": summary.get("directory"),
            "failures": summary.get("failures", []),
        }

    completed = subprocess.run(command, cwd=ROOT, check=False)
    return {
        "status": "passed" if completed.returncode == 0 else "failed",
        "detail": f"{criterion} | exit {completed.returncode}",
    }


def main() -> int:
    names = (*DEMO_MODULES, "neal.fun")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1,
                        help="Rounds per supported demo, or seeds for the synthetic benchmark.")
    parser.add_argument("--headed", action="store_true", help="Show the browser windows.")
    parser.add_argument("--only", nargs="+", choices=names, help="Run selected demos only.")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="demos-", dir=runs))
    results = []
    for name in args.only or names:
        print(f"\n=== {name} ===", flush=True)
        started = perf_counter()
        try:
            result = run_demo(name, args.rounds, args.headed, output)
        except Exception as error:
            result = {"status": "error", "detail": f"{type(error).__name__}: {error}"}
        results.append({"demo": name, **result, "seconds": round(perf_counter() - started, 2)})
        print(f"{name}: {result['status']} | {result['detail']}", flush=True)

    results.sort(key=lambda result: result["status"] != "passed")
    report = output / "summary.json"
    report.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== Summary ===")
    for result in results:
        print(f"{result['status']:7} {result['demo']}: {result['detail']} ({result['seconds']} s)")
    print(f"Report: {report}")
    return int(any(result["status"] != "passed" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
