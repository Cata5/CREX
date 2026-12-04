"""OCR specialist: pretrained PaddleOCR (CPU) with Tesseract as an optional baseline.

Nothing here trains a model: PaddleOCR ships lightweight pretrained weights and the
expert is a pure inference module. Any trained CRNN remains a separate expert.

PaddleOCR needs paddlepaddle, which has no wheels for this project's Python 3.14
venv, so the engine runs in an isolated Python 3.11 worker (`.venv-ocr`) over a
JSON-line pipe. The main process stays small (no paddle, no torch), the models load
once, and each request is one round trip. Tesseract, when installed, runs per call
on CPU with no model of its own.
"""

import atexit
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
from tempfile import mkdtemp
from threading import Thread
from time import perf_counter
from typing import Protocol, Sequence


ROOT = Path(__file__).resolve().parent
BRIDGE = ROOT / "ocr_bridge.py"
OCR_PYTHON = ROOT / ".venv-ocr" / ("Scripts" if os.name == "nt" else "bin") / (
    "python.exe" if os.name == "nt" else "python"
)
START_TIMEOUT_S = 300.0
READ_TIMEOUT_S = 120.0
_WORKSPACES: list[Path] = []


def _workspace(prefix: str) -> Path:
    """Temp dir for request images; removed when the host process exits."""
    directory = Path(mkdtemp(prefix=prefix))
    _WORKSPACES.append(directory)
    return directory


def _cleanup_workspaces() -> None:
    while _WORKSPACES:
        shutil.rmtree(_WORKSPACES.pop(), ignore_errors=True)


atexit.register(_cleanup_workspaces)


class OCRUnavailable(RuntimeError):
    """Raised when an OCR engine cannot be started or run on this machine."""


@dataclass(frozen=True)
class OCRResult:
    text: str
    confidence: float
    latency_ms: float
    engine: str


class Engine(Protocol):
    name: str

    def available(self) -> bool: ...

    def read(self, image_png: bytes) -> OCRResult: ...

    def close(self) -> None: ...


class PaddleOCRWorker:
    """Lazy client for the persistent PaddleOCR worker process."""

    name = "paddleocr"

    def __init__(self, python: Path | None = None) -> None:
        self._python = Path(os.environ.get("AGENTPASS_OCR_PYTHON") or python or OCR_PYTHON)
        self._process: subprocess.Popen | None = None
        self._messages: queue.Queue = queue.Queue()
        self._workspace = _workspace("agentpass-ocr-")
        self._stderr = self._workspace / "worker.log"
        self.pid: int | None = None

    def available(self) -> bool:
        return BRIDGE.is_file() and self._python.is_file()

    def _stderr_tail(self, limit: int = 600) -> str:
        try:
            text = self._stderr.read_text(encoding="utf-8", errors="replace").strip()
        except FileNotFoundError:
            return "no worker output"
        return text[-limit:] or "no worker output"

    def _pump(self, stream) -> None:
        for line in stream:
            self._messages.put(line)
        self._messages.put(None)

    def _start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        if not self.available():
            raise OCRUnavailable(
                "PaddleOCR worker missing: create .venv-ocr with Python 3.11 and run "
                "`uv pip install --python .venv-ocr\\Scripts\\python.exe paddlepaddle paddleocr`."
            )
        log = self._stderr.open("a", encoding="utf-8")
        try:
            self._process = subprocess.Popen(
                [str(self._python), "-u", str(BRIDGE)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        finally:
            log.close()
        Thread(target=self._pump, args=(self._process.stdout,), daemon=True).start()
        ready = self._receive(START_TIMEOUT_S)
        if not ready.get("ready"):
            raise OCRUnavailable(f"PaddleOCR worker failed to start: {ready}")
        self.pid = int(ready.get("pid") or self._process.pid)

    def _receive(self, timeout: float) -> dict:
        try:
            line = self._messages.get(timeout=timeout)
        except queue.Empty as error:
            raise OCRUnavailable("PaddleOCR worker stopped responding.") from error
        if line is None:
            raise OCRUnavailable(f"PaddleOCR worker exited: {self._stderr_tail()}")
        try:
            return json.loads(line)
        except json.JSONDecodeError as error:
            raise OCRUnavailable(f"PaddleOCR worker sent non-JSON output: {line[:200]!r}") from error

    def read(self, image_png: bytes) -> OCRResult:
        if not image_png:
            raise ValueError("The OCR expert needs the challenge image.")
        started = perf_counter()
        self._start()
        path = self._workspace / f"{started:.6f}.png"
        path.write_bytes(image_png)
        try:
            assert self._process is not None and self._process.stdin is not None
            self._process.stdin.write(json.dumps({"image": str(path)}) + "\n")
            self._process.stdin.flush()
            reply = self._receive(READ_TIMEOUT_S)
        finally:
            path.unlink(missing_ok=True)
        if "error" in reply:
            raise OCRUnavailable(f"PaddleOCR failed: {reply['error']}")
        return OCRResult(
            text=str(reply.get("text", "")).strip(),
            confidence=float(reply.get("confidence", 0.0)),
            latency_ms=round((perf_counter() - started) * 1000, 2),
            engine=self.name,
        )

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.write(json.dumps({"op": "quit"}) + "\n")
                process.stdin.flush()
            process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()


TESSERACT_FALLBACKS = (
    Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
    Path("C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"),
    Path(os.environ.get("LOCALAPPDATA", "")) / "Tesseract-OCR" / "tesseract.exe",
)


def _find_tesseract() -> str | None:
    """PATH first, then the usual Windows install folders (winget does not edit PATH)."""
    explicit = os.environ.get("AGENTPASS_TESSERACT")
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("tesseract")
    if found:
        return found
    return next((str(path) for path in TESSERACT_FALLBACKS if path.is_file()), None)


class TesseractEngine:
    """Optional CPU baseline; only used when the tesseract binary is installed."""

    name = "tesseract"

    def __init__(self, binary: str | None = None) -> None:
        self._binary = binary or _find_tesseract()
        self._workspace = _workspace("agentpass-tesseract-")

    def available(self) -> bool:
        return bool(self._binary)

    def read(self, image_png: bytes) -> OCRResult:
        if not self._binary:
            raise OCRUnavailable("Tesseract is not installed; skipping the CPU baseline.")
        started = perf_counter()
        path = self._workspace / f"{started:.6f}.png"
        path.write_bytes(image_png)
        # Grayscale measurably beats raw colour on the local samples; keep the
        # original when Pillow is unavailable so the baseline still runs.
        try:
            from PIL import Image

            grayscale = path.with_name(path.stem + "-gray.png")
            Image.open(path).convert("L").save(grayscale)
            path.unlink(missing_ok=True)
            path = grayscale
        except Exception:
            pass
        try:
            completed = subprocess.run(
                [self._binary, str(path), "stdout", "-l", "eng",
                 "--psm", os.environ.get("AGENTPASS_TESSERACT_PSM", "8"), "tsv"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        finally:
            path.unlink(missing_ok=True)
        if completed.returncode != 0:
            raise OCRUnavailable(f"Tesseract failed: {completed.stderr.strip()[:300]}")

        words, scores = [], []
        for row in completed.stdout.splitlines()[1:]:
            columns = row.split("\t")
            if len(columns) < 12 or columns[0] != "5":
                continue
            scores.append(max(0.0, float(columns[10])) / 100.0)
            if columns[11].strip():
                words.append(columns[11].strip())
        return OCRResult(
            text=" ".join(words),
            confidence=round(sum(scores) / len(scores), 4) if scores else 0.0,
            latency_ms=round((perf_counter() - started) * 1000, 2),
            engine=self.name,
        )

    def close(self) -> None:
        return


_ENGINES: dict[str, Engine] = {}


def engine(name: str = "paddleocr") -> Engine:
    if name not in ("paddleocr", "tesseract"):
        raise ValueError(f"Unknown OCR engine: {name!r}")
    if name not in _ENGINES:
        _ENGINES[name] = PaddleOCRWorker() if name == "paddleocr" else TesseractEngine()
    return _ENGINES[name]


def read_image(image_png: bytes, name: str = "paddleocr") -> OCRResult:
    """Read characters from a PNG with the requested pretrained engine."""
    return engine(name).read(image_png)


def read_consensus(images: Sequence[bytes], name: str = "paddleocr") -> OCRResult:
    """Run one pretrained engine over several renderings of the same challenge and
    return the majority text. This is still a single model: the extra calls merely
    de-bias low-contrast pixels, so nothing is trained and no second OCR is added."""
    from collections import Counter
    import re

    results: list[OCRResult] = []
    failures: list[str] = []
    for image in images:
        try:
            results.append(read_image(image, name))
        except OCRUnavailable as error:
            failures.append(str(error))
    usable = [result for result in results if result.text.strip()]
    if not usable:
        detail = failures[0] if failures else "every variant returned an empty string"
        raise OCRUnavailable(f"OCR consensus found no text: {detail}")

    groups: dict[str, list[OCRResult]] = {}
    for result in usable:
        key = re.sub(r"\s+", "", result.text).upper()
        groups.setdefault(key, []).append(result)
    members = max(
        groups.values(),
        key=lambda group: (
            len(group),
            sum(item.confidence for item in group) / len(group),
        ),
    )
    text = max(members, key=lambda item: item.confidence).text.strip()
    confidence = round(sum(item.confidence for item in members) / len(members), 4)
    latency = round(sum(item.latency_ms for item in results), 2)
    return OCRResult(text, confidence, latency, members[0].engine)


def status() -> dict:
    report = {}
    for name in ("paddleocr", "tesseract"):
        current = engine(name)
        report[name] = {"available": current.available()}
        if isinstance(current, PaddleOCRWorker):
            report[name]["python"] = str(current._python)
    return report


def close() -> None:
    for current in list(_ENGINES.values()):
        current.close()
    _ENGINES.clear()
