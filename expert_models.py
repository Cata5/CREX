"""Centralized, lazy model loading for the vision experts.

The YOLO checkpoint is loaded once per process and shared; the LFM3-VL model is not
loaded here at all because it is served over the local HTTP backend and called only on
demand. Keeping this in one module means the rotation expert never constructs a second
detector and VRAM accounting has a single owner.
"""

from __future__ import annotations

from threading import Lock
from typing import Any


_LOCK = Lock()
_DETECTOR: Any | None = None
_DETECTOR_DEVICE: str | None = None


def get_detector(device: str = "cpu"):
    """Return the shared ObjectDetector, loading it on first use."""
    global _DETECTOR, _DETECTOR_DEVICE
    with _LOCK:
        if _DETECTOR is None:
            from yolo.object_detection import ObjectDetector

            _DETECTOR = ObjectDetector(device)
            _DETECTOR_DEVICE = _DETECTOR.device
        elif device == "cuda:0" and _DETECTOR_DEVICE == "cpu":
            raise RuntimeError("the shared detector is already loaded on CPU")
        return _DETECTOR


def release_models() -> None:
    """Drop the shared detector and release its VRAM (used by benchmarks)."""
    global _DETECTOR, _DETECTOR_DEVICE
    with _LOCK:
        if _DETECTOR is not None:
            _DETECTOR.close()
        _DETECTOR = None
        _DETECTOR_DEVICE = None
