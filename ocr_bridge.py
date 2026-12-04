"""Persistent PaddleOCR worker for `ocr_expert`, run inside `.venv-ocr` (Python 3.11).

The main project venv is Python 3.14 and paddlepaddle has no wheels for it, so the
engine lives in its own process: models load once, then each image is one JSON line
round trip. All library output is forced to stderr so stdout stays protocol-clean.
"""

import json
import os
import sys
import time


os.environ.setdefault("OMP_NUM_THREADS", "2")
# Paddle 3.x oneDNN hits an unsupported PIR attribute on some CPUs; the plain CPU
# kernels are slower per call but start reliably and use less memory.
os.environ.setdefault("FLAGS_use_mkldnn", "0")


def _mapping(page) -> dict:
    for candidate in (getattr(page, "json", None), page):
        if isinstance(candidate, dict):
            if "rec_texts" in candidate:
                return candidate
            inner = candidate.get("res")
            if isinstance(inner, dict):
                return inner
    return {}


def build_engine():
    from paddleocr import PaddleOCR

    try:
        return PaddleOCR(
            lang="en",
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="en_PP-OCRv5_mobile_rec",
        )
    except TypeError:
        # PaddleOCR 2.x keyword set.
        return PaddleOCR(lang="en", use_angle_cls=False, show_log=False)


def recognize(engine, path: str) -> tuple[list[str], list[float]]:
    texts: list[str] = []
    scores: list[float] = []
    if hasattr(engine, "predict"):
        for page in engine.predict(path):
            data = _mapping(page)
            texts.extend(data.get("rec_texts") or [])
            scores.extend(data.get("rec_scores") or [])
        return texts, scores

    for page in engine.ocr(path, cls=False) or []:
        for entry in page or []:
            text, score = entry[1]
            texts.append(text)
            scores.append(score)
    return texts, scores


def send(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> None:
    protocol_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        engine = build_engine()
    finally:
        sys.stdout = protocol_stdout
    send({"ready": True, "python": sys.version.split()[0], "pid": os.getpid()})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        if request.get("op") == "quit":
            break

        started = time.perf_counter()
        sys.stdout = sys.stderr
        try:
            texts, scores = recognize(engine, request["image"])
        except Exception as error:
            sys.stdout = protocol_stdout
            send({"error": f"{type(error).__name__}: {error}"})
            continue
        finally:
            sys.stdout = protocol_stdout

        text = " ".join(part.strip() for part in texts if part and part.strip())
        send({
            "text": text,
            "confidence": sum(scores) / len(scores) if scores else 0.0,
            "ms": round((time.perf_counter() - started) * 1000, 2),
        })


if __name__ == "__main__":
    main()
