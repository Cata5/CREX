# OCR expert (pretrained) and its benchmark

This note covers the OCR specialist added to the AgentPass orchestrator: what it is,
how it plugs into the existing architecture, and the measured accuracy, latency and
memory on synthetic and authorized local data.

## What it is, and what it is not

- **Pretrained only.** The expert wraps PaddleOCR's lightweight OCRv5 models
  (`PP-OCRv5_mobile_det` detection and `en_PP-OCRv5_mobile_rec` recognition). No
  OCR model is trained here and no cloud GPU credits are spent.
- **Not part of the LFM model.** The LFM3-1.7B model still routes; the OCR expert is
  an independent, swappable module like every other expert in
  `captcha_orchestrator.EXPERTS`.
- **Independent process.** PaddlePaddle publishes no wheels for the project's Python
  3.14 venv, so the engine runs in `.venv-ocr` (Python 3.11) behind a JSON-lines
  worker (`ocr_bridge.py`). `ocr_expert.py` is the stdlib-only client: the main
  process never imports paddle, the models load once, and each request is one pipe
  round trip. If the worker cannot start, the expert raises `OCRUnavailable` and the
  orchestrator records the error instead of crashing.
- **Optional Tesseract baseline.** When a `tesseract` binary is found (PATH,
  `%LOCALAPPDATA%\\Tesseract-OCR`, `C:\\Program Files\\Tesseract-OCR`, or
  `AGENTPASS_TESSERACT`), the same interface can run Tesseract on CPU with zero
  model loading. It is a baseline, not the primary engine.
- **Scope.** No third-party CAPTCHA-solving service and no API keys are used. Inputs
  are 2Captcha's public demo page, locally rendered synthetic images, and the
  project's own `datasets/crnn` samples.

## Routing

`ROUTES` maps an instruction category to an expert, and the LFM3-1.7B router picks the
category from text only:

| category | expert | notes |
| --- | --- | --- |
| `ocr_text` | `ocr` | characters, words or an expression in an image |
| `text_question` | `direct_text` | plain-text question, answered by LFM3-1.7B |
| `grid_selection` | `cellnet` | checkpoint not trained in this build |
| `shape_boxes` | `yolo26n` | checkpoint not trained in this build |
| `slider_alignment` | `alignnet` | checkpoint not trained in this build |

An instruction such as "Please read the characters shown in this image" is routed to
`ocr_text` and answered by the OCR expert without any training cost. If the router
reply is unusable, a deterministic regex fallback maps the same categories.

Two deterministic guards keep the weak 1.7B router honest: an `ocr_text` route with no
image is overridden to `text_question` (OCR cannot run without pixels), and a
`text_question` route with an image is overridden to `ocr_text` (a text-only expert
cannot read a picture).

## Multi-variant consensus

MTCaptcha paints coloured blobs over its characters, so one rendering is not always
enough. `image_preprocessing.ocr_variants()` renders five cheap views (gray, RGB, red
channel, value channel, autocontrast) at 2x, and `ocr_expert.read_consensus()` runs
the same pretrained engine over all of them, returning the majority text with mean
confidence and summed latency. It is still one OCR model, not an ensemble of trained
experts; the extra calls only de-bias low-contrast pixels. The original Normal Captcha
demo keeps using a single image, while `demo/mtcaptcha_demo.py` passes the variants.
The helper also normalises GIF/JPEG to RGB PNG (`to_png`), because MTCaptcha ships a
GIF inside its iframe.

## Live page demo

`demo/demo_ocr_captcha.py` is the zero-argument, visible end-to-end loop against
`https://2captcha.com/demo/normal` (2Captcha's own public Normal Captcha test page):

```powershell
.venv\Scripts\python.exe demo\demo_ocr_captcha.py
```

Chromium opens, the adapter reads the instruction ("Enter text from the image") and
downloads the captcha image, the orchestrator routes `ocr_text -> ocr`, the pretrained
expert returns the characters, and the adapter types them into
`#simple-captcha-field` and clicks `button[data-action=demo_action]`. It then waits
for "Captcha is passed successfully!" (or "Incorrect captcha answer"), logs the whole
attempt to `runs/ocr_captcha/run-<id>/attempts.jsonl`, and keeps the green message on
screen for a few seconds. `--rounds N` repeats the challenge and `--headless` hides
the window.

## Benchmark

Script: `benchmark_ocr.py` (main venv, needs `psutil`, `Pillow` and Playwright). With
no flags it first runs the live page end to end (visible browser) and then the offline
measurements:

```powershell
.venv\Scripts\python.exe benchmark_ocr.py                  # live page + offline
.venv\Scripts\python.exe benchmark_ocr.py --skip-offline   # live page only
.venv\Scripts\python.exe benchmark_ocr.py --no-page        # offline only
```

The live section records whether the answer was accepted, the predicted text, the
route/predict latencies and the per-attempt artifacts. A reviewed run on 2Captcha's
Normal Captcha demo read `W9H5K` from the challenge image and got
"Captcha is passed successfully!" (1/1, route 10.2 s, predict 13.8 s including the
one-time model load).

The offline section renders distorted six-character CAPTCHAs locally with known labels
(fonts from `C:\Windows\Fonts`, random rotation, lines and blur), samples twenty
images from each authorized dataset folder (classic, distorted-word, arithmetic),
warms the models up outside the timing section, and writes
`runs/ocr_benchmark/run-<id>/report.json` with every per-sample prediction,
confidence, latency and CER.

Latest run: `runs/ocr_benchmark/run-20261204-164236` (CPU only, no GPU). Accuracy is
exact-match after whitespace/case normalization; CER is Levenshtein distance divided
by label length.

| dataset | PaddleOCR exact | PaddleOCR CER | PaddleOCR p50 / p95 | Tesseract exact | Tesseract CER | Tesseract p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- |
| synthetic (20) | 0.40 | 0.2333 | 753 / 1451 ms | 0.15 | 0.4083 | 276 / 294 ms |
| classic (20) | 0.10 | 0.5000 | 303 / 704 ms | 0.00 | 0.7417 | 262 / 299 ms |
| distorted (20) | 0.10 | 0.3628 | 927 / 1006 ms | 0.10 | 0.3659 | 296 / 403 ms |
| arithmetic (20) | 0.40 | 0.2111 | 282 / 721 ms | 0.00 | 0.3444 | 244 / 528 ms |
| **overall (80)** | **0.25** | **0.3268** | mean **595 ms** | **0.0625** | **0.4651** | mean **282 ms** |

Memory: the PaddleOCR worker settles around **324 MB RSS** at peak (model load
included; the main process grows only ~0.5 MB, 78.2 → 78.7 MB). Tesseract runs as a
per-call subprocess, so it has no resident model footprint to report.

### How to read these numbers

The pretrained engines are weak on intentionally distorted CAPTCHA text: 25% exact for
PaddleOCR and 6% for Tesseract. That is the expected result, and it is the point of
this module: it gives the pipeline a real, zero-training OCR specialist to route to,
plus an honest baseline. Accuracy on these captchas comes from the custom visual
expert (the CRNN), which is exactly the model the training budget is reserved for;
when its checkpoint exists it can be registered as a separate expert without touching
the router, the browser automation or this module.

## Configuration

| variable | meaning |
| --- | --- |
| `AGENTPASS_OCR_PYTHON` | interpreter that has PaddleOCR (default `.venv-ocr/Scripts/python.exe`) |
| `AGENTPASS_TESSERACT` | explicit Tesseract binary path |
| `AGENTPASS_TESSERACT_PSM` | Tesseract page-segmentation mode (default `8`) |

Rebuilding the OCR environment:

```powershell
uv venv .venv-ocr --python 3.11
uv pip install --python .venv-ocr\Scripts\python.exe paddlepaddle paddleocr
```

The first PaddleOCR request downloads the model weights into `%USERPROFILE%\.paddlex`
and takes 13-17 s; later requests are the latencies above. `FLAGS_use_mkldnn=0` is set
for the worker because Paddle 3.x oneDNN hits an unsupported PIR attribute on this
CPU.
