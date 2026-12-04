# MTCaptcha demo support

The MTCaptcha widget on <https://2captcha.com/demo/mtcaptcha> is now a third benchmark
category next to Text Captcha and Normal (OCR) Captcha. Browser automation and model
inference stay separate: a thin adapter observes the widget and hands the challenge
image to the existing orchestrator; nothing about the answer is hardcoded and no
third-party solving service is called.

Scope is deliberately narrow: only `2captcha.com/demo/mtcaptcha` is accepted. The
adapter refuses any other origin, so it cannot be pointed at a live MTCaptcha
deployment on someone else's site.

## Reused before building

| Component | File | Reuse |
| --- | --- | --- |
| Router and experts | `captcha_orchestrator.py` | `route()`, `ROUTES`, `Prediction`, `Decision` unchanged. `solve()` gained one optional argument (`image_variants`) and one safety rule. |
| LFM client | `backend.py` | Unchanged; text-only `chat()` still does routing and direct answers. |
| Pretrained OCR | `ocr_expert.py` | The PaddleOCR worker, timeouts and `OCRResult` are reused. Only `read_consensus()` is new. |
| Persistent OCR process | `ocr_bridge.py` | Unchanged; MTCaptcha images go through the same worker. |
| Demo skeleton | `demo/demo_ocr_captcha.py` | Same flow: open page, assert origin, capture challenge, `solve()`, submit, record outcome, write `attempts.jsonl` + `summary.json`. |
| Summary and artifacts | `demo/summary.py` (extracted) | Both existing demos now share `summarize()` instead of carrying a copy. |
| Playwright conventions | `demo/*.py` | `PLAYWRIGHT_BROWSERS_PATH` fallback, headed by default, `--rounds/--headless/--hold-seconds`, `runs/<category>/run-<id>/`. |

The extraction of `demo/summary.py` is the only edit to existing demo code besides the
move into `demo/` and the import path in `benchmark_ocr.py`.

## New pieces

| File | Purpose |
| --- | --- |
| `mtcaptcha_adapter.py` | Pure `classify(snapshot)` state machine, `parse_widget_src()` metadata parser, and a Playwright `MtcaptchaAdapter` (detect, read image, type, submit, reset). No model calls. |
| `image_preprocessing.py` | `to_png()` normalises GIF/JPEG/WebP to RGB PNG (MTCaptcha embeds a GIF); `ocr_variants()` renders the five channel/contrast views used for voting. |
| `ocr_expert.read_consensus()` | Runs the single pretrained engine over several renderings and returns the majority text with mean confidence and summed latency. |
| `demo/mtcaptcha_demo.py` | Zero-argument runner: detect, OCR, route, type, submit, log. |
| `tests/test_mtcaptcha_adapter.py`, `tests/fixtures/mtcaptcha_snapshots.json` | State-machine fixtures, metadata, GIF normalisation, consensus and orchestrator wiring. 11 tests, no browser or network. |

## Dependency diagram

    demo/mtcaptcha_demo.py
      |-- mtcaptcha_adapter.py -------- image_preprocessing.to_png()
      |     |                            (GIF -> RGB PNG)
      |     +-- Playwright: iframe DOM, verified token, Check/Reset
      |-- image_preprocessing.ocr_variants()
      +-- captcha_orchestrator.solve(instruction, image, variants)
            |-- backend.chat() ............ LFM3-1.7B, text only
            +-- ocr_expert.read_consensus()
                  +-- ocr_bridge.py ....... persistent PaddleOCR worker

## Widget facts the adapter relies on

- Outer page: the widget lives in `#mtcaptcha-iframe-1` and fills the hidden
  `#mtcaptcha-verifiedtoken-1` only after a correct answer. The demo submits with
  `button[data-action=demo_action]` ("Check") and resets with "Reset".
- Inside the iframe: `#mtcap-image-1` is the visible challenge `<div>`,
  `#mtcap-image-nocss-1` is a hidden `<img>` whose data URI carries the same bytes,
  `#mtcap-inputtext-1` is the answer field, `#mtcap-alert-msg-1` is the error card and
  `#desc4InputText-1` is the accessibility hint.
- The hidden image is used directly, so no screenshot scaling can blur the glyphs.
  Screenshotting the visible element remains as a fallback.
- The iframe URL carries the supported metadata: `sitekey`, `iframeId`, `widgetSize`,
  `challengeType`, `host`, `serviceDomain`. The demo records them per attempt.

## Detection states

`classify()` is pure and fixture-tested:

| State | Signal |
| --- | --- |
| `absent` | no `#mtcaptcha-iframe-1` on the page |
| `loading` | iframe and `#mtcap-main-1` exist, but no image yet |
| `challenge` | image data URI present and the answer field is visible |
| `verified` | `#mtcaptcha-verifiedtoken-1` holds a value |
| `error` | visible `#mtcap-alert-msg-1` card with text (for example a network failure) |
| `timeout` | iframe appeared but never reached a usable state (returned by `detect()`, not `classify()`) |

Detection polls for up to 20 s; a cold widget load was measured at about 6 s.

## Interaction rules

- The answer is typed with `press_sequentially` so the widget's own keystroke handlers
  see it; a programmatic `fill()` alone does not start auto-validation.
- MTCaptcha validates input itself after a short debounce and then either sets the
  verified token or shows "verification failed" / "characters missing". The demo waits
  for that signal, and only calls "Check" once the token exists.
- A rejected answer costs nothing and does not consume the paid API; the demo does not
  resubmit.
- "Reset" loads a fresh challenge between rounds; if the image is unchanged the page is
  reloaded. The refresh button inside the widget is never clicked mid-flow.

## Commands

    .venv\Scripts\python.exe demo\mtcaptcha_demo.py
    .venv\Scripts\python.exe demo\mtcaptcha_demo.py --headless --rounds 3 --hold-seconds 0
    $env:PYTHONPATH=(Get-Location).Path; .venv\Scripts\python.exe -m unittest discover -s tests -v

## Results

- Unit tests: 11/11 pass in about 0.08 s.
- Live MTCaptcha demo, 3 rounds headless: 1 passed, 2 rejected
  (`AwJ`, `SAKD`, `jBsOb`); accuracy 33.3%, routing about 16.1 s mean, OCR about
  9.2 s mean.
- Earlier live probe sessions that shaped the design: 3 passes in the first 5 attempts
  after switching to multi-variant consensus (for example `2BAP2bA`, `7JMj4YA`,
  `OQjCFI`), including one rejected short read (`UOY`).

Accuracy is limited by the occlusion blobs painted over the characters. The variants
reduce that noise but do not remove it; an overlay-suppression prototype was measured
and did not remove any blob, so it was dropped rather than shipped unproven.

## Differences from the other demos

- The MTCaptcha answer is validated by the widget before "Check", so a rejection is
  recorded without a page-level failure message.
- The image arrives as GIF inside a cross-origin iframe; the adapter normalises it with
  `to_png()` before OCR. That is why the shared preprocessing module exists.
- `solve()` now applies two deterministic guards: an `ocr_text` route with no image
  falls back to `text_question`, and a `text_question` route with an image is overridden
  to `ocr_text`. The 1.7B router once answered an MTCaptcha instruction with a prose
  sentence; with a picture in hand the correct route is always `ocr_text`. The moved
  Text Captcha demo now passes no image at all, because its form screenshot is only an
  artifact and must not look like an OCR challenge.
