# Live ClickCaptcha demo

This is the live path for the vendor's public ClickCaptcha demo:
<https://2captcha.com/demo/clickcaptcha>. It captures the actual challenge image
with Playwright, asks the local LFM3-VL model for the white line drawings, clicks
them in the page, and reads the page's own success/error feedback.

## Scope

- The browser adapter accepts only `https://2captcha.com/demo/clickcaptcha`. It does
  not run on arbitrary sites and does not fetch tokens, forge state, or call a
  third-party solver.
- The model only locates the drawings. It is not given the answer, the target names,
  or fixed coordinates, and nothing about the challenge is hardcoded.
- The page is a public vendor test page. Use it for the demo only.

## Files

| file | role |
| --- | --- |
| `click_captcha_adapter.py` | Playwright adapter: URL guard, challenge screenshot, normalized-to-client mapping, clicks, Check/Reset, success/error state |
| `click_visual.py` | LFM3-VL prompt, JSON validation, normalized points, candidate order search |
| `demo/clickcaptcha_demo.py` | live step-by-step runner and artifacts |
| `click_coordinates.py` | shared coordinate conversions; the adapter does not duplicate them |
| `tests/test_click_captcha_adapter.py` | URL guard, state classification, JSON parsing, order search, upscaling |

## How it runs

1. Playwright opens the page and waits for `img[alt="clickcaptcha example"]` to
   decode, then screenshots the image element. Blank screenshots are rejected.
2. The 200x230 image is upscaled 5x and sent to LFM3-VL. The prompt says the top
   strip is the click-order legend and the lower photo contains the same objects as
   separate white line drawings. The model returns one normalized center per
   drawing, ordered top-to-bottom; legend icons and text are excluded.
3. `click_coordinates.image_to_element` maps each normalized point into the image's
   current client rectangle. Playwright clicks it, and the adapter waits for the
   page's numbered marker to confirm the click landed.
4. Check is pressed. `Captcha is passed successfully!` means pass;
   `ClickCaptcha solved incorrectly, please try again.` means the order was wrong.
5. The model finds the drawings reliably but sometimes returns them top-to-bottom
   instead of in legend order. The first attempt uses that model order; if the page
   rejects it, the demo enumerates the remaining permutations and uses the page
   feedback to pick the next one. With three objects that is at most six checks;
   `--max-attempts` caps it. This is feedback-driven disambiguation, not a stored
   answer.
6. Reset clears the markers between attempts. A successful round resets before the
   next round.

## Run it

```powershell
.venv\Scripts\python.exe demo\clickcaptcha_demo.py
.venv\Scripts\python.exe demo\clickcaptcha_demo.py --headed --rounds 2
.venv\Scripts\python.exe demo\clickcaptcha_demo.py --rounds 3 --max-attempts 6
```

Options: `--headed`, `--rounds`, `--timeout` (per model call), `--max-attempts`,
`--viewport`, `--pause`.

Each run writes to `runs/clickcaptcha/run-*/` (gitignored):

- `challenge-01.png` — exact image the model saw;
- `targets-01.png` — numbered crosshairs over the predicted centers;
- `attempt-01-01.png` and `outcome-01.png` — widget after clicks and after the result;
- `attempts.jsonl` — order, mapped client coordinates, marker number, outcome,
  feedback, latency;
- `summary.json` — per-round targets, visual latency, attempts, pass count, means.

The console prints the same steps: challenge size/image id, each predicted point,
each mapped click, each attempt order, and the page result.

## Measured result

On the local LFM3-VL server (`LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M`), 4 of 4 live rounds
passed. Every round passed on the second check; the first model order was
top-to-bottom, and the second check swapped the middle/bottom objects. Visual
localization took 12–23 s per round (18.1 s mean).

This is one fixed vendor demo image. The result demonstrates the browser handoff and
the feedback loop; it does not establish accuracy on other ClickCaptcha deployments.

## Limits

- The visual model locates the line drawings, not their semantic labels. The
  permutation fallback is what resolves the legend order; it is intentionally
  capped and is not a general-purpose click solver.
- If the model misses or invents a drawing, the demo logs the failure and stops that
  round rather than clicking blindly forever.
- Three objects mean six possible orders. More objects grow factorially; keep
  `--max-attempts` small.
- The demo is a standalone live path, not a route in `captcha_orchestrator.py`.

## Tests

```powershell
$env:PYTHONPATH=(Get-Location).Path
.venv\Scripts\python.exe -m unittest tests.test_click_captcha_adapter -v
```

