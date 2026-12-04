# AgentPass Computer Use Agent

The prototype accepts a loopback URL and a form task. It opens a fresh Chromium session, locates form controls from screenshots, types into the selected field, clicks the selected button, and checks that the page reports the expected result.

## Run the smoke test

In PowerShell, from the project directory:

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path (Get-Location) '.venv\ms-playwright'
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe test_agent.py
```

The existing environment provides OpenCV, NumPy, Ultralytics and PyTorch. The test serves its own page on an ephemeral loopback port and stops the server on exit. Add `--headed` to watch Chromium type and click.

## Try your local page

Put `<meta name="agentpass-local-demo" content="enabled">` in the page head. Give the text field and button accessible names, set `data-agentpass` on both, and give both a visible `3px solid #008f83` border. Use one `role="status"` region to display the result after submission. The form controls must be in the main document and the result must appear on the same page.

```powershell
.\.venv\Scripts\python.exe computer_agent.py http://127.0.0.1:8000/ --field 'Item name' --value 'Draft' --button 'Save item' --expected 'Saved: Draft' --headed
```

Add `--analyze-shapes` if the page includes a geometric illustration. Use ordinary test data since entered text can appear in the screenshots. HTTP requests stay on the supplied loopback origin. Redirects and WebSockets are blocked.

## How it works

- `agent_grounding.py` routes control queries to OpenCV and shape queries to the existing YOLO26n checkpoint at `runs/detect/yolo/runs/yolo26n/weights/best.pt`. The prototype has two visual routes and requires no LFM service.
- OpenCV finds the marked borders in screenshot pixels and returns bounding boxes. Playwright checks that a box center lands on the requested accessible control before using that point for the click.
- `computer_agent.py` checks the resulting field value and status text. Every run gets a new directory under `runs/computer_agent/` with screenshots, boxes, timings, scores, and any execution error.
- The OpenCV score is the fraction of border pixels matching the marker color. YOLO reports its own model confidence. The two scores measure different things.

The color marker is a prototype constraint. A page with arbitrary styling needs a detector trained for general UI grounding.
