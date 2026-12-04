import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path.cwd() / ".venv" / "ms-playwright")
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright

FIXTURE = Path("tests/mock_checkbox.html")
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if urlsplit(self.path).path not in ("/", "/mock_checkbox.html"):
            self.send_error(404); return
        body = FIXTURE.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
server = ThreadingHTTPServer(("127.0.0.1", 0), H)
Thread(target=server.serve_forever, daemon=True).start()
url = "http://127.0.0.1:%d/?position=center" % server.server_address[1]
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    context = browser.new_context(viewport={"width": 1600, "height": 900})
    page = context.new_page()
    page.goto(url); page.wait_for_timeout(500)
    cdp = context.new_cdp_session(page)
    for zoom in (0.5, 0.75, 0.8, 0.9, 1.0, 1.25, 1.5, 1.75, 2.0):
        cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": zoom})
        page.wait_for_timeout(120)
        info = page.evaluate("() => ({scale: visualViewport.scale, vw: visualViewport.width, vh: visualViewport.height, iw: innerWidth, ih: innerHeight})")
        print(zoom, info)
    browser.close()
server.shutdown()
