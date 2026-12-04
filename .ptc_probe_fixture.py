import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path.cwd() / ".venv" / "ms-playwright")
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit, urlencode
from playwright.sync_api import sync_playwright

FIXTURE = Path("tests/mock_checkbox.html")
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        print("GET", self.path)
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
url = "http://127.0.0.1:%d/?%s" % (server.server_address[1], urlencode({"position": "center"}))
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    page.goto(url)
    page.wait_for_timeout(700)
    print("frames:", [(f.name, f.url) for f in page.frames])
    print("body:", page.evaluate("() => document.body.innerHTML.slice(0, 200)"))
    print("iframes:", page.evaluate("() => [...document.querySelectorAll(\"iframe\")].map(f => [f.name, f.src, f.getBoundingClientRect().toJSON()])"))
    print("mock:", page.evaluate("() => window.__agentpassMock"))
    browser.close()
server.shutdown()
