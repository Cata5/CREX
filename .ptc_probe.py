import os, json
from pathlib import Path
ROOT = Path(r'D:\\proiecte\\AgentPass')
browsers = ROOT / '.venv' / 'ms-playwright'
os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(browsers))
from playwright.sync_api import sync_playwright

HTML = '''<!doctype html><html><body style="margin:0">
<div style="height:180px">top</div>
<div style="width:300px;height:65px;border:1px solid #ccc;margin:0 auto;position:relative">
  <iframe name="mock-widget" src="doc.html" style="width:300px;height:65px;border:0;display:block"></iframe>
</div></body></html>'''

DOC = '''<!doctype html><html><body style="margin:0;padding:15px">
<div id="cb" role="checkbox" aria-checked="false" style="width:28px;height:28px;background:#eee"></div>
</body></html>'''

with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    c = b.new_context(viewport={'width': 800, 'height': 600}, device_scale_factor=1)
    page = c.new_page()
    page.route('**/doc.html', lambda r: r.fulfill(status=200, content_type='text/html', body=DOC))
    page.route('**/index.html', lambda r: r.fulfill(status=200, content_type='text/html', body=HTML))
    page.goto('http://127.0.0.1/index.html')
    page.wait_for_timeout(300)
    loc = page.frame_locator('iframe[name=mock-widget]').locator('#cb')
    print('count', loc.count())
    print('bbox', loc.bounding_box())
    h = loc.element_handle()
    print('owner_frame', type(getattr(h, 'owner_frame', None)).__name__ if hasattr(h, 'owner_frame') else 'MISSING')
    f = page.frame(name='mock-widget')
    print('frame name lookup', f is not None, f.url if f else None)
    print('iframe bbox', page.locator('iframe[name=mock-widget]').bounding_box())
    print('hit main', page.evaluate('([x, y]) => document.elementFromPoint(x, y)?.tagName', [220, 220]))
    print('hit frame', f.evaluate('([x, y]) => document.elementFromPoint(x, y)?.id', [5, 5]))
    print('metrics', page.evaluate('() => ({w: innerWidth, h: innerHeight, dpr: devicePixelRatio, sy: scrollY, vv: {w: visualViewport.width, h: visualViewport.height, s: visualViewport.scale}, sx: screenX, ow: outerWidth, iw: innerWidth})'))
    print('dpr2', c.new_page() is not None)
    b.close()
