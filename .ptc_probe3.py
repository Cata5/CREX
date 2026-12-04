import os, json
from pathlib import Path
ROOT = Path(r'D:\\proiecte\\AgentPass')
os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(ROOT / '.venv' / 'ms-playwright'))
from playwright.sync_api import sync_playwright
HTML = '''<!doctype html><html><body style="margin:0">
<div style="height:1200px">tall</div>
<div style="width:300px;height:65px;margin:0 auto;position:relative">
  <iframe name="w" src="doc.html" style="width:300px;height:65px;border:0;display:block" title="widget"></iframe>
</div><div style="height:3000px"></div></body></html>'''
DOC = '''<!doctype html><html><body style="margin:0;padding:15px">
<div id="cb" role="checkbox" aria-checked="false" aria-label="Verify you are human" tabindex="0" style="width:28px;height:28px;background:#eee"></div></body></html>'''
with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    c = b.new_context(viewport={'width': 1280, 'height': 720}, device_scale_factor=1.25)
    page = c.new_page()
    page.route('**/doc.html', lambda r: r.fulfill(status=200, content_type='text/html', body=DOC))
    page.route('**/index.html', lambda r: r.fulfill(status=200, content_type='text/html', body=HTML))
    page.goto('http://127.0.0.1/index.html')
    page.wait_for_timeout(200)
    loc = page.frame_locator('iframe[name=w]').locator('#cb')
    print('aria_snapshot:', repr(loc.aria_snapshot()))
    print('scroll into view then bbox')
    loc.scroll_into_view_if_needed()
    print(page.evaluate('() => ({sy: scrollY, vvTop: visualViewport.offsetTop, vvPageTop: visualViewport.pageTop, vvH: visualViewport.height})'))
    print('bbox after scroll', loc.bounding_box())
    page.evaluate('() => window.scrollBy(0, 200)')
    print('bbox after extra scroll', loc.bounding_box())
    cdp = c.new_cdp_session(page)
    cdp.send('Emulation.setPageScaleFactor', {'pageScaleFactor': 2})
    page.wait_for_timeout(150)
    print('zoom metrics', page.evaluate('() => ({s: visualViewport.scale, vw: visualViewport.width, vh: visualViewport.height, ol: visualViewport.offsetLeft, ot: visualViewport.offsetTop, pl: visualViewport.pageLeft, pt: visualViewport.pageTop, sy: scrollY})'))
    print('bbox under zoom', loc.bounding_box())
    page.evaluate('() => { visualViewport.scrollTo ? 0 : 0; }')
    print('elementFromPoint main at bbox center', page.evaluate('([x,y]) => { const e = document.elementFromPoint(x,y); return e && (e.tagName); }', [640, 200]))
    print('elementFromPoint frame', page.frames[1].evaluate('([x,y]) => { const e = document.elementFromPoint(x,y); return e && (e.id || e.tagName); }', [100, 25]))
    b.close()
