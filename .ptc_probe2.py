import os, json
from pathlib import Path
ROOT = Path(r'D:\\proiecte\\AgentPass')
os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(ROOT / '.venv' / 'ms-playwright'))
from playwright.sync_api import sync_playwright
HTML = '''<!doctype html><html><body style="margin:0">
<div id=box style="width:300px;height:65px;margin:100px auto;position:relative">
  <iframe name="w" src="doc.html" style="width:300px;height:65px;border:0;display:block" title="widget"></iframe>
</div><div style="height:2000px"></div></body></html>'''
DOC = '''<!doctype html><html><body style="margin:0;padding:15px">
<div id="cb" role="checkbox" aria-checked="false" style="width:28px;height:28px;background:#eee">
</div><script>window.__ev=[];document.addEventListener('pointerdown',e=>{window.__ev.push([e.clientX,e.clientY,e.offsetX])});document.addEventListener('mousemove',e=>{window.__ev.push(['m',e.clientX,e.clientY])});</script></body></html>'''
with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    c = b.new_context(viewport={'width': 800, 'height': 600}, device_scale_factor=2)
    page = c.new_page()
    page.route('**/doc.html', lambda r: r.fulfill(status=200, content_type='text/html', body=DOC))
    page.route('**/index.html', lambda r: r.fulfill(status=200, content_type='text/html', body=HTML))
    page.goto('http://127.0.0.1/index.html')
    page.wait_for_timeout(200)
    loc = page.frame_locator('iframe[name=w]').locator('#cb')
    h = loc.element_handle()
    f = h.owner_frame()
    print('dpr', page.evaluate('() => devicePixelRatio'), 'bbox', loc.bounding_box())
    try:
        snap = page.accessibility.snapshot(root=h)
        print('ax snapshot', json.dumps(snap)[:300])
    except Exception as e:
        print('ax error', type(e).__name__, str(e)[:200])
    cdp = c.new_cdp_session(page)
    cdp.send('Emulation.setPageScaleFactor', {'pageScaleFactor': 2})
    page.wait_for_timeout(200)
    print('after zoom metrics', page.evaluate('() => ({s: visualViewport.scale, vw: visualViewport.width, vh: visualViewport.height, iw: innerWidth, ih: innerHeight, sw: screenX, ow: outerWidth})'))
    print('after zoom bbox', loc.bounding_box())
    bb = loc.bounding_box()
    x = bb['x'] + bb['width']/2; y = bb['y'] + bb['height']/2
    print('target', x, y)
    ip = page.locator('iframe[name=w]').bounding_box()
    print('iframe', ip)
    print('hit main', page.evaluate('([x, y]) => { const e = document.elementFromPoint(x, y); return e && (e.tagName + " " + e.getAttribute("name")); }', [x, y]))
    print('hit frame', f.evaluate('([x, y]) => { const e = document.elementFromPoint(x, y); return e && (e.id || e.tagName); }', [x - ip['x'], y - ip['y']]))
    page.mouse.move(x, y, steps=10)
    page.mouse.click(x, y)
    page.wait_for_timeout(200)
    print('frame events', f.evaluate('() => window.__ev.slice(-3)'))
    print('state', loc.evaluate('(el) => el.getAttribute("aria-checked")'))
    page.set_viewport_size({'width': 1024, 'height': 768})
    page.wait_for_timeout(200)
    print('after resize bbox', loc.bounding_box(), page.evaluate('() => ({iw: innerWidth, vw: visualViewport.width, s: visualViewport.scale})'))
    b.close()
