import os, json
from pathlib import Path
ROOT = Path(r'D:\\proiecte\\AgentPass')
os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(ROOT / '.venv' / 'ms-playwright'))
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(headless=True)
    c = b.new_context(viewport={'width': 1024, 'height': 768}, device_scale_factor=1)
    page = c.new_page()
    page.set_content('<html><body><p>hi</p></body></html>')
    cdp = c.new_cdp_session(page)
    try:
        info = cdp.send('Browser.getWindowForTarget')
        print('window', json.dumps(info))
        print('bounds', json.dumps(cdp.send('Browser.getWindowBounds', {'windowId': info['windowId']})))
    except Exception as e:
        print('cdp error', type(e).__name__, str(e)[:200])
    print('screen', page.evaluate('() => ({sx: screenX, sy: screenY, ow: outerWidth, oh: outerHeight, iw: innerWidth, ih: innerHeight, avail: [screen.availWidth, screen.availHeight], sw: screen.width, sh: screen.height})'))
    b.close()
