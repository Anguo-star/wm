"""Check the standalone LLM plan; requires Playwright and a Chromium install."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'reports/nanoastra_fineart_semantic_world_model_roadmap.html'


def run():
    with sync_playwright() as p:
        options = {'headless': True}
        if os.environ.get('WM_CHROMIUM_EXECUTABLE'):
            options['executable_path'] = os.environ['WM_CHROMIUM_EXECUTABLE']
        browser = p.chromium.launch(**options)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, reduced_motion='reduce')
        errors, requests = [], []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('request', lambda request: requests.append(request.url))
        page.goto(PLAN.as_uri())
        page.wait_for_function('document.querySelector("#blueprint img").naturalWidth > 0')
        assert 'LLM 统一操控' in page.title()
        assert page.locator('#sidenav a').count() == 5
        assert page.locator('main > section').count() == 5
        assert page.locator('#experiments, #runtime, #platform').count() == 0
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert page.locator('#blueprint img').get_attribute('src').startswith('data:image/')
        assert page.locator('a[href="../index.html"]').count() >= 1
        page.screenshot(path='/tmp/wm-llm-plan-desktop.png')

        page.locator('#sidenav a[href="#datasets"]').click()
        page.locator('#wm-source-search').fill('Honey')
        assert page.locator('#wm-source-table tbody tr:visible').count() == 1
        assert page.locator('#wm-source-count').inner_text() == '1 / 6 项'
        page.locator('#wm-source-search').fill('not-a-dataset')
        assert page.locator('#wm-source-table tbody tr:visible').count() == 0
        page.locator('#wm-source-search').fill('')
        assert page.locator('#wm-source-table tbody tr:visible').count() == 6
        assert page.locator('#datasets a[href="https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data"]').count() >= 1

        page.evaluate('location.hash = "history-example"')
        page.wait_for_function('document.getElementById("history-example").open')
        assert 'executed_prefix' in page.locator('#history-example').inner_text()
        assert '<IMAGE_4>' in page.locator('#examples').inner_text()
        assert '<think></think>' in page.locator('#examples').inner_text()
        page.locator('#history-example summary').click()

        page.locator('#wm-source-search').fill('Honey')
        page.evaluate('window.dispatchEvent(new Event("beforeprint"))')
        assert page.locator('details:not([open])').count() == 0
        assert page.locator('#wm-source-table tbody tr[hidden]').count() == 0
        page.evaluate('window.dispatchEvent(new Event("afterprint"))')
        assert page.locator('#wm-source-table tbody tr[hidden]').count() == 5
        assert not page.locator('#history-example').evaluate('(el) => el.open')
        page.locator('#wm-source-search').fill('')

        page.set_viewport_size({'width': 390, 'height': 844})
        for section in ['overview', 'design', 'datasets', 'data-plan', 'examples']:
            page.evaluate('(id) => { location.hash = id; }', section)
            page.wait_for_timeout(100)
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), section
        page.evaluate('location.hash = "datasets"')
        page.wait_for_timeout(150)
        page.screenshot(path='/tmp/wm-llm-plan-mobile.png')
        page.evaluate('location.hash = "overview"')
        page.wait_for_timeout(150)
        page.screenshot(path='/tmp/wm-llm-plan-mobile-overview.png')

        no_js = browser.new_page(java_script_enabled=False, viewport={'width': 390, 'height': 844})
        no_js.goto(PLAN.as_uri())
        assert no_js.locator('#wm-source-table tbody tr').count() == 6
        assert no_js.evaluate('document.documentElement.scrollWidth <= innerWidth')
        no_js.locator('#history-example summary').click()
        assert no_js.locator('#history-example').evaluate('(el) => el.open')
        assert not errors, errors
        assert not any(url.startswith(('https://', 'http://')) for url in requests), requests
        browser.close()
        print('LLM plan passed: offline image, five sections, six-source filtering, prompt/history examples, print state, desktop/mobile and no-JS.')


if __name__ == '__main__':
    run()
