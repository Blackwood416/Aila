#!/usr/bin/env python3
"""Chromium Playwright tests for on-demand KaTeX lazy loading in Aila WebUI.

Covers:
  - Initial page load without math issues zero requests to /vendor/katex/*.
  - Rendering a chat message containing inline ($x^2$) and display ($$...$$) LaTeX
    fetches /vendor/katex/katex.min.css and /vendor/katex/katex.min.js exactly once
    and upgrades .md-math-fallback nodes into .katex output.
  - Subsequent math messages render synchronously without additional KaTeX CSS/JS fetches.
"""

from __future__ import annotations

import functools
import http.server
import json
import os
import threading
import unittest
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError as exc:
    raise ImportError(
        "Playwright is required to run tests/server/webui_katex_lazy_test.py. "
        "Install it with: python -m pip install playwright && python -m playwright install chromium"
    ) from exc


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WEBUI_DIR = REPO_ROOT / "src" / "server" / "webui"


class _MockWebUiHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.startswith("/health"):
            self._send_json(
                {
                    "status": "ok",
                    "model_id": "test-model",
                    "active_requests": 0,
                    "max_sessions": 4,
                    "modalities": {"llm": True, "vision": False},
                }
            )
            return
        if self.path.startswith("/v1/models"):
            self._send_json({"data": [{"id": "test-model"}]})
            return
        if self.path.startswith("/api/"):
            self._send_json({"status": "ok"})
            return
        if self.path in ("/logo.svg", "/banner.svg"):
            body = b'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"></svg>'
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def _send_json(self, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def _launch_chromium(pw):
    for executable in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
        if os.path.exists(executable):
            return pw.chromium.launch(
                headless=True,
                executable_path=executable,
                args=["--no-sandbox", "--disable-gpu"],
            )
    return pw.chromium.launch(headless=True, args=["--no-sandbox"])


class WebUiKatexLazyLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        handler = functools.partial(_MockWebUiHandler, directory=str(WEBUI_DIR))
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.httpd.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}/"
        cls.server_thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.server_thread.start()

        cls.pw = None
        cls.browser = None
        try:
            cls.pw = sync_playwright().start()
            cls.browser = _launch_chromium(cls.pw)
        except Exception:
            if cls.browser is not None:
                cls.browser.close()
            if cls.pw is not None:
                cls.pw.stop()
            cls.httpd.shutdown()
            cls.httpd.server_close()
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls.pw.stop()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_zero_katex_requests_without_math_and_single_fetch_on_math(self) -> None:
        context = self.browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        katex_requests: list[str] = []
        page_errors: list[str] = []

        def on_request(req) -> None:
            url = req.url
            if "/vendor/katex/" in url:
                path_part = url.split(f":{self.port}", 1)[-1]
                katex_requests.append(path_part)

        page.on("request", on_request)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        try:
            # 1. Load WebUI with a plain-text chat session (no LaTeX math).
            page.goto(self.base_url, wait_until="networkidle")
            page.wait_for_function("() => Boolean(window.AilaMarkdown && typeof window.AilaMarkdown.render === 'function')")
            self.assertEqual(katex_requests, [], f"Expected zero /vendor/katex/* requests on plain load, got {katex_requests}")
            self.assertFalse(page.evaluate("() => Boolean(window.katex)"), "window.katex must not be loaded on plain load")

            # Render plain markdown without math
            page.evaluate(
                """() => {
                    const host = document.createElement('div');
                    host.id = 'lazy-katex-test-host';
                    host.innerHTML = window.AilaMarkdown.render('Plain text with $5 and $10 prices.');
                    document.body.appendChild(host);
                }"""
            )
            page.wait_for_timeout(150)
            self.assertEqual(katex_requests, [], f"Non-math message must not trigger KaTeX fetches: {katex_requests}")

            # 2. Render a message containing inline and display LaTeX math.
            page.evaluate(
                """() => {
                    const host = document.getElementById('lazy-katex-test-host');
                    host.innerHTML = window.AilaMarkdown.render(
                        'Inline formula $x^2 + y^2 = z^2$ and display:\\n\\n$$\\n\\\\int_0^1 x^2 \\\\, dx = \\\\frac{1}{3}\\n$$'
                    );
                }"""
            )
            page.wait_for_function(
                """() => {
                    const host = document.getElementById('lazy-katex-test-host');
                    return Boolean(
                        window.katex &&
                        host &&
                        host.querySelectorAll('.katex').length >= 2 &&
                        host.querySelectorAll('[data-katex-pending]').length === 0 &&
                        host.querySelectorAll('.md-math-fallback').length === 0
                    );
                }""",
                timeout=10000,
            )

            css_fetches = [p for p in katex_requests if p == "/vendor/katex/katex.min.css"]
            js_fetches = [p for p in katex_requests if p == "/vendor/katex/katex.min.js"]
            self.assertEqual(len(css_fetches), 1, f"Expected exactly 1 KaTeX CSS fetch, got {css_fetches}")
            self.assertEqual(len(js_fetches), 1, f"Expected exactly 1 KaTeX JS fetch, got {js_fetches}")

            # 3. Subsequent math render must be synchronous and not re-fetch CSS/JS.
            sync_result = page.evaluate(
                """() => {
                    const html = window.AilaMarkdown.render('Follow-up $E = mc^2$');
                    return {
                        hasKatex: html.includes('class="katex"'),
                        hasPending: html.includes('data-katex-pending'),
                        hasFallback: html.includes('md-math-fallback'),
                    };
                }"""
            )
            self.assertTrue(sync_result["hasKatex"], f"Expected synchronous KaTeX HTML: {sync_result}")
            self.assertFalse(sync_result["hasPending"])
            self.assertFalse(sync_result["hasFallback"])
            self.assertEqual(len([p for p in katex_requests if p == "/vendor/katex/katex.min.css"]), 1)
            self.assertEqual(len([p for p in katex_requests if p == "/vendor/katex/katex.min.js"]), 1)
            self.assertEqual(page_errors, [], f"Unexpected page errors: {page_errors}")
        finally:
            context.close()

    def test_failed_katex_load_removes_failed_tags_and_recovers_on_retry(self) -> None:
        context = self.browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        katex_requests: list[str] = []
        page_errors: list[str] = []
        aborted = {"js": False, "css": False}

        def on_request(req) -> None:
            url = req.url
            if "/vendor/katex/" in url:
                path_part = url.split(f":{self.port}", 1)[-1]
                katex_requests.append(path_part)

        def intercept_js(route) -> None:
            if not aborted["js"]:
                aborted["js"] = True
                route.abort("failed")
            else:
                route.continue_()

        def intercept_css(route) -> None:
            if not aborted["css"]:
                aborted["css"] = True
                route.abort("failed")
            else:
                route.continue_()

        page.on("request", on_request)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.route("**/vendor/katex/katex.min.js", intercept_js)
        page.route("**/vendor/katex/katex.min.css", intercept_css)

        try:
            page.goto(self.base_url, wait_until="networkidle")
            page.wait_for_function("() => Boolean(window.AilaMarkdown && typeof window.AilaMarkdown.render === 'function')")

            # 1. First math render triggers KaTeX fetch, which is aborted.
            first_result = page.evaluate(
                """async () => {
                    const host = document.createElement('div');
                    host.id = 'retry-katex-test-host';
                    host.innerHTML = window.AilaMarkdown.render(
                        'Inline $a^2 + b^2 = c^2$ and display:\\n\\n$$\\n\\\\sum_{i=1}^{n} i = \\\\frac{n(n+1)}{2}\\n$$'
                    );
                    document.body.appendChild(host);
                    const loaded = await window.AilaMarkdown.ensureKatexLoaded();
                    return {
                        loaded: Boolean(loaded),
                        hasKatexGlobal: Boolean(window.katex),
                        pendingCount: host.querySelectorAll('[data-katex-pending]').length,
                        fallbackCount: host.querySelectorAll('.md-math-fallback').length,
                        scriptTags: document.head.querySelectorAll('script[src="/vendor/katex/katex.min.js"]').length,
                    };
                }"""
            )
            self.assertFalse(first_result["loaded"], f"First aborted load must resolve null: {first_result}")
            self.assertFalse(first_result["hasKatexGlobal"], "window.katex must remain unset after failed load")
            self.assertGreaterEqual(first_result["pendingCount"], 2, f"Expected pending math nodes: {first_result}")
            self.assertGreaterEqual(first_result["fallbackCount"], 2, f"Expected fallback math nodes: {first_result}")
            self.assertEqual(first_result["scriptTags"], 0, "Failed KaTeX script tag must be removed from document.head")

            # Wait for the aborted stylesheet link error handler to clean up the failed <link> tag as well.
            page.wait_for_function(
                """() => document.head.querySelectorAll('link[href="/vendor/katex/katex.min.css"]').length === 0""",
                timeout=5000,
            )

            # 2. Retry ensureKatexLoaded: must re-fetch KaTeX CSS+JS, settle, and hydrate pending math.
            retry_result = page.evaluate(
                """async () => {
                    const loaded = await window.AilaMarkdown.ensureKatexLoaded();
                    const host = document.getElementById('retry-katex-test-host');
                    return {
                        loaded: Boolean(loaded && typeof loaded.renderToString === 'function'),
                        hasKatexGlobal: Boolean(window.katex && typeof window.katex.renderToString === 'function'),
                        katexCount: host.querySelectorAll('.katex').length,
                        pendingCount: host.querySelectorAll('[data-katex-pending]').length,
                        fallbackCount: host.querySelectorAll('.md-math-fallback').length,
                        scriptTags: document.head.querySelectorAll('script[src="/vendor/katex/katex.min.js"]').length,
                        linkTags: document.head.querySelectorAll('link[href="/vendor/katex/katex.min.css"]').length,
                    };
                }"""
            )
            self.assertTrue(retry_result["loaded"], f"Retry must settle with KaTeX loaded: {retry_result}")
            self.assertTrue(retry_result["hasKatexGlobal"], f"window.katex must be available after retry: {retry_result}")
            self.assertGreaterEqual(retry_result["katexCount"], 2, f"Pending math must hydrate into .katex: {retry_result}")
            self.assertEqual(retry_result["pendingCount"], 0, f"No pending attrs should remain: {retry_result}")
            self.assertEqual(retry_result["fallbackCount"], 0, f"No fallback nodes should remain: {retry_result}")
            self.assertEqual(retry_result["scriptTags"], 1, f"Expected 1 KaTeX script tag after retry: {retry_result}")
            self.assertEqual(retry_result["linkTags"], 1, f"Expected 1 KaTeX link tag after retry: {retry_result}")

            js_fetches = [p for p in katex_requests if p == "/vendor/katex/katex.min.js"]
            css_fetches = [p for p in katex_requests if p == "/vendor/katex/katex.min.css"]
            self.assertEqual(len(js_fetches), 2, f"Expected 2 KaTeX JS fetches (failed + retry), got {js_fetches}")
            self.assertEqual(len(css_fetches), 2, f"Expected 2 KaTeX CSS fetches (failed + retry), got {css_fetches}")
            self.assertEqual(page_errors, [], f"Unexpected page errors: {page_errors}")
        finally:
            context.close()


if __name__ == "__main__":
    unittest.main()
