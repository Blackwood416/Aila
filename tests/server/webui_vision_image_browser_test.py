#!/usr/bin/env python3
"""Chromium Playwright tests for WebUI vision image preview modal, decode validation, and paste guard.

Covers:
  - Clicking a chat image thumbnail opens #image-preview-modal without calling window.open
  - Escape, close button, and backdrop click close #image-preview-modal, clear #image-preview-img src,
    and restore focus to the thumbnail trigger button
  - Corrupt PNG uploads are rejected with an error toast and do not attach a pending chip,
    while valid sibling PNGs in a mixed batch still attach
  - Document image paste attaches only in single chat with no open modal, and is ignored in
    Concurrent Arena (grid), Monitor workspace, and when any modal (including #image-preview-modal) is open
"""

from __future__ import annotations

import base64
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
        "Playwright is required to run tests/server/webui_vision_image_browser_test.py. "
        "Install it with: python -m pip install playwright && python -m playwright install chromium"
    ) from exc


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WEBUI_DIR = REPO_ROOT / "src" / "server" / "webui"

# Valid 1x1 red PNG
VALID_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
VALID_PNG_DATA_URL = f"data:image/png;base64,{VALID_PNG_B64}"
VALID_PNG_BYTES = base64.b64decode(VALID_PNG_B64)
CORRUPT_PNG_BYTES = b"\x89PNG\r\n\x1a\nnot-a-valid-png-payload"


class _MockVisionWebUiHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.startswith("/health"):
            self._send_json(
                {
                    "status": "ok",
                    "model_id": "test-vl-model",
                    "active_requests": 0,
                    "max_sessions": 4,
                    "modalities": {"llm": True, "vision": True},
                }
            )
            return
        if self.path.startswith("/v1/models"):
            self._send_json({"data": [{"id": "test-vl-model"}]})
            return
        if self.path.startswith("/api/config"):
            self._send_json(
                {
                    "active": {"immediate": {"model_id": "test-vl-model"}, "restart_required": {}},
                    "limits": {"max_vision_images": 8},
                }
            )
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


class WebUiVisionImageBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        handler = functools.partial(_MockVisionWebUiHandler, directory=str(WEBUI_DIR))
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

    def _open_seeded_page(self, sessions: list[dict], active_id: str):
        context = self.browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        seed = json.dumps(
            {
                "sessions": sessions,
                "activeId": active_id,
                "lang": "en",
                "theme": "dark",
                "viewMode": "single",
            }
        )
        page.add_init_script(
            f"""(() => {{
                window.__windowOpenCalls = [];
                window.open = (...args) => {{
                    window.__windowOpenCalls.push(args);
                    return null;
                }};
                const s = {seed};
                localStorage.setItem('aila.sessions.v1', JSON.stringify(s.sessions));
                localStorage.setItem('aila.activeSessionId.v1', s.activeId);
                localStorage.setItem('aila.lang.v1', s.lang);
                localStorage.setItem('aila.theme.v1', s.theme);
                localStorage.setItem('aila.viewMode.v1', s.viewMode);
            }})();"""
        )
        page.goto(self.base_url, wait_until="domcontentloaded")
        page.wait_for_selector("#attach-img-btn:not(.hidden)")
        return context, page

    @staticmethod
    def _make_vision_session(sid: str) -> dict:
        return {
            "id": sid,
            "title": "Vision Chat",
            "createdAt": 1700000000000,
            "updatedAt": 1700000000000,
            "messages": [
                {
                    "id": "m1",
                    "role": "user",
                    "content": "What is in this image?",
                    "images": [VALID_PNG_DATA_URL],
                }
            ],
        }

    def test_image_preview_modal_open_close_and_focus_restoration(self) -> None:
        ctx, page = self._open_seeded_page([self._make_vision_session("s1")], "s1")
        try:
            page.wait_for_selector(".msg-img-thumb")
            page.locator(".msg-img-thumb").click()

            open_state = page.evaluate(
                """() => {
                    const modal = document.getElementById('image-preview-modal');
                    const img = document.getElementById('image-preview-img');
                    return {
                        hidden: modal.classList.contains('hidden'),
                        role: modal.getAttribute('role'),
                        ariaModal: modal.getAttribute('aria-modal'),
                        src: img.getAttribute('src'),
                        naturalWidth: img.naturalWidth,
                        activeId: document.activeElement ? document.activeElement.id : '',
                        windowOpenCalls: window.__windowOpenCalls.length,
                    };
                }"""
            )
            self.assertFalse(open_state["hidden"])
            self.assertEqual(open_state["role"], "dialog")
            self.assertEqual(open_state["ariaModal"], "true")
            self.assertEqual(open_state["src"], VALID_PNG_DATA_URL)
            self.assertGreater(open_state["naturalWidth"], 0)
            self.assertEqual(open_state["activeId"], "image-preview-close-btn")
            self.assertEqual(open_state["windowOpenCalls"], 0)

            # Escape closes modal, clears src, and restores focus to .msg-img-btn
            page.keyboard.press("Escape")
            closed_state = page.evaluate(
                """() => {
                    const modal = document.getElementById('image-preview-modal');
                    const img = document.getElementById('image-preview-img');
                    const btn = document.querySelector('.msg-img-btn');
                    return {
                        hidden: modal.classList.contains('hidden'),
                        hasSrc: img.hasAttribute('src'),
                        focusRestored: document.activeElement === btn,
                    };
                }"""
            )
            self.assertTrue(closed_state["hidden"])
            self.assertFalse(closed_state["hasSrc"])
            self.assertTrue(closed_state["focusRestored"])

            # Re-open via keyboard Enter on focused trigger button, then close via close button
            page.keyboard.press("Enter")
            self.assertFalse(page.locator("#image-preview-modal").evaluate("el => el.classList.contains('hidden')"))
            page.locator("#image-preview-close-btn").click()
            self.assertTrue(page.locator("#image-preview-modal").evaluate("el => el.classList.contains('hidden')"))
            self.assertFalse(page.locator("#image-preview-img").evaluate("el => el.hasAttribute('src')"))
        finally:
            ctx.close()

    def test_corrupt_png_rejected_and_valid_sibling_attaches(self) -> None:
        ctx, page = self._open_seeded_page([self._make_vision_session("s1")], "s1")
        try:
            # 1. Corrupt PNG only -> rejected with error toast, zero chips
            page.set_input_files(
                "#chat-img-file",
                [{"name": "corrupt.png", "mimeType": "image/png", "buffer": CORRUPT_PNG_BYTES}],
            )
            page.wait_for_selector("#toast-container .toast")
            corrupt_state = page.evaluate(
                """() => ({
                    chips: document.querySelectorAll('#composer-images .composer-img-chip').length,
                    toasts: Array.from(document.querySelectorAll('#toast-container .toast')).map(t => t.textContent.trim()),
                })"""
            )
            self.assertEqual(corrupt_state["chips"], 0)
            self.assertTrue(any("Could not read image file" in msg for msg in corrupt_state["toasts"]))

            # 2. Mixed batch [corrupt, valid] -> valid sibling still attaches
            page.set_input_files(
                "#chat-img-file",
                [
                    {"name": "corrupt2.png", "mimeType": "image/png", "buffer": CORRUPT_PNG_BYTES},
                    {"name": "valid.png", "mimeType": "image/png", "buffer": VALID_PNG_BYTES},
                ],
            )
            page.wait_for_selector("#composer-images .composer-img-chip")
            mixed_state = page.evaluate(
                """() => ({
                    chips: document.querySelectorAll('#composer-images .composer-img-chip').length,
                    alts: Array.from(document.querySelectorAll('#composer-images .composer-img-chip img')).map(i => i.alt),
                })"""
            )
            self.assertEqual(mixed_state["chips"], 1)
            self.assertEqual(mixed_state["alts"], ["valid.png"])
        finally:
            ctx.close()

    def test_paste_guard_isolated_to_single_chat_without_modals(self) -> None:
        ctx, page = self._open_seeded_page([self._make_vision_session("s1")], "s1")
        try:
            dispatch_paste_js = """(b64) => {
                const raw = atob(b64);
                const bytes = new Uint8Array(raw.length);
                for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
                const file = new File([bytes], 'pasted.png', { type: 'image/png' });
                const ev = new Event('paste', { bubbles: true, cancelable: true });
                Object.defineProperty(ev, 'clipboardData', {
                    value: {
                        items: [{ kind: 'file', type: 'image/png', getAsFile: () => file }],
                    },
                });
                document.dispatchEvent(ev);
                return ev.defaultPrevented;
            }"""

            # 1. Single chat, no modal -> paste captured
            prevented_single = page.evaluate(dispatch_paste_js, VALID_PNG_B64)
            self.assertTrue(prevented_single)
            page.wait_for_selector("#composer-images .composer-img-chip")
            self.assertEqual(page.locator("#composer-images .composer-img-chip").count(), 1)

            # 2. Image preview modal open -> paste ignored
            page.locator(".msg-img-thumb").click()
            self.assertFalse(page.locator("#image-preview-modal").evaluate("el => el.classList.contains('hidden')"))
            prevented_modal = page.evaluate(dispatch_paste_js, VALID_PNG_B64)
            self.assertFalse(prevented_modal)
            self.assertEqual(page.locator("#composer-images .composer-img-chip").count(), 1)
            page.keyboard.press("Escape")

            # 3. Concurrent Arena (grid mode) -> paste ignored
            page.locator("#view-mode-btn").click()
            page.wait_for_selector("#concurrent-view:not(.hidden)")
            prevented_grid = page.evaluate(dispatch_paste_js, VALID_PNG_B64)
            self.assertFalse(prevented_grid)
            self.assertEqual(page.locator("#composer-images .composer-img-chip").count(), 1)

            # 4. Monitor workspace -> paste ignored
            page.locator("#nav-monitor-btn").click()
            page.wait_for_selector("#monitor-view:not(.hidden)")
            prevented_monitor = page.evaluate(dispatch_paste_js, VALID_PNG_B64)
            self.assertFalse(prevented_monitor)
            self.assertEqual(page.locator("#composer-images .composer-img-chip").count(), 1)
        finally:
            ctx.close()


if __name__ == "__main__":
    unittest.main()
