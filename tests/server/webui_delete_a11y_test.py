#!/usr/bin/env python3
"""Chromium Playwright accessibility tests for WebUI chat deletion controls.

Covers:
  - WCAG 2.2 SC 2.5.3 Label in Name (en and zh-CN) on #delete-current-session-btn
  - aria-hidden="true" on topbar and sidebar trash SVGs
  - Computed danger hover color & border-color resolution (--sem-error) in dark & light themes
  - WCAG 2.2 SC 2.4.3 Focus Order restoration after sidebar delete (middle, last, search-filtered empty)
  - Focus restoration after topbar delete (single mode -> #prompt-input, grid mode -> #new-chat-btn)
  - Focus retention when window.confirm is canceled on non-empty sessions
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
        "Playwright is required to run tests/server/webui_delete_a11y_test.py. "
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


class WebUiDeleteA11yTests(unittest.TestCase):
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

    def _open_seeded_page(
        self,
        sessions: list[dict],
        active_id: str,
        *,
        lang: str = "en",
        theme: str = "dark",
        view_mode: str = "single",
    ):
        context = self.browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        seed = json.dumps(
            {
                "sessions": sessions,
                "activeId": active_id,
                "lang": lang,
                "theme": theme,
                "viewMode": view_mode,
            }
        )
        page.add_init_script(
            f"""(() => {{
                const s = {seed};
                localStorage.setItem('aila.sessions.v1', JSON.stringify(s.sessions));
                localStorage.setItem('aila.activeSessionId.v1', s.activeId);
                localStorage.setItem('aila.lang.v1', s.lang);
                localStorage.setItem('aila.theme.v1', s.theme);
                localStorage.setItem('aila.viewMode.v1', s.viewMode);
            }})();"""
        )
        page.goto(self.base_url, wait_until="domcontentloaded")
        page.wait_for_selector("#session-list .session-item")
        return context, page

    @staticmethod
    def _make_session(sid: str, title: str, messages: list[dict] | None = None) -> dict:
        return {
            "id": sid,
            "title": title,
            "createdAt": 1700000000000,
            "updatedAt": 1700000000000,
            "messages": messages or [],
        }

    def test_label_in_name_en_and_zh_and_svg_aria_hidden(self) -> None:
        sessions = [self._make_session("s1", "Alpha Chat")]
        ctx, page = self._open_seeded_page(sessions, "s1", lang="en")
        try:
            # English: visible text "Delete" is contained in aria-label "Delete current chat"
            en_state = page.evaluate(
                """() => {
                    const btn = document.getElementById('delete-current-session-btn');
                    const topSvg = btn.querySelector('svg');
                    const sideSvg = document.querySelector('#session-list .delete-session-btn svg');
                    return {
                        lang: document.documentElement.lang,
                        visibleText: btn.textContent.trim(),
                        ariaLabel: btn.getAttribute('aria-label'),
                        title: btn.getAttribute('title'),
                        topSvgHidden: topSvg && topSvg.getAttribute('aria-hidden'),
                        sideSvgHidden: sideSvg && sideSvg.getAttribute('aria-hidden'),
                    };
                }"""
            )
            self.assertEqual(en_state["lang"], "en")
            self.assertEqual(en_state["visibleText"], "Delete")
            self.assertEqual(en_state["ariaLabel"], "Delete current chat")
            self.assertIn(en_state["visibleText"].lower(), en_state["ariaLabel"].lower())
            self.assertEqual(en_state["topSvgHidden"], "true")
            self.assertEqual(en_state["sideSvgHidden"], "true")

            # Switch to zh-CN and verify localized Label in Name
            page.evaluate("() => window.AilaI18n.setLang('zh')")
            zh_state = page.evaluate(
                """() => {
                    const btn = document.getElementById('delete-current-session-btn');
                    return {
                        lang: document.documentElement.lang,
                        visibleText: btn.textContent.trim(),
                        ariaLabel: btn.getAttribute('aria-label'),
                        title: btn.getAttribute('title'),
                    };
                }"""
            )
            self.assertEqual(zh_state["lang"], "zh-CN")
            self.assertEqual(zh_state["visibleText"], "删除")
            self.assertEqual(zh_state["ariaLabel"], "删除当前对话")
            self.assertIn(zh_state["visibleText"], zh_state["ariaLabel"])
        finally:
            ctx.close()

    def test_hover_color_resolves_sem_error_in_dark_and_light_themes(self) -> None:
        sessions = [self._make_session("s1", "Alpha Chat")]
        for theme, expected_rgb in (("dark", "rgb(255, 212, 93)"), ("light", "rgb(115, 80, 0)")):
            ctx, page = self._open_seeded_page(sessions, "s1", theme=theme)
            try:
                topbar_btn = page.locator("#delete-current-session-btn")
                topbar_btn.hover()
                page.wait_for_function(
                    """([sel, expected]) => {
                        const cs = getComputedStyle(document.querySelector(sel));
                        return cs.color === expected && cs.borderTopColor === expected;
                    }""",
                    arg=["#delete-current-session-btn", expected_rgb],
                    timeout=1500,
                )

                sidebar_btn = page.locator("#session-list .session-item .delete-session-btn").first
                sidebar_btn.hover()
                page.wait_for_function(
                    """([sel, expected]) => {
                        const cs = getComputedStyle(document.querySelector(sel));
                        return cs.color === expected && cs.borderTopColor === expected;
                    }""",
                    arg=["#session-list .session-item .delete-session-btn", expected_rgb],
                    timeout=1500,
                )
            finally:
                ctx.close()

    def test_sidebar_delete_focus_restoration_middle_last_and_search_empty(self) -> None:
        sessions = [
            self._make_session("s0", "First Chat"),
            self._make_session("s1", "Second Chat"),
            self._make_session("s2", "Third Chat"),
        ]
        # Make middle item (s1) active so deleting it leaves s2 inactive (tests :focus-within visibility too)
        ctx, page = self._open_seeded_page(sessions, "s1")
        try:
            # 1. Delete middle item (index 1: s1) via keyboard -> focus moves to next item (s2)
            mid_del = page.locator('.session-item[data-id="s1"] .delete-session-btn')
            mid_del.focus()
            page.keyboard.press("Enter")

            focused_after_mid = page.evaluate(
                """() => {
                    const ae = document.activeElement;
                    const item = ae && ae.closest('.session-item');
                    return {
                        isDelBtn: Boolean(ae && ae.classList.contains('delete-session-btn')),
                        itemId: item ? item.dataset.id : null,
                        visibleRects: ae ? ae.getClientRects().length : 0,
                    };
                }"""
            )
            self.assertTrue(focused_after_mid["isDelBtn"])
            self.assertEqual(focused_after_mid["itemId"], "s2")
            self.assertGreater(focused_after_mid["visibleRects"], 0)

            # 2. Delete last item (now index 1: s2) via keyboard -> focus moves to previous item (s0)
            page.keyboard.press("Enter")
            focused_after_last = page.evaluate(
                """() => {
                    const ae = document.activeElement;
                    const item = ae && ae.closest('.session-item');
                    return {
                        isDelBtn: Boolean(ae && ae.classList.contains('delete-session-btn')),
                        itemId: item ? item.dataset.id : null,
                    };
                }"""
            )
            self.assertTrue(focused_after_last["isDelBtn"])
            self.assertEqual(focused_after_last["itemId"], "s0")

            # 3. Filter to "First" so only s0 is visible, then delete s0 -> list empty -> focus #new-chat-btn
            page.fill("#session-search-input", "First")
            self.assertEqual(page.locator("#session-list .session-item").count(), 1)
            only_del = page.locator('.session-item[data-id="s0"] .delete-session-btn')
            only_del.focus()
            page.keyboard.press("Enter")

            self.assertEqual(page.locator("#session-list .session-item").count(), 0)
            active_id = page.evaluate("() => document.activeElement && document.activeElement.id")
            self.assertEqual(active_id, "new-chat-btn")
        finally:
            ctx.close()

    def test_topbar_delete_focus_restoration_single_and_grid_modes(self) -> None:
        # Single mode -> #prompt-input
        sessions = [
            self._make_session("s0", "Alpha"),
            self._make_session("s1", "Beta"),
        ]
        ctx, page = self._open_seeded_page(sessions, "s0", view_mode="single")
        try:
            del_btn = page.locator("#delete-current-session-btn")
            del_btn.focus()
            page.keyboard.press("Enter")
            active_id = page.evaluate("() => document.activeElement && document.activeElement.id")
            self.assertEqual(active_id, "prompt-input")
        finally:
            ctx.close()

        # Grid mode -> #prompt-input is hidden, so focus falls back to #new-chat-btn
        ctx, page = self._open_seeded_page(sessions, "s0", view_mode="grid")
        try:
            del_btn = page.locator("#delete-current-session-btn")
            del_btn.focus()
            page.keyboard.press("Enter")
            active_id = page.evaluate("() => document.activeElement && document.activeElement.id")
            self.assertEqual(active_id, "new-chat-btn")
        finally:
            ctx.close()

    def test_canceled_confirm_retains_focus_on_trigger_button(self) -> None:
        sessions = [
            self._make_session(
                "s0",
                "Non-empty Chat",
                messages=[{"id": "m1", "role": "user", "content": "Hello"}],
            ),
            self._make_session("s1", "Other Chat"),
        ]
        ctx, page = self._open_seeded_page(sessions, "s0")
        try:
            page.on("dialog", lambda d: d.dismiss())

            # Sidebar delete canceled -> retains focus on s0's .delete-session-btn
            side_del = page.locator('.session-item[data-id="s0"] .delete-session-btn')
            side_del.focus()
            page.keyboard.press("Enter")
            after_side_cancel = page.evaluate(
                """() => {
                    const ae = document.activeElement;
                    const item = ae && ae.closest('.session-item');
                    return {
                        count: document.querySelectorAll('#session-list .session-item').length,
                        isDelBtn: Boolean(ae && ae.classList.contains('delete-session-btn')),
                        itemId: item ? item.dataset.id : null,
                    };
                }"""
            )
            self.assertEqual(after_side_cancel["count"], 2)
            self.assertTrue(after_side_cancel["isDelBtn"])
            self.assertEqual(after_side_cancel["itemId"], "s0")

            # Topbar delete canceled -> retains focus on #delete-current-session-btn
            top_del = page.locator("#delete-current-session-btn")
            top_del.focus()
            page.keyboard.press("Enter")
            after_top_cancel = page.evaluate(
                """() => ({
                    count: document.querySelectorAll('#session-list .session-item').length,
                    activeId: document.activeElement && document.activeElement.id,
                })"""
            )
            self.assertEqual(after_top_cancel["count"], 2)
            self.assertEqual(after_top_cancel["activeId"], "delete-current-session-btn")
        finally:
            ctx.close()

    def test_concurrent_arena_preserves_slots_swaps_duplicates_and_syncs_clear(self) -> None:
        sessions = [
            self._make_session(
                "s0",
                "Alpha Chat",
                messages=[
                    {"id": "m0", "role": "user", "content": "Alpha prompt"},
                    {"id": "m1", "role": "assistant", "content": "Alpha reply"},
                ],
            ),
            self._make_session(
                "s1",
                "Beta Chat",
                messages=[
                    {"id": "m2", "role": "user", "content": "Beta prompt"},
                    {"id": "m3", "role": "assistant", "content": "Beta reply"},
                ],
            ),
            self._make_session(
                "s2",
                "Gamma Chat",
                messages=[
                    {"id": "m4", "role": "user", "content": "Gamma prompt"},
                ],
            ),
        ]
        ctx, page = self._open_seeded_page(sessions, "s0", view_mode="grid")
        try:
            page.wait_for_selector('.concurrent-pane[data-pane-idx="1"]')
            page.on("dialog", lambda d: d.accept())

            # Put pane 1 into edit mode and type a draft into pane 1
            pane1_edit_btn = page.locator('.concurrent-pane[data-pane-idx="1"] .edit-msg-btn').first
            pane1_edit_btn.click()
            pane1_input = page.locator('.concurrent-pane[data-pane-idx="1"] .pane-input')
            pane1_input.fill("unsent draft in beta")

            # Delete pane 0's session (s0) from sidebar -> pane 0 gets s2, pane 1 keeps s1 + draft + edit banner
            page.locator('.session-item[data-id="s0"] .delete-session-btn').click()
            after_delete = page.evaluate(
                """() => {
                    const p0 = document.querySelector('.concurrent-pane[data-pane-idx="0"]');
                    const p1 = document.querySelector('.concurrent-pane[data-pane-idx="1"]');
                    return {
                        p0Sid: p0.dataset.sessionId,
                        p1Sid: p1.dataset.sessionId,
                        p1Draft: p1.querySelector('.pane-input').value,
                        p1EditVisible: !p1.querySelector('.pane-edit-banner').classList.contains('hidden'),
                    };
                }"""
            )
            self.assertEqual(after_delete["p0Sid"], "s2")
            self.assertEqual(after_delete["p1Sid"], "s1")
            self.assertEqual(after_delete["p1Draft"], "unsent draft in beta")
            self.assertTrue(after_delete["p1EditVisible"])

            # Select pane 1's session (s1) in pane 0's dropdown -> swaps panes 0 and 1, clears both inputs & edit state
            page.locator('.concurrent-pane[data-pane-idx="0"] .pane-input').fill("draft in gamma")
            page.locator('.concurrent-pane[data-pane-idx="0"] .pane-select').select_option("s1")
            after_swap = page.evaluate(
                """() => {
                    const p0 = document.querySelector('.concurrent-pane[data-pane-idx="0"]');
                    const p1 = document.querySelector('.concurrent-pane[data-pane-idx="1"]');
                    return {
                        p0Sid: p0.dataset.sessionId,
                        p1Sid: p1.dataset.sessionId,
                        p0Val: p0.querySelector('.pane-select').value,
                        p1Val: p1.querySelector('.pane-select').value,
                        p0Draft: p0.querySelector('.pane-input').value,
                        p1Draft: p1.querySelector('.pane-input').value,
                        p0EditHidden: p0.querySelector('.pane-edit-banner').classList.contains('hidden'),
                        p1EditHidden: p1.querySelector('.pane-edit-banner').classList.contains('hidden'),
                    };
                }"""
            )
            self.assertEqual(after_swap["p0Sid"], "s1")
            self.assertEqual(after_swap["p1Sid"], "s2")
            self.assertEqual(after_swap["p0Val"], "s1")
            self.assertEqual(after_swap["p1Val"], "s2")
            self.assertEqual(after_swap["p0Draft"], "")
            self.assertEqual(after_swap["p1Draft"], "")
            self.assertTrue(after_swap["p0EditHidden"])
            self.assertTrue(after_swap["p1EditHidden"])

            # Enter edit mode on pane 0 (s1), then click pane 0 clear -> messages & edit banner clear cleanly
            page.locator('.concurrent-pane[data-pane-idx="0"] .edit-msg-btn').first.click()
            self.assertFalse(
                page.evaluate(
                    "() => document.querySelector('.concurrent-pane[data-pane-idx=\"0\"] .pane-edit-banner').classList.contains('hidden')"
                )
            )
            page.locator('.concurrent-pane[data-pane-idx="0"] .pane-clear-btn').click()
            after_clear = page.evaluate(
                """() => {
                    const p0 = document.querySelector('.concurrent-pane[data-pane-idx="0"]');
                    const p1 = document.querySelector('.concurrent-pane[data-pane-idx="1"]');
                    return {
                        p0MsgCount: p0.querySelectorAll('.pane-messages .msg').length,
                        p0EditHidden: p0.querySelector('.pane-edit-banner').classList.contains('hidden'),
                        p1MsgCount: p1.querySelectorAll('.pane-messages .msg').length,
                    };
                }"""
            )
            self.assertEqual(after_clear["p0MsgCount"], 0)
            self.assertTrue(after_clear["p0EditHidden"])
            self.assertEqual(after_clear["p1MsgCount"], 1)
        finally:
            ctx.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
