#!/usr/bin/env python3
"""Chromium Playwright accessibility tests for WebUI environment tier tabs & badges.

Covers:
  - WCAG 2.2 SC 1.3.1 & SC 4.1.2: valid role="tablist", aria-label (en & zh-CN),
    role="tab", aria-selected, aria-controls, roving tabindex, and role="tabpanel"
  - WCAG 2.2 SC 2.1.1: ArrowRight / ArrowLeft / Home / End keyboard navigation
  - WCAG 2.2 SC 2.4.3: Focus retention on active .env-tier-tab after click & keydown re-renders
  - WCAG 2.2 SC 4.1.3: role="status" and aria-live="polite" on empty tier filter hint
  - WCAG 2.2 SC 1.4.3: >= 4.5:1 alpha-composited contrast for .env-badge-exp and .env-badge-test
    in both dark and light themes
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
        "Playwright is required to run tests/server/webui_env_tier_a11y_test.py. "
        "Install it with: python -m pip install playwright && python -m playwright install chromium"
    ) from exc


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WEBUI_DIR = REPO_ROOT / "src" / "server" / "webui"


MOCK_CONFIG_PAYLOAD = {
    "config_path": "/tmp/mock-aila-config.json",
    "config_writable": True,
    "active": {
        "immediate": {
            "model_id": "test-model",
            "log_level": "info",
            "default_temperature": 0.7,
            "max_new_tokens": 2048,
            "max_body_bytes": 16777216,
            "max_output_bytes": 16777216,
            "request_timeout_ms": 600000,
            "stream_stall_ms": 30000,
            "stream_buffer_bytes": 65536,
        },
        "restart_required": {
            "model": "/models/test",
            "backend": "auto",
            "kv_type": "auto",
            "host": "127.0.0.1",
            "port": 8080,
            "cors_origin": "none",
            "api_key_configured": False,
            "enable_webui": True,
            "context": 4096,
            "prefill_chunk_size": 512,
            "sessions": 2,
            "decode_batch_size": 2,
            "reuse_sessions": True,
            "mtp": "auto",
            "mtp_max_context": 8192,
            "warmup": True,
            "memory_sample_ms": 1000,
            "max_device_bytes": 0,
            "max_pinned_host_bytes": 0,
            "max_session_host_bytes": 0,
            "env": {},
        },
    },
    "saved": {
        "immediate": {
            "model_id": "test-model",
            "log_level": "info",
            "default_temperature": 0.7,
            "max_new_tokens": 2048,
            "max_body_bytes": 16777216,
            "max_output_bytes": 16777216,
            "request_timeout_ms": 600000,
            "stream_stall_ms": 30000,
            "stream_buffer_bytes": 65536,
        },
        "restart_required": {
            "model": "/models/test",
            "backend": "auto",
            "kv_type": "auto",
            "host": "127.0.0.1",
            "port": 8080,
            "cors_origin": "none",
            "api_key_configured": False,
            "enable_webui": True,
            "context": 4096,
            "prefill_chunk_size": 512,
            "sessions": 2,
            "decode_batch_size": 2,
            "reuse_sessions": True,
            "mtp": "auto",
            "mtp_max_context": 8192,
            "warmup": True,
            "memory_sample_ms": 1000,
            "max_device_bytes": 0,
            "max_pinned_host_bytes": 0,
            "max_session_host_bytes": 0,
            "env": {
                "AILA_EXP_PENDING": "1",
            },
        },
    },
    "active_env_effective": {},
    "env_catalog": [
        {
            "key": "AILA_STD_THREADS",
            "group": "Runtime",
            "tier": "standard",
            "type": "int",
            "default_val": "4",
            "description": "Worker CPU threads",
        },
        {
            "key": "AILA_EXP_FUSED_MLP",
            "group": "Kernel",
            "tier": "experimental",
            "type": "bool",
            "default_val": "0",
            "description": "Enable experimental fused MLP kernel",
        },
        {
            "key": "AILA_EXP_PENDING",
            "group": "Kernel",
            "tier": "experimental",
            "type": "bool",
            "default_val": "0",
            "description": "Pending experimental toggle to verify contrast on .is-pending cards",
        },
        {
            "key": "AILA_TEST_FORCE_MOCK",
            "group": "Diagnostics",
            "tier": "test",
            "type": "bool",
            "default_val": "0",
            "description": "Internal test harness flag",
        },
    ],
}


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
        if self.path.startswith("/api/config"):
            self._send_json(MOCK_CONFIG_PAYLOAD)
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


class WebUiEnvTierA11yTests(unittest.TestCase):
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

    def _open_config_modal(self, *, lang: str = "en", theme: str = "dark"):
        context = self.browser.new_context(viewport={"width": 1280, "height": 860})
        page = context.new_page()
        seed = json.dumps({"lang": lang, "theme": theme})
        page.add_init_script(
            f"""(() => {{
                const s = {seed};
                localStorage.setItem('aila.lang.v1', s.lang);
                localStorage.setItem('aila.theme.v1', s.theme);
            }})();"""
        )
        page.goto(self.base_url, wait_until="domcontentloaded")
        page.wait_for_selector("#config-btn")
        page.click("#config-btn")
        page.wait_for_selector("#cfg-env-section .env-tier-tabs")
        return context, page

    def test_tablist_aria_semantics_and_keyboard_focus_retention(self) -> None:
        ctx, page = self._open_config_modal(lang="en", theme="dark")
        try:
            initial = page.evaluate(
                """() => {
                    const tablist = document.querySelector('#cfg-env-section .env-tier-tabs');
                    const tabs = Array.from(tablist.querySelectorAll('.env-tier-tab'));
                    const panel = document.getElementById('env-tier-panel');
                    return {
                        tablistRole: tablist.getAttribute('role'),
                        tablistLabel: tablist.getAttribute('aria-label'),
                        panelRole: panel && panel.getAttribute('role'),
                        panelLabelledBy: panel && panel.getAttribute('aria-labelledby'),
                        tabs: tabs.map((b) => ({
                            id: b.id,
                            tier: b.dataset.envTier,
                            role: b.getAttribute('role'),
                            selected: b.getAttribute('aria-selected'),
                            controls: b.getAttribute('aria-controls'),
                            tabindex: b.getAttribute('tabindex'),
                        })),
                    };
                }"""
            )
            self.assertEqual(initial["tablistRole"], "tablist")
            self.assertEqual(initial["tablistLabel"], "Environment variable tiers")
            self.assertEqual(initial["panelRole"], "tabpanel")
            self.assertEqual(initial["panelLabelledBy"], "env-tier-tab-standard")
            self.assertEqual(len(initial["tabs"]), 4)
            for tab in initial["tabs"]:
                self.assertEqual(tab["role"], "tab")
                self.assertEqual(tab["controls"], "env-tier-panel")
                expected_selected = tab["tier"] == "standard"
                self.assertEqual(tab["selected"], "true" if expected_selected else "false")
                self.assertEqual(tab["tabindex"], "0" if expected_selected else "-1")

            # Clicking Experimental tab keeps focus on the clicked tier tab (not #env-custom-key-input)
            page.locator("#env-tier-tab-experimental").click()
            after_click = page.evaluate(
                """() => ({
                    activeId: document.activeElement && document.activeElement.id,
                    activeTier: document.activeElement && document.activeElement.dataset && document.activeElement.dataset.envTier,
                    selected: document.getElementById('env-tier-tab-experimental').getAttribute('aria-selected'),
                    tabindex: document.getElementById('env-tier-tab-experimental').getAttribute('tabindex'),
                    panelLabelledBy: document.getElementById('env-tier-panel').getAttribute('aria-labelledby'),
                })"""
            )
            self.assertEqual(after_click["activeId"], "env-tier-tab-experimental")
            self.assertEqual(after_click["activeTier"], "experimental")
            self.assertEqual(after_click["selected"], "true")
            self.assertEqual(after_click["tabindex"], "0")
            self.assertEqual(after_click["panelLabelledBy"], "env-tier-tab-experimental")

            # ArrowRight -> test
            page.keyboard.press("ArrowRight")
            self.assertEqual(page.evaluate("() => document.activeElement.id"), "env-tier-tab-test")
            self.assertEqual(
                page.evaluate("() => document.getElementById('env-tier-panel').getAttribute('aria-labelledby')"),
                "env-tier-tab-test",
            )

            # End -> all
            page.keyboard.press("End")
            self.assertEqual(page.evaluate("() => document.activeElement.id"), "env-tier-tab-all")
            self.assertEqual(
                page.evaluate("() => document.getElementById('env-tier-tab-all').getAttribute('aria-selected')"),
                "true",
            )

            # ArrowRight wraps around -> standard
            page.keyboard.press("ArrowRight")
            self.assertEqual(page.evaluate("() => document.activeElement.id"), "env-tier-tab-standard")

            # ArrowLeft wraps backward -> all
            page.keyboard.press("ArrowLeft")
            self.assertEqual(page.evaluate("() => document.activeElement.id"), "env-tier-tab-all")

            # Home -> standard
            page.keyboard.press("Home")
            self.assertEqual(page.evaluate("() => document.activeElement.id"), "env-tier-tab-standard")
            self.assertEqual(
                page.evaluate("() => document.getElementById('env-tier-tab-standard').getAttribute('tabindex')"),
                "0",
            )

            # Empty tier search announces status politely
            page.fill("#env-search-input", "NO_SUCH_ENV_KEY_XYZ")
            empty_status = page.evaluate(
                """() => {
                    const el = document.querySelector('#cfg-env-section .env-grid [role="status"]');
                    return el ? {
                        role: el.getAttribute('role'),
                        live: el.getAttribute('aria-live'),
                        text: el.textContent.trim(),
                    } : null;
                }"""
            )
            self.assertIsNotNone(empty_status)
            self.assertEqual(empty_status["role"], "status")
            self.assertEqual(empty_status["live"], "polite")
            self.assertIn("No matching items", empty_status["text"])
        finally:
            ctx.close()

    def test_tablist_aria_label_localized_zh(self) -> None:
        ctx, page = self._open_config_modal(lang="zh", theme="dark")
        try:
            label = page.evaluate(
                "() => document.querySelector('#cfg-env-section .env-tier-tabs').getAttribute('aria-label')"
            )
            self.assertEqual(label, "环境变量档位")
        finally:
            ctx.close()

    def test_badge_contrast_meets_wcag_aa_in_dark_and_light_themes(self) -> None:
        contrast_script = """() => {
            function parseRgba(str) {
                const m = String(str || '').match(/rgba?\\(([^)]+)\\)/);
                if (!m) return [0, 0, 0, 0];
                const parts = m[1].split(',').map((p) => Number(p.trim()));
                return [parts[0] || 0, parts[1] || 0, parts[2] || 0, parts.length > 3 ? parts[3] : 1];
            }
            function composite(fg, bg) {
                const a = fg[3];
                return [
                    fg[0] * a + bg[0] * (1 - a),
                    fg[1] * a + bg[1] * (1 - a),
                    fg[2] * a + bg[2] * (1 - a),
                    1,
                ];
            }
            function effectiveBg(el) {
                const layers = [];
                let cur = el;
                while (cur && cur.nodeType === 1) {
                    const c = parseRgba(getComputedStyle(cur).backgroundColor);
                    if (c[3] > 0) layers.push(c);
                    if (c[3] >= 1) break;
                    cur = cur.parentElement;
                }
                let acc = [0, 0, 0, 1];
                for (let i = layers.length - 1; i >= 0; i--) {
                    acc = composite(layers[i], acc);
                }
                return acc;
            }
            function relLum(rgb) {
                const ch = rgb.slice(0, 3).map((v) => {
                    const s = v / 255;
                    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
                });
                return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
            }
            function contrastRatio(fg, bg) {
                const l1 = relLum(fg);
                const l2 = relLum(bg);
                return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
            }
            const badges = Array.from(document.querySelectorAll('#cfg-env-section .env-badge-exp, #cfg-env-section .env-badge-test'));
            return badges.map((el) => {
                const fg = parseRgba(getComputedStyle(el).color);
                const bg = effectiveBg(el);
                const card = el.closest('[data-env-card]');
                return {
                    cls: el.className,
                    key: card ? card.dataset.envCard : '',
                    pending: card ? card.classList.contains('is-pending') : false,
                    ratio: contrastRatio(fg, bg),
                };
            });
        }"""

        for theme in ("dark", "light"):
            ctx, page = self._open_config_modal(lang="en", theme=theme)
            try:
                page.locator("#env-tier-tab-all").click()
                results = page.evaluate(contrast_script)
                self.assertGreaterEqual(len(results), 3, f"Expected exp/test badges in {theme} theme")
                for item in results:
                    self.assertGreaterEqual(
                        item["ratio"],
                        4.5,
                        f"Contrast below 4.5:1 in {theme} theme for {item}",
                    )
            finally:
                ctx.close()


if __name__ == "__main__":
    unittest.main()
