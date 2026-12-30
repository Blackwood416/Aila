#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const i18nPath = path.join(repoRoot, 'src', 'server', 'webui', 'i18n.js');
const extrasPath = path.join(repoRoot, 'src', 'server', 'webui', 'extras.js');
const appCssPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.css');

function loadWebUiModules({ lang = 'en' } = {}) {
  const storage = new Map([['aila.lang.v1', lang]]);
  const document = {
    documentElement: { lang: lang === 'zh' ? 'zh-CN' : 'en' },
    title: '',
    activeElement: null,
    getElementById() { return null; },
    querySelectorAll() { return []; },
  };
  const windowObj = {
    AilaMarkdown: {
      escapeHtml(s) {
        return String(s)
          .replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;');
      },
    },
  };
  const sandbox = {
    window: windowObj,
    document,
    navigator: { language: lang === 'zh' ? 'zh-CN' : 'en-US' },
    localStorage: {
      getItem(k) { return storage.has(k) ? storage.get(k) : null; },
      setItem(k, v) { storage.set(k, String(v)); },
    },
    console,
    setTimeout,
    clearTimeout,
  };

  vm.runInNewContext(fs.readFileSync(i18nPath, 'utf8'), sandbox, { filename: i18nPath });
  vm.runInNewContext(fs.readFileSync(extrasPath, 'utf8'), sandbox, { filename: extrasPath });
  assert.ok(sandbox.window.AilaI18n, 'AilaI18n must be loaded');
  assert.ok(sandbox.window.AilaExtras, 'AilaExtras must be loaded');
  return {
    i18n: sandbox.window.AilaI18n,
    extras: sandbox.window.AilaExtras,
  };
}

function testI18nTierTabsLabel() {
  const { i18n } = loadWebUiModules({ lang: 'en' });
  assert.equal(i18n.t('cfgEnvTierTabsLabel'), 'Environment variable tiers');
  i18n.setLang('zh');
  assert.equal(i18n.t('cfgEnvTierTabsLabel'), '环境变量档位');
}

function testFocusDataAttrsIncludesEnvTier() {
  const src = fs.readFileSync(extrasPath, 'utf8');
  const m = src.match(/const\s+FOCUS_DATA_ATTRS\s*=\s*\[([\s\S]*?)\];/);
  assert.ok(m, 'FOCUS_DATA_ATTRS must be declared in extras.js');
  assert.match(m[1], /['"]data-env-tier['"]/, 'FOCUS_DATA_ATTRS must include data-env-tier');
}

function testRenderedTablistAndEmptyStatusMarkup() {
  const { extras } = loadWebUiModules({ lang: 'en' });
  const cfg = {
    active: { restart_required: { env: {} } },
    saved: { restart_required: { env: {} } },
    active_env_effective: {},
    env_catalog: [
      {
        key: 'AILA_STD_KEY',
        group: 'Runtime',
        tier: 'standard',
        type: 'string',
        default_val: 'auto',
        description: 'Standard setting',
      },
      {
        key: 'AILA_EXP_KEY',
        group: 'Experimental',
        tier: 'experimental',
        type: 'bool',
        default_val: '0',
        description: 'Experimental setting',
      },
      {
        key: 'AILA_TEST_KEY',
        group: 'Test',
        tier: 'test',
        type: 'int',
        default_val: '1',
        description: 'Test setting',
      },
    ],
  };

  extras.onConfigLoaded(cfg);
  const html = extras.renderConfigExtraHtml(cfg);

  assert.match(
    html,
    /<div class="env-tier-tabs" role="tablist" aria-label="Environment variable tiers">/,
    'Tablist must declare role="tablist" and localized aria-label'
  );

  for (const tier of ['standard', 'experimental', 'test', 'all']) {
    const isActive = tier === 'standard';
    const re = new RegExp(
      `<button type="button" id="env-tier-tab-${tier}" role="tab" aria-selected="${isActive ? 'true' : 'false'}" ` +
      `aria-controls="env-tier-panel" tabindex="${isActive ? '0' : '-1'}" ` +
      `class="btn btn-xs env-tier-tab${isActive ? ' btn-active' : ''}" data-env-tier="${tier}">`
    );
    assert.match(html, re, `Tier tab ${tier} must have valid ARIA tab attributes and roving tabindex`);
  }

  assert.match(
    html,
    /<div id="env-tier-panel" class="env-tier-panel" role="tabpanel" aria-labelledby="env-tier-tab-standard">/,
    'Tabpanel must wrap env group tabs and grid with aria-labelledby matching active tab'
  );

  // Empty standard tier renders live status message
  const emptyCfg = {
    active: { restart_required: { env: {} } },
    saved: { restart_required: { env: {} } },
    active_env_effective: {},
    env_catalog: [
      {
        key: 'AILA_EXP_ONLY',
        group: 'Experimental',
        tier: 'experimental',
        type: 'bool',
        default_val: '0',
        description: 'Experimental only',
      },
    ],
  };
  extras.onConfigLoaded(emptyCfg);
  const emptyHtml = extras.renderConfigExtraHtml(emptyCfg);
  assert.match(
    emptyHtml,
    /<div class="muted(?:\s+[^"]*)?" role="status" aria-live="polite"[^>]*>No matching items in this tier\./,
    'Empty tier hint must include role="status" and aria-live="polite"'
  );
}

function testThemeAwareBadgeCssTokens() {
  const css = fs.readFileSync(appCssPath, 'utf8');
  for (const token of [
    '--env-badge-exp-fg',
    '--env-badge-exp-bg',
    '--env-badge-exp-border',
    '--env-badge-test-fg',
    '--env-badge-test-bg',
    '--env-badge-test-border',
  ]) {
    assert.ok(css.includes(token), `app.css must define and reference ${token}`);
  }
  assert.match(css, /\.env-badge-exp\s*\{[^}]*var\(--env-badge-exp-fg\)/);
  assert.match(css, /\.env-badge-test\s*\{[^}]*var\(--env-badge-test-fg\)/);
}

testI18nTierTabsLabel();
testFocusDataAttrsIncludesEnvTier();
testRenderedTablistAndEmptyStatusMarkup();
testThemeAwareBadgeCssTokens();
console.log('All webui env tier unit tests passed.');
