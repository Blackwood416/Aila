#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const webuiDir = path.join(repoRoot, 'src', 'server', 'webui');
const htmlPath = path.join(webuiDir, 'index.html');
const cssPath = path.join(webuiDir, 'app.css');
const i18nPath = path.join(webuiDir, 'i18n.js');
const appPath = path.join(webuiDir, 'app.js');

function extractFunctionSource(source, fnName) {
  const marker = `function ${fnName}(`;
  const start = source.indexOf(marker);
  assert.notEqual(start, -1, `Could not find ${marker} in app.js`);
  const braceStart = source.indexOf('{', start);
  assert.notEqual(braceStart, -1, `Could not find opening brace for ${fnName}`);
  let depth = 0;
  let inSingle = false;
  let inDouble = false;
  let inTemplate = false;
  let inLineComment = false;
  let inBlockComment = false;
  let escaped = false;
  for (let i = braceStart; i < source.length; i++) {
    const ch = source[i];
    const next = source[i + 1];
    if (inLineComment) {
      if (ch === '\n') inLineComment = false;
      continue;
    }
    if (inBlockComment) {
      if (ch === '*' && next === '/') {
        inBlockComment = false;
        i++;
      }
      continue;
    }
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inSingle) {
      if (ch === '\\') escaped = true;
      else if (ch === "'") inSingle = false;
      continue;
    }
    if (inDouble) {
      if (ch === '\\') escaped = true;
      else if (ch === '"') inDouble = false;
      continue;
    }
    if (inTemplate) {
      if (ch === '\\') escaped = true;
      else if (ch === '`') inTemplate = false;
      continue;
    }
    if (ch === '/' && next === '/') {
      inLineComment = true;
      i++;
      continue;
    }
    if (ch === '/' && next === '*') {
      inBlockComment = true;
      i++;
      continue;
    }
    if (ch === "'") { inSingle = true; continue; }
    if (ch === '"') { inDouble = true; continue; }
    if (ch === '`') { inTemplate = true; continue; }
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return source.slice(start, i + 1);
    }
  }
  throw new Error(`Unclosed function body for ${fnName}`);
}

function makeFakeElement() {
  const classes = new Set();
  const attrs = new Map();
  return {
    textContent: '',
    dataset: {},
    classList: {
      add(...names) { names.forEach((n) => classes.add(n)); },
      remove(...names) { names.forEach((n) => classes.delete(n)); },
      toggle(name, force) {
        if (force === undefined) {
          if (classes.has(name)) classes.delete(name);
          else classes.add(name);
        } else if (force) {
          classes.add(name);
        } else {
          classes.delete(name);
        }
      },
      contains(name) { return classes.has(name); },
      toArray() { return Array.from(classes).sort(); },
    },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
  };
}

function loadI18n() {
  const code = fs.readFileSync(i18nPath, 'utf8');
  const sandbox = {
    window: {},
    document: {
      documentElement: { lang: 'en' },
      title: '',
      querySelectorAll: () => [],
    },
    localStorage: {
      getItem: () => null,
      setItem: () => {},
    },
    navigator: { language: 'en-US' },
  };
  vm.runInNewContext(code, sandbox, { filename: i18nPath });
  assert.ok(sandbox.window.AilaI18n, 'AilaI18n must be attached to window');
  return sandbox.window.AilaI18n;
}

function createHarness(i18n) {
  const appCode = fs.readFileSync(appPath, 'utf8');
  const elements = {
    'health-pill': makeFakeElement(),
    'health-pill-text': makeFakeElement(),
    'health-pill-short': makeFakeElement(),
    'health-restart-tag': makeFakeElement(),
    'config-restart-dot': makeFakeElement(),
  };
  const state = {
    lastHealth: null,
    lastTelemetry: null,
    healthReachable: false,
    workspace: 'monitor',
    server: {
      status: 'connecting',
      maxSessions: 4,
      restartPending: false,
    },
  };
  const bundle = "'use strict';\n" +
    extractFunctionSource(appCode, 'translateStatus') + '\n\n' +
    extractFunctionSource(appCode, 'updateHealthPillDisplay') + '\n\n' +
    '({ updateHealthPillDisplay });';
  const sandbox = {
    $: (id) => elements[id],
    t: (key, vars) => i18n.t(key, vars),
    state,
  };
  const api = vm.runInNewContext(bundle, sandbox, { filename: appPath });
  return { elements, state, updateHealthPillDisplay: api.updateHealthPillDisplay };
}

function testHtmlAndCssInvariants() {
  const html = fs.readFileSync(htmlPath, 'utf8');
  const css = fs.readFileSync(cssPath, 'utf8');

  assert.match(html, /id="health-pill"[^>]*data-health-state="initializing"/);
  assert.match(html, /id="health-pill-short"[^>]*aria-hidden="true"/);
  assert.match(html, /class="status-dot health-pill-icon"[^>]*aria-hidden="true"/);

  for (const stateName of ['ok', 'generating', 'reading', 'queued', 'err', 'initializing']) {
    assert.match(html, new RegExp(`class="health-icon health-icon-${stateName}"`),
      `Missing SVG icon for state ${stateName}`);
    assert.match(css, new RegExp(`\\.health-pill\\[data-health-state="${stateName}"\\] \\.health-icon-${stateName}`),
      `Missing CSS visibility selector for state ${stateName}`);
  }

  assert.match(css, /\.health-pill-short\s*\{\s*display:\s*none;\s*\}/);
  assert.match(css, /@container aila-pane \(max-width: 610px\)[\s\S]*?#health-pill-short\s*\{\s*display:\s*inline;\s*\}/);
  assert.match(css, /@media \(prefers-reduced-motion: reduce\)[\s\S]*?\.health-pill \.health-icon/);
}

function testAllHealthStatesAndLanguages() {
  const i18n = loadI18n();
  const { elements, state, updateHealthPillDisplay } = createHarness(i18n);
  const pill = elements['health-pill'];
  const fullEl = elements['health-pill-text'];
  const shortEl = elements['health-pill-short'];

  const cases = [
    {
      name: 'connecting',
      setup: () => {
        state.server.status = 'connecting';
        state.healthReachable = false;
        state.lastHealth = null;
        state.lastTelemetry = null;
        state.server.restartPending = false;
      },
      healthState: 'initializing',
      enShort: 'Init',
      zhShort: '初始化',
    },
    {
      name: 'offline',
      setup: () => {
        state.server.status = 'offline';
        state.healthReachable = false;
        state.lastHealth = null;
        state.lastTelemetry = null;
      },
      healthState: 'err',
      enShort: 'Offline',
      zhShort: '离线',
    },
    {
      name: 'auth_required',
      setup: () => {
        state.server.status = 'auth_required';
        state.healthReachable = false;
        state.lastHealth = null;
        state.lastTelemetry = null;
      },
      healthState: 'err',
      enShort: 'Auth',
      zhShort: '鉴权',
    },
    {
      name: 'initializing',
      setup: () => {
        state.server.status = 'initializing';
        state.healthReachable = true;
        state.lastHealth = { status: 'initializing', initializing: true };
        state.lastTelemetry = null;
      },
      healthState: 'initializing',
      enShort: 'Init',
      zhShort: '初始化',
    },
    {
      name: 'ok_idle',
      setup: () => {
        state.server.status = 'ok';
        state.healthReachable = true;
        state.lastHealth = { status: 'ok', active_requests: 0 };
        state.lastTelemetry = { state: { model_state: 'idle' } };
      },
      healthState: 'ok',
      enShort: 'Ready',
      zhShort: '就绪',
    },
    {
      name: 'generating',
      setup: () => {
        state.server.status = 'ok';
        state.healthReachable = true;
        state.lastHealth = { status: 'ok', active_requests: 1 };
        state.lastTelemetry = { state: { model_state: 'generating' }, speed: { decode_tok_per_s: 42.3 } };
      },
      healthState: 'generating',
      enShort: 'Gen',
      zhShort: '生成',
    },
    {
      name: 'reading',
      setup: () => {
        state.server.status = 'ok';
        state.healthReachable = true;
        state.lastHealth = { status: 'ok', active_requests: 1 };
        state.lastTelemetry = { state: { model_state: 'reading' } };
      },
      healthState: 'reading',
      enShort: 'Read',
      zhShort: '读取',
    },
    {
      name: 'queued',
      setup: () => {
        state.server.status = 'ok';
        state.healthReachable = true;
        state.lastHealth = { status: 'ok', active_requests: 2 };
        state.lastTelemetry = { state: { model_state: 'queued', queued_requests: 3 } };
      },
      healthState: 'queued',
      enShort: 'Queue 3',
      zhShort: '排队 3',
    },
    {
      name: 'error',
      setup: () => {
        state.server.status = 'ok';
        state.healthReachable = true;
        state.lastHealth = { status: 'ok', active_requests: 0 };
        state.lastTelemetry = { state: { model_state: 'error' } };
      },
      healthState: 'err',
      enShort: 'Error',
      zhShort: '异常',
    },
  ];

  for (const lang of ['en', 'zh']) {
    i18n.setLang(lang);
    const navTitle = i18n.t('navMonitorTitle');
    for (const c of cases) {
      c.setup();
      updateHealthPillDisplay();
      assert.equal(pill.dataset.healthState, c.healthState, `${lang}:${c.name} data-health-state`);
      assert.equal(shortEl.textContent, lang === 'en' ? c.enShort : c.zhShort, `${lang}:${c.name} short text`);
      assert.ok(fullEl.textContent.length > 0, `${lang}:${c.name} full text non-empty`);
      const title = pill.getAttribute('title');
      const aria = pill.getAttribute('aria-label');
      assert.equal(title, aria, `${lang}:${c.name} title and aria-label should match`);
      assert.ok(title.includes(fullEl.textContent), `${lang}:${c.name} title includes live status`);
      assert.ok(title.includes(navTitle), `${lang}:${c.name} title includes navMonitorTitle`);
    }
  }

  // Restart pending should appear in combined title/aria-label.
  i18n.setLang('en');
  state.server.restartPending = true;
  state.lastTelemetry = { state: { model_state: 'idle' } };
  updateHealthPillDisplay();
  assert.equal(elements['health-restart-tag'].classList.contains('hidden'), false);
  assert.ok(pill.getAttribute('aria-label').includes(i18n.t('restartPendingBadge')));

  // Chat workspace should drive the pill from /health model_state without telemetry (#93 + #82).
  state.workspace = 'chat';
  state.server.restartPending = false;
  state.server.status = 'ok';
  state.healthReachable = true;
  state.lastTelemetry = null;
  state.lastHealth = { status: 'ok', model_state: 'generating', decode_tok_per_s: 31.4, active_requests: 1 };
  updateHealthPillDisplay();
  assert.equal(pill.dataset.healthState, 'generating', 'chat:/health generating data-health-state');
  assert.equal(shortEl.textContent, 'Gen', 'chat:/health generating short text');
}

testHtmlAndCssInvariants();
testAllHealthStatesAndLanguages();
console.log('webui_health_pill_test.js: all checks passed');
