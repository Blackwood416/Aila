#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const appJsPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');
const appCssPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.css');

function extractFunctionSource(source, fnName) {
  const marker = `function ${fnName}(`;
  const start = source.indexOf(marker);
  assert.notEqual(start, -1, `Could not find ${marker} in app.js`);
  const parenStart = source.indexOf('(', start);
  assert.notEqual(parenStart, -1, `Could not find parameter list for ${fnName}`);
  let parenDepth = 0;
  let parenEnd = -1;
  for (let i = parenStart; i < source.length; i++) {
    if (source[i] === '(') parenDepth++;
    else if (source[i] === ')') {
      parenDepth--;
      if (parenDepth === 0) {
        parenEnd = i;
        break;
      }
    }
  }
  assert.notEqual(parenEnd, -1, `Unclosed parameter list for ${fnName}`);
  const braceStart = source.indexOf('{', parenEnd + 1);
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

class FakeClassList {
  constructor(initial = []) {
    this._set = new Set(initial);
  }
  add(...names) {
    for (const n of names) this._set.add(n);
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
  }
  contains(name) {
    return this._set.has(name);
  }
  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) {
        this._set.delete(name);
        return false;
      }
      this._set.add(name);
      return true;
    }
    if (force) {
      this._set.add(name);
      return true;
    }
    this._set.delete(name);
    return false;
  }
}

class FakeElement {
  constructor(id, doc, classes = []) {
    this.id = id;
    this._doc = doc;
    this.classList = new FakeClassList(classes);
    this.attributes = new Map();
    this.children = [];
    this.parentElement = null;
    this.disabled = false;
    this.inert = false;
    this._display = 'block';
    this._visibility = 'visible';
  }
  appendChild(child) {
    child.parentElement = this;
    this.children.push(child);
    return child;
  }
  contains(node) {
    let cur = node;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentElement;
    }
    return false;
  }
  closest(selector) {
    const checks = selector.split(',').map((s) => s.trim());
    let cur = this;
    while (cur) {
      for (const sel of checks) {
        if (sel === '.hidden' && cur.classList.contains('hidden')) return cur;
        if (sel === '[inert]' && cur.inert) return cur;
      }
      cur = cur.parentElement;
    }
    return null;
  }
  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }
  getAttribute(name) {
    return this.attributes.has(name) ? this.attributes.get(name) : null;
  }
  focus() {
    this._doc.activeElement = this;
  }
}

function createHarness(initialWidth = 1280) {
  const code = fs.readFileSync(appJsPath, 'utf8');
  const elements = new Map();
  const doc = {
    body: null,
    activeElement: null,
    getElementById(id) {
      return elements.get(id) || null;
    },
  };
  const register = (id, classes = []) => {
    const el = new FakeElement(id, doc, classes);
    elements.set(id, el);
    return el;
  };

  doc.body = register('body');
  doc.activeElement = doc.body;

  const app = register('app', ['app-shell']);
  const backdrop = register('backdrop', ['backdrop', 'hidden']);
  const sidebar = register('sidebar', ['sidebar']);
  const sessionSearch = register('session-search-input');
  sidebar.appendChild(sessionSearch);

  const paramsDrawer = register('params-drawer', ['params-drawer']);
  const paramSystem = register('param-system');
  paramsDrawer.appendChild(paramSystem);

  const sidebarToggle = register('sidebar-toggle');
  const paramsToggle = register('params-toggle');
  const navChatBtn = register('nav-chat-btn');
  const promptInput = register('prompt-input');

  const mqlListeners = [];
  const mql = {
    media: '(max-width: 960px)',
    matches: initialWidth <= 960,
    addEventListener(type, fn) {
      if (type === 'change') mqlListeners.push(fn);
    },
  };

  const win = {
    innerWidth: initialWidth,
    matchMedia(query) {
      assert.equal(query, '(max-width: 960px)');
      return mql;
    },
    getComputedStyle(el) {
      const monitorHidden = app.classList.contains('is-monitor-mode') &&
        ['sidebar', 'params-drawer', 'backdrop', 'sidebar-toggle', 'params-toggle'].includes(el.id);
      return {
        display: monitorHidden ? 'none' : el._display,
        visibility: el._visibility,
      };
    },
  };

  const state = { workspace: 'chat', viewMode: 'single' };

  const fnNames = [
    'isNarrowViewport',
    'isMonitorMode',
    'isFocusableVisible',
    'getDrawerElements',
    'syncDrawerA11y',
    'updateBackdrop',
    'restoreDrawerFocus',
    'setDrawerOpen',
    'collapseAllDrawers',
    'handleDrawerBreakpointChange',
  ];

  const bundle = "'use strict';\n" +
    'const $ = (id) => document.getElementById(id);\n' +
    "const narrowDrawerQuery = typeof window.matchMedia === 'function' ? window.matchMedia('(max-width: 960px)') : null;\n" +
    'let wasNarrowViewport = isNarrowViewport();\n' +
    fnNames.map((n) => extractFunctionSource(code, n)).join('\n\n') +
    '\n\n' +
    'if (wasNarrowViewport) { collapseAllDrawers({ restoreFocus: false }); } else { syncDrawerA11y(); updateBackdrop(); }\n' +
    'narrowDrawerQuery.addEventListener("change", handleDrawerBreakpointChange);\n' +
    `module.exports = { ${fnNames.join(', ')} };\n`;

  const sandbox = {
    window: win,
    document: doc,
    state,
    module: { exports: {} },
  };
  vm.runInNewContext(bundle, sandbox, { filename: 'drawer-controller-test.js' });

  function setViewportWidth(width) {
    const prevMatches = mql.matches;
    win.innerWidth = width;
    mql.matches = width <= 960;
    if (mql.matches !== prevMatches) {
      for (const fn of mqlListeners) fn({ matches: mql.matches });
    }
    // Mirror window resize handler calling handleDrawerBreakpointChange()
    sandbox.module.exports.handleDrawerBreakpointChange();
  }

  return {
    api: sandbox.module.exports,
    state,
    doc,
    win,
    els: {
      app,
      backdrop,
      sidebar,
      sessionSearch,
      paramsDrawer,
      paramSystem,
      sidebarToggle,
      paramsToggle,
      navChatBtn,
      promptInput,
    },
    setViewportWidth,
  };
}

function testDesktopToNarrowReflowAndFocusRecovery() {
  const { api, doc, els, setViewportWidth } = createHarness(1280);

  // Desktop initial state: both drawers open, backdrop hidden, toggles expanded
  assert.equal(els.sidebar.classList.contains('collapsed'), false);
  assert.equal(els.paramsDrawer.classList.contains('collapsed'), false);
  assert.equal(els.sidebar.inert, false);
  assert.equal(els.paramsDrawer.inert, false);
  assert.equal(els.sidebarToggle.getAttribute('aria-expanded'), 'true');
  assert.equal(els.paramsToggle.getAttribute('aria-expanded'), 'true');
  assert.equal(els.backdrop.classList.contains('hidden'), true);

  // Focus inside sidebar, then zoom from 1280px to 320px (400% zoom)
  els.sessionSearch.focus();
  setViewportWidth(320);

  assert.equal(els.sidebar.classList.contains('collapsed'), true);
  assert.equal(els.paramsDrawer.classList.contains('collapsed'), true);
  assert.equal(els.sidebar.inert, true);
  assert.equal(els.paramsDrawer.inert, true);
  assert.equal(els.sidebarToggle.getAttribute('aria-expanded'), 'false');
  assert.equal(els.paramsToggle.getAttribute('aria-expanded'), 'false');
  assert.equal(els.backdrop.classList.contains('hidden'), true);
  assert.equal(doc.activeElement, els.sidebarToggle, 'Focus must recover to #sidebar-toggle on resize collapse');

  // Minor resize within <= 960px must preserve user-opened drawer
  api.setDrawerOpen('sidebar', true, { restoreFocus: false });
  assert.equal(els.sidebar.classList.contains('collapsed'), false);
  assert.equal(els.backdrop.classList.contains('hidden'), false);
  setViewportWidth(360);
  assert.equal(els.sidebar.classList.contains('collapsed'), false, 'Minor narrow resize must not close open drawer');
  assert.equal(els.backdrop.classList.contains('hidden'), false);

  // Resize back to desktop (> 960px) hides backdrop without forcing collapse
  setViewportWidth(1280);
  assert.equal(els.backdrop.classList.contains('hidden'), true);
  assert.equal(els.sidebar.classList.contains('collapsed'), false);

  // Resize from desktop to narrow when focus is in #prompt-input must not steal focus
  api.setDrawerOpen('params', true, { restoreFocus: false });
  els.promptInput.focus();
  setViewportWidth(320);
  assert.equal(els.sidebar.classList.contains('collapsed'), true);
  assert.equal(els.paramsDrawer.classList.contains('collapsed'), true);
  assert.equal(doc.activeElement, els.promptInput, 'Resize collapse must not steal focus from outside drawers');
}

function testMutualExclusionAt600And320() {
  for (const width of [600, 320]) {
    const { api, els } = createHarness(width);
    assert.equal(els.sidebar.classList.contains('collapsed'), true);
    assert.equal(els.paramsDrawer.classList.contains('collapsed'), true);
    assert.equal(els.backdrop.classList.contains('hidden'), true);

    api.setDrawerOpen('sidebar', true, { restoreFocus: false });
    assert.equal(els.sidebar.classList.contains('collapsed'), false);
    assert.equal(els.paramsDrawer.classList.contains('collapsed'), true);
    assert.equal(els.sidebar.inert, false);
    assert.equal(els.paramsDrawer.inert, true);
    assert.equal(els.backdrop.classList.contains('hidden'), false);

    // Opening params-drawer below 960px must close sidebar
    api.setDrawerOpen('params', true, { restoreFocus: false });
    assert.equal(els.paramsDrawer.classList.contains('collapsed'), false);
    assert.equal(els.sidebar.classList.contains('collapsed'), true);
    assert.equal(els.paramsDrawer.inert, false);
    assert.equal(els.sidebar.inert, true);
    assert.equal(els.sidebarToggle.getAttribute('aria-expanded'), 'false');
    assert.equal(els.paramsToggle.getAttribute('aria-expanded'), 'true');
    assert.equal(els.backdrop.classList.contains('hidden'), false);

    // Opening sidebar again must close params-drawer
    api.setDrawerOpen('sidebar', true, { restoreFocus: false });
    assert.equal(els.sidebar.classList.contains('collapsed'), false);
    assert.equal(els.paramsDrawer.classList.contains('collapsed'), true);
    assert.equal(els.backdrop.classList.contains('hidden'), false);
  }
}

function testMonitorModeBackdropAndFocusFallback() {
  const { api, state, doc, els, setViewportWidth } = createHarness(1280);

  // Switch to monitor mode while desktop drawers are uncollapsed
  state.workspace = 'monitor';
  els.app.classList.add('is-monitor-mode');
  api.updateBackdrop();
  assert.equal(els.backdrop.classList.contains('hidden'), true);

  // Even if focus were inside sidebar during a breakpoint cross in monitor mode,
  // focus falls back to #nav-chat-btn because toggles are display:none
  els.sessionSearch.focus();
  setViewportWidth(320);
  assert.equal(els.backdrop.classList.contains('hidden'), true, 'Backdrop must remain hidden in Monitor mode');
  assert.equal(doc.activeElement, els.navChatBtn, 'Focus must fall back to #nav-chat-btn when toggles are hidden');

  // Even if a drawer is opened programmatically in monitor mode, updateBackdrop keeps backdrop hidden
  els.sidebar.classList.remove('collapsed');
  api.updateBackdrop();
  assert.equal(els.backdrop.classList.contains('hidden'), true);
}

function testEscapeBackdropAndMediaOnlyFocusRecovery() {
  const { api, doc, els } = createHarness(320);

  // Open params drawer, focus inside it, then collapse (as Escape does)
  api.setDrawerOpen('params', true, { restoreFocus: false });
  els.paramSystem.focus();
  api.collapseAllDrawers({ restoreFocus: true });
  assert.equal(els.paramsDrawer.classList.contains('collapsed'), true);
  assert.equal(els.backdrop.classList.contains('hidden'), true);
  assert.equal(doc.activeElement, els.paramsToggle, 'Escape from params drawer must focus #params-toggle');

  // Open sidebar, simulate mousedown blurring focus to body before backdrop click
  api.setDrawerOpen('sidebar', true, { restoreFocus: false });
  doc.activeElement = doc.body;
  api.collapseAllDrawers({ restoreFocus: true, fallbackToOpenDrawer: true });
  assert.equal(els.sidebar.classList.contains('collapsed'), true);
  assert.equal(doc.activeElement, els.sidebarToggle, 'Backdrop click must restore focus to open drawer toggle');

  // Media-only mode hides #params-toggle; closing #params-drawer recovers focus to #sidebar-toggle
  api.setDrawerOpen('params', true, { restoreFocus: false });
  els.paramSystem.focus();
  els.paramsToggle.classList.add('hidden');
  api.setDrawerOpen('params', false, { restoreFocus: true });
  assert.equal(els.paramsDrawer.classList.contains('collapsed'), true);
  assert.equal(els.backdrop.classList.contains('hidden'), true);
  assert.equal(doc.activeElement, els.sidebarToggle, 'Hidden #params-toggle must fall back to #sidebar-toggle');
}

function testCssGuards() {
  const css = fs.readFileSync(appCssPath, 'utf8');
  assert.match(
    css,
    /\.app-shell\.is-monitor-mode\s+\.backdrop[\s\S]*?display:\s*none\s*!important/,
    'app.css must hide .backdrop in monitor mode'
  );
  assert.match(
    css,
    /\.sidebar\.collapsed\s*\{[^}]*visibility:\s*hidden/,
    '.sidebar.collapsed must set visibility: hidden'
  );
  assert.match(
    css,
    /\.params-drawer\.collapsed\s*\{[^}]*visibility:\s*hidden/,
    '.params-drawer.collapsed must set visibility: hidden'
  );
  const mediaMatch = css.match(/@media\s*\(max-width:\s*960px\)\s*\{([\s\S]*?)\n\}/);
  assert.ok(mediaMatch, 'app.css must contain @media (max-width: 960px)');
  assert.match(
    mediaMatch[1],
    /\.sidebar\s*\{[^}]*max-width:\s*calc\(100vw - 44px\)/,
    '@media (max-width: 960px) must cap .sidebar max-width to calc(100vw - 44px)'
  );
  assert.match(
    mediaMatch[1],
    /\.params-drawer\s*\{[^}]*max-width:\s*calc\(100vw - 44px\)/,
    '@media (max-width: 960px) must cap .params-drawer max-width to calc(100vw - 44px)'
  );
}

testDesktopToNarrowReflowAndFocusRecovery();
testMutualExclusionAt600And320();
testMonitorModeBackdropAndFocusFallback();
testEscapeBackdropAndMediaOnlyFocusRecovery();
testCssGuards();
console.log('All webui drawer reflow and focus recovery tests passed.');
