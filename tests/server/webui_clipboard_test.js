#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const i18nPath = path.join(repoRoot, 'src', 'server', 'webui', 'i18n.js');
const extrasPath = path.join(repoRoot, 'src', 'server', 'webui', 'extras.js');
const appPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');

function loadI18n(lang = 'en') {
  const code = fs.readFileSync(i18nPath, 'utf8');
  const storage = new Map([['aila.lang.v1', lang]]);
  const sandbox = {
    window: {},
    document: { documentElement: { lang: 'en' }, title: '', querySelectorAll: () => [] },
    navigator: { language: lang === 'zh' ? 'zh-CN' : 'en-US' },
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
    },
  };
  vm.runInNewContext(code, sandbox, { filename: i18nPath });
  return sandbox.window.AilaI18n;
}

function createMockElement(tag = 'div', id = '') {
  const listeners = new Map();
  const attrs = new Map();
  const children = [];
  const el = {
    tagName: tag.toUpperCase(),
    id,
    value: '',
    textContent: '',
    innerHTML: '',
    tabIndex: 0,
    readOnly: false,
    dataset: {},
    style: {},
    parentNode: null,
    children,
    focused: false,
    selected: false,
    selectionRange: null,
    classList: {
      _set: new Set(),
      add(...c) { c.forEach((x) => this._set.add(x)); },
      remove(...c) { c.forEach((x) => this._set.delete(x)); },
      contains(c) { return this._set.has(c); },
      toggle(c, force) {
        if (force === undefined) {
          if (this._set.has(c)) { this._set.delete(c); return false; }
          this._set.add(c); return true;
        }
        if (force) this._set.add(c); else this._set.delete(c);
        return Boolean(force);
      },
    },
    setAttribute(k, v) {
      attrs.set(k, String(v));
      if (k === 'readonly') this.readOnly = true;
    },
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
    hasAttribute(k) { return attrs.has(k); },
    appendChild(child) {
      child.parentNode = this;
      children.push(child);
      return child;
    },
    removeChild(child) {
      const idx = children.indexOf(child);
      if (idx !== -1) children.splice(idx, 1);
      child.parentNode = null;
      return child;
    },
    remove() {
      if (this.parentNode) this.parentNode.removeChild(this);
    },
    focus(opts) {
      this.focused = true;
      this.lastFocusOpts = opts;
    },
    select() {
      this.selected = true;
    },
    setSelectionRange(start, end) {
      this.selectionRange = [start, end];
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    async trigger(type, event = {}) {
      const list = listeners.get(type) || [];
      for (const fn of list) {
        await fn(event);
      }
    },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    closest() { return null; },
  };
  return el;
}

function loadExtras({
  clipboard,
  execCommandImpl = () => true,
  elementsById = {},
  initialActiveElement = null,
} = {}) {
  const i18n = loadI18n('en');
  const code = fs.readFileSync(extrasPath, 'utf8');
  const body = createMockElement('body');
  const createdTextareas = [];
  const execCalls = [];
  const timers = [];
  const docListeners = new Map();

  const document = {
    readyState: 'complete',
    hidden: false,
    body,
    activeElement: initialActiveElement,
    getElementById(id) {
      return elementsById[id] || null;
    },
    createElement(tag) {
      const el = createMockElement(tag);
      const origFocus = el.focus.bind(el);
      el.focus = (opts) => {
        origFocus(opts);
        document.activeElement = el;
      };
      if (String(tag).toLowerCase() === 'textarea') {
        createdTextareas.push(el);
      }
      return el;
    },
    execCommand(cmd) {
      const activeTextarea = body.children.find((c) => c.tagName === 'TEXTAREA') || null;
      execCalls.push({
        cmd,
        value: activeTextarea ? activeTextarea.value : null,
        inDom: Boolean(activeTextarea),
        readOnly: activeTextarea ? activeTextarea.readOnly : null,
        selected: activeTextarea ? activeTextarea.selected : null,
      });
      return execCommandImpl(cmd, activeTextarea);
    },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
  };

  if (initialActiveElement) {
    const origPrevFocus = initialActiveElement.focus.bind(initialActiveElement);
    initialActiveElement.focus = (opts) => {
      origPrevFocus(opts);
      document.activeElement = initialActiveElement;
    };
  }

  const windowObj = {
    AilaI18n: i18n,
    AilaMarkdown: { escapeHtml: (s) => String(s || ''), render: (s) => String(s || '') },
    addEventListener() {},
  };

  const navObj = { language: 'en-US' };
  if (clipboard !== undefined) {
    navObj.clipboard = clipboard;
  }

  const sandbox = {
    window: windowObj,
    document,
    navigator: navObj,
    console,
    setTimeout(fn, ms) {
      timers.push({ fn, ms });
      return timers.length;
    },
    clearTimeout() {},
    Promise,
    Array,
    String,
    Number,
    Boolean,
    Math,
    Date,
    RegExp,
    Error,
    Map,
    Set,
    JSON,
    URL: { createObjectURL: () => 'blob:mock', revokeObjectURL: () => {} },
    Blob: class MockBlob {},
  };

  vm.runInNewContext(code, sandbox, { filename: extrasPath });
  return {
    extras: windowObj.AilaExtras,
    toastApi: windowObj.AilaToast,
    i18n,
    document,
    body,
    createdTextareas,
    execCalls,
    timers,
  };
}

function extractFunctionSource(source, fnName) {
  const asyncMarker = `async function ${fnName}(`;
  const syncMarker = `function ${fnName}(`;
  let start = source.indexOf(asyncMarker);
  if (start === -1) start = source.indexOf(syncMarker);
  assert.notEqual(start, -1, `Could not find ${fnName} in app.js`);
  const braceStart = source.indexOf('{', source.indexOf(')', start));
  assert.notEqual(braceStart, -1, `Could not find body for ${fnName}`);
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
    if (inLineComment) { if (ch === '\n') inLineComment = false; continue; }
    if (inBlockComment) { if (ch === '*' && next === '/') { inBlockComment = false; i++; } continue; }
    if (escaped) { escaped = false; continue; }
    if (inSingle) { if (ch === '\\') escaped = true; else if (ch === "'") inSingle = false; continue; }
    if (inDouble) { if (ch === '\\') escaped = true; else if (ch === '"') inDouble = false; continue; }
    if (inTemplate) { if (ch === '\\') escaped = true; else if (ch === '`') inTemplate = false; continue; }
    if (ch === '/' && next === '/') { inLineComment = true; i++; continue; }
    if (ch === '/' && next === '*') { inBlockComment = true; i++; continue; }
    if (ch === "'") { inSingle = true; continue; }
    if (ch === '"') { inDouble = true; continue; }
    if (ch === '`') { inTemplate = true; continue; }
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return source.slice(start, i + 1);
    }
  }
  throw new Error(`Unbalanced braces for ${fnName}`);
}

function extractApiBodyClickListener(source) {
  const marker = "$('api-body').addEventListener('click', async (e) => {";
  const start = source.indexOf(marker);
  assert.notEqual(start, -1, 'Could not find #api-body click listener in app.js');
  const arrowStart = source.indexOf('async (e) => {', start);
  const braceStart = source.indexOf('{', arrowStart);
  let depth = 0;
  let inSingle = false;
  let inDouble = false;
  let inTemplate = false;
  let escaped = false;
  for (let i = braceStart; i < source.length; i++) {
    const ch = source[i];
    if (escaped) { escaped = false; continue; }
    if (inSingle) { if (ch === '\\') escaped = true; else if (ch === "'") inSingle = false; continue; }
    if (inDouble) { if (ch === '\\') escaped = true; else if (ch === '"') inDouble = false; continue; }
    if (inTemplate) { if (ch === '\\') escaped = true; else if (ch === '`') inTemplate = false; continue; }
    if (ch === "'") { inSingle = true; continue; }
    if (ch === '"') { inDouble = true; continue; }
    if (ch === '`') { inTemplate = true; continue; }
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return source.slice(arrowStart, i + 1);
    }
  }
  throw new Error('Unbalanced braces for #api-body click listener');
}

function createAppCopyHarness({ copyTextToClipboard }) {
  const source = fs.readFileSync(appPath, 'utf8');
  const i18n = loadI18n('en');
  const toasts = [];
  const timers = [];

  const splitInlineThinkSrc = extractFunctionSource(source, 'splitInlineThink');
  const getMessagePartsSrc = extractFunctionSource(source, 'getMessageParts');
  const handleMessageClickSrc = extractFunctionSource(source, 'handleMessageClick');
  const apiBodyClickSrc = extractApiBodyClickListener(source);

  const sandbox = {
    window: { AilaExtras: { copyTextToClipboard }, AilaI18n: i18n },
    t: (k, vars) => i18n.t(k, vars),
    showToast: (msg, kind = 'info') => toasts.push({ msg, kind }),
    copyTextToClipboard: (text) => copyTextToClipboard(text),
    state: { apiTab: 'curl', server: { authRequired: false } },
    renderApiModal: () => {},
    openAuthModal: () => {},
    saveSessions: () => {},
    toggleMessageTts: async () => {},
    regenerateAt: async () => {},
    forkSession: () => {},
    setTimeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
    Number,
    Boolean,
    String,
    Promise,
  };

  vm.runInNewContext(
    `${splitInlineThinkSrc}\n${getMessagePartsSrc}\n${handleMessageClickSrc}\nthis.handleMessageClick = handleMessageClick;\nthis.apiBodyClick = ${apiBodyClickSrc};`,
    sandbox,
    { filename: appPath }
  );

  return {
    handleMessageClick: sandbox.handleMessageClick,
    apiBodyClick: sandbox.apiBodyClick,
    t: sandbox.t,
    toasts,
    timers,
  };
}

async function testClipboardApiSuccess() {
  const written = [];
  const { extras, execCalls } = loadExtras({
    clipboard: {
      async writeText(text) {
        written.push(text);
      },
    },
  });

  const ok = await extras.copyTextToClipboard('hello secure');
  assert.equal(ok, true, 'copyTextToClipboard should resolve true when navigator.clipboard.writeText succeeds');
  assert.deepEqual(written, ['hello secure']);
  assert.equal(execCalls.length, 0, 'Should not invoke execCommand fallback when Clipboard API succeeds');
}

async function testHttpLanFallbackWithoutNavigatorClipboard() {
  const prevBtn = createMockElement('button', 'trigger-btn');
  const { extras, document, body, createdTextareas, execCalls } = loadExtras({
    clipboard: undefined,
    execCommandImpl: () => true,
    initialActiveElement: prevBtn,
  });

  const ok = await extras.copyTextToClipboard('hello lan');
  assert.equal(ok, true, 'HTTP LAN fallback should resolve true when execCommand returns true');
  assert.equal(execCalls.length, 1);
  assert.equal(execCalls[0].cmd, 'copy');
  assert.equal(execCalls[0].value, 'hello lan');
  assert.equal(execCalls[0].inDom, true);
  assert.equal(execCalls[0].readOnly, true);
  assert.equal(execCalls[0].selected, true);

  assert.equal(createdTextareas.length, 1);
  assert.equal(createdTextareas[0].style.position, 'fixed');
  assert.equal(createdTextareas[0].style.opacity, '0');
  assert.equal(body.children.length, 0, 'Temporary textarea must be removed from document.body');
  assert.equal(document.activeElement, prevBtn, 'Focus must be restored to previously active element');
}

async function testRejectionAndFallbackFailureReturnFalseCleanly() {
  let unhandled = 0;
  const onUnhandled = () => { unhandled++; };
  process.on('unhandledRejection', onUnhandled);
  try {
    // Case 1: writeText rejects and execCommand returns false
    const env1 = loadExtras({
      clipboard: {
        writeText() {
          return Promise.reject(new Error('NotAllowedError'));
        },
      },
      execCommandImpl: () => false,
    });
    const ok1 = await env1.extras.copyTextToClipboard('secret');
    assert.equal(ok1, false, 'Should resolve false when writeText rejects and execCommand returns false');
    assert.equal(env1.body.children.length, 0, 'Textarea must be cleaned up on execCommand false');

    // Case 2: writeText rejects and execCommand throws
    const env2 = loadExtras({
      clipboard: {
        writeText() {
          return Promise.reject(new Error('NotAllowedError'));
        },
      },
      execCommandImpl: () => { throw new Error('execCommand blocked'); },
    });
    const ok2 = await env2.extras.copyTextToClipboard('secret');
    assert.equal(ok2, false, 'Should resolve false when writeText rejects and execCommand throws');
    assert.equal(env2.body.children.length, 0, 'Textarea must be cleaned up when execCommand throws');

    // Case 3: writeText rejects but execCommand fallback succeeds
    const env3 = loadExtras({
      clipboard: {
        writeText() {
          return Promise.reject(new Error('NotAllowedError'));
        },
      },
      execCommandImpl: () => true,
    });
    const ok3 = await env3.extras.copyTextToClipboard('fallback-ok');
    assert.equal(ok3, true, 'Should fall back to execCommand when writeText rejects');
    assert.equal(env3.execCalls[0].value, 'fallback-ok');

    await new Promise((r) => setImmediate(r));
    assert.equal(unhandled, 0, 'Must not emit unhandledRejection');
  } finally {
    process.off('unhandledRejection', onUnhandled);
  }
}

async function testAllFiveHandlersSuccessAndFailure() {
  // 1-4: app.js handlers
  for (const shouldSucceed of [true, false]) {
    const copiedTexts = [];
    const harness = createAppCopyHarness({
      copyTextToClipboard: async (text) => {
        copiedTexts.push(text);
        return shouldSucceed;
      },
    });

    // Handler 1: Chat .copy-code-btn
    const chatCodeBtn = createMockElement('button');
    chatCodeBtn.textContent = harness.t('copy');
    const chatCodeBlock = { querySelector: (sel) => (sel === 'code' ? { textContent: 'console.log(1);' } : null) };
    chatCodeBtn.closest = (sel) => (sel === '.copy-code-btn' ? chatCodeBtn : sel === '.code-block' ? chatCodeBlock : null);
    await harness.handleMessageClick({ target: chatCodeBtn }, { messages: [] });
    assert.equal(copiedTexts.at(-1), 'console.log(1);');
    if (shouldSucceed) {
      assert.equal(chatCodeBtn.textContent, harness.t('copied'));
      assert.deepEqual(harness.toasts.at(-1), { msg: harness.t('toastCopiedCode'), kind: 'ok' });
    } else {
      assert.equal(chatCodeBtn.textContent, harness.t('copy'));
      assert.deepEqual(harness.toasts.at(-1), { msg: harness.t('toastCopyFailed'), kind: 'err' });
    }

    // Handler 2: Chat .copy-msg-btn (with inline <think> stripping)
    const msgBtn = createMockElement('button');
    msgBtn.textContent = harness.t('copy');
    msgBtn.dataset.idx = '0';
    msgBtn.closest = (sel) => (sel === '.copy-msg-btn' ? msgBtn : null);
    const session = {
      messages: [
        { role: 'assistant', content: '<think>secret reasoning</think>\nFinal answer' },
      ],
    };
    await harness.handleMessageClick({ target: msgBtn }, session);
    assert.equal(copiedTexts.at(-1), 'Final answer', '.copy-msg-btn must strip inline <think> blocks');
    if (shouldSucceed) {
      assert.equal(msgBtn.textContent, harness.t('copied'));
      assert.deepEqual(harness.toasts.at(-1), { msg: harness.t('toastCopiedMessage'), kind: 'ok' });
    } else {
      assert.equal(msgBtn.textContent, harness.t('copy'));
      assert.deepEqual(harness.toasts.at(-1), { msg: harness.t('toastCopyFailed'), kind: 'err' });
    }

    // Handler 3: API Console #api-copy-base-btn
    const apiBaseBtn = createMockElement('button', 'api-copy-base-btn');
    apiBaseBtn.textContent = harness.t('apiCopyBaseUrl');
    apiBaseBtn.dataset.copyText = 'http://192.168.1.50:8080/v1';
    apiBaseBtn.closest = (sel) => (sel === '#api-copy-base-btn' ? apiBaseBtn : null);
    await harness.apiBodyClick({ target: apiBaseBtn });
    assert.equal(copiedTexts.at(-1), 'http://192.168.1.50:8080/v1');
    if (shouldSucceed) {
      assert.equal(apiBaseBtn.textContent, harness.t('copied'));
      assert.deepEqual(harness.toasts.at(-1), { msg: harness.t('toastCopiedBaseUrl'), kind: 'ok' });
    } else {
      assert.equal(apiBaseBtn.textContent, harness.t('apiCopyBaseUrl'));
      assert.deepEqual(harness.toasts.at(-1), { msg: harness.t('toastCopyFailed'), kind: 'err' });
    }

    // Handler 4: API Console .copy-code-btn
    const apiCodeBtn = createMockElement('button');
    apiCodeBtn.textContent = harness.t('copy');
    const apiCodeBlock = { querySelector: (sel) => (sel === 'code' ? { textContent: 'curl http://192.168.1.50:8080/v1/models' } : null) };
    apiCodeBtn.closest = (sel) => (sel === '.copy-code-btn' ? apiCodeBtn : sel === '.code-block' ? apiCodeBlock : null);
    await harness.apiBodyClick({ target: apiCodeBtn });
    assert.equal(copiedTexts.at(-1), 'curl http://192.168.1.50:8080/v1/models');
    if (shouldSucceed) {
      assert.equal(apiCodeBtn.textContent, harness.t('copied'));
      assert.deepEqual(harness.toasts.at(-1), { msg: harness.t('toastCopiedCode'), kind: 'ok' });
    } else {
      assert.equal(apiCodeBtn.textContent, harness.t('copy'));
      assert.deepEqual(harness.toasts.at(-1), { msg: harness.t('toastCopyFailed'), kind: 'err' });
    }
  }

  // Handler 5: Logs modal #logs-copy-btn in extras.js
  for (const shouldSucceed of [true, false]) {
    const logsCopyBtn = createMockElement('button', 'logs-copy-btn');
    const logsBody = createMockElement('div', 'logs-body');
    const toastContainer = createMockElement('div', 'toast-container');
    logsBody.querySelectorAll = (sel) => (
      sel === '.log-line'
        ? [{ textContent: '[info] line 1' }, { textContent: '[info] line 2' }]
        : []
    );

    const env = loadExtras({
      clipboard: undefined,
      execCommandImpl: () => shouldSucceed,
      elementsById: {
        'logs-copy-btn': logsCopyBtn,
        'logs-body': logsBody,
        'toast-container': toastContainer,
      },
    });
    env.extras.init({});
    logsCopyBtn.textContent = env.i18n.t('copy');

    await logsCopyBtn.trigger('click', {});
    assert.equal(env.execCalls.length, 1);
    assert.equal(env.execCalls[0].value, '[info] line 1\n[info] line 2');

    const lastToast = toastContainer.children.at(-1);
    assert.ok(lastToast, 'Logs copy handler must emit a toast');
    if (shouldSucceed) {
      assert.equal(logsCopyBtn.textContent, env.i18n.t('copied'));
      assert.equal(lastToast.className, 'toast toast-ok');
      assert.equal(lastToast.children[1].textContent, env.i18n.t('toastCopiedLogs'));
    } else {
      assert.equal(logsCopyBtn.textContent, env.i18n.t('copy'));
      assert.equal(lastToast.className, 'toast toast-err');
      assert.equal(lastToast.children[1].textContent, env.i18n.t('toastCopyFailed'));
    }
  }
}

async function testCopyMsgFallsBackToReasoningOnlyWhenAnswerEmpty() {
  const copiedTexts = [];
  const harness = createAppCopyHarness({
    copyTextToClipboard: async (text) => {
      copiedTexts.push(text);
      return true;
    },
  });

  const makeBtn = (idx) => {
    const btn = createMockElement('button');
    btn.textContent = harness.t('copy');
    btn.dataset.idx = String(idx);
    btn.closest = (sel) => (sel === '.copy-msg-btn' ? btn : null);
    return btn;
  };

  const session = {
    messages: [
      { role: 'assistant', content: '<think>only reasoning inside tags</think>' },
      { role: 'assistant', reasoning: 'separate reasoning', content: 'clean answer' },
      { role: 'assistant', reasoning: 'only separate reasoning', content: '' },
    ],
  };

  await harness.handleMessageClick({ target: makeBtn(0) }, session);
  assert.equal(copiedTexts.at(-1), 'only reasoning inside tags');

  await harness.handleMessageClick({ target: makeBtn(1) }, session);
  assert.equal(copiedTexts.at(-1), 'clean answer');

  await harness.handleMessageClick({ target: makeBtn(2) }, session);
  assert.equal(copiedTexts.at(-1), 'only separate reasoning');
}

function testI18nParityAndNoUnguardedAppClipboardCalls() {
  const enI18n = loadI18n('en');
  const zhI18n = loadI18n('zh');
  assert.equal(enI18n.t('toastCopyFailed'), 'Copy to clipboard failed');
  assert.equal(zhI18n.t('toastCopyFailed'), '复制到剪贴板失败');

  const appSource = fs.readFileSync(appPath, 'utf8');
  assert.equal(
    appSource.includes('navigator.clipboard'),
    false,
    'app.js must delegate all clipboard writes through copyTextToClipboard'
  );
}

(async () => {
  await testClipboardApiSuccess();
  await testHttpLanFallbackWithoutNavigatorClipboard();
  await testRejectionAndFallbackFailureReturnFalseCleanly();
  await testAllFiveHandlersSuccessAndFailure();
  await testCopyMsgFallsBackToReasoningOnlyWhenAnswerEmpty();
  testI18nParityAndNoUnguardedAppClipboardCalls();
  console.log('All webui clipboard tests passed.');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
