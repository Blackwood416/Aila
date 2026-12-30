#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const webuiDir = path.join(repoRoot, 'src', 'server', 'webui');
const i18nPath = path.join(webuiDir, 'i18n.js');
const extrasPath = path.join(webuiDir, 'extras.js');
const appPath = path.join(webuiDir, 'app.js');

function decodeHtml(str) {
  return String(str || '')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&amp;/g, '&');
}

function createClassList(el) {
  const getSet = () => new Set(String(el._className || '').split(/\s+/).filter(Boolean));
  const saveSet = (set) => { el._className = Array.from(set).join(' '); };
  return {
    add(...cls) {
      const s = getSet();
      cls.forEach((c) => { if (c) s.add(c); });
      saveSet(s);
    },
    remove(...cls) {
      const s = getSet();
      cls.forEach((c) => s.delete(c));
      saveSet(s);
    },
    contains(c) { return getSet().has(c); },
    toggle(c, force) {
      const s = getSet();
      const next = force === undefined ? !s.has(c) : Boolean(force);
      if (next) s.add(c); else s.delete(c);
      saveSet(s);
      return next;
    },
    toArray() { return Array.from(getSet()).sort(); },
  };
}

function camelFromDataAttr(name) {
  return name.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
}

function matchesSelector(el, selector) {
  const sel = selector.trim();
  if (!sel) return false;
  if (sel.includes(',')) {
    return sel.split(',').some((part) => matchesSelector(el, part));
  }
  if (sel.startsWith('#')) {
    return el.id === sel.slice(1);
  }
  // Handle compound class + attribute selectors like ".config-banner.warn", "[data-section][data-key]",
  // ".env-input[data-env-key=\"...\"]", ".media-tab-btn"
  let rest = sel;
  const tagMatch = rest.match(/^[a-zA-Z][a-zA-Z0-9-]*/);
  if (tagMatch) {
    if (el.tagName !== tagMatch[0].toUpperCase()) return false;
    rest = rest.slice(tagMatch[0].length);
  }
  const classMatches = rest.match(/\.[a-zA-Z0-9_-]+/g) || [];
  for (const cm of classMatches) {
    if (!el.classList.contains(cm.slice(1))) return false;
  }
  const attrRegex = /\[([a-zA-Z0-9_-]+)(?:="([^"]*)")?\]/g;
  let m;
  while ((m = attrRegex.exec(rest)) !== null) {
    const attrName = m[1];
    const expected = m[2];
    const actual = el.getAttribute(attrName);
    if (actual === null) return false;
    if (expected !== undefined && actual !== expected) return false;
  }
  return true;
}

function createFakeDom() {
  const rootElements = new Map();
  const docListeners = new Map();

  function walk(node, visitor) {
    for (const child of node.children) {
      visitor(child);
      walk(child, visitor);
    }
  }

  function createElement(tagName = 'div', id = '', initialClasses = '') {
    const attrs = new Map();
    const listeners = new Map();
    const el = {
      tagName: String(tagName).toUpperCase(),
      id: id || '',
      _className: initialClasses || '',
      _innerHTML: '',
      _innerHtmlWrites: 0,
      textContent: '',
      value: '',
      checked: false,
      disabled: false,
      tabIndex: 0,
      scrollTop: 0,
      scrollHeight: 0,
      clientHeight: 0,
      style: {},
      dataset: {},
      children: [],
      parentNode: null,
      parentElement: null,
      isConnected: true,
      get firstChild() { return this.children[0] || null; },
      get firstElementChild() { return this.children[0] || null; },
      get className() { return this._className; },
      set className(v) { this._className = String(v || ''); },
      get innerHTML() { return this._innerHTML; },
      set innerHTML(html) {
        this._innerHtmlWrites += 1;
        this._innerHTML = String(html || '');
        this.children = [];
        parseHtmlInto(this, this._innerHTML);
      },
      setAttribute(k, v) {
        const key = String(k).toLowerCase();
        const val = String(v);
        attrs.set(key, val);
        if (key === 'id') this.id = val;
        if (key === 'class') this._className = val;
        if (key === 'value') this.value = val;
        if (key === 'disabled') this.disabled = true;
        if (key === 'checked') this.checked = true;
        if (key.startsWith('data-')) this.dataset[camelFromDataAttr(key)] = val;
      },
      getAttribute(k) {
        const key = String(k).toLowerCase();
        if (key === 'id') return this.id || null;
        if (key === 'class') return this._className || null;
        if (key === 'disabled') return this.disabled ? (attrs.has('disabled') ? attrs.get('disabled') : '') : null;
        if (key.startsWith('data-')) {
          const dk = camelFromDataAttr(key);
          if (Object.prototype.hasOwnProperty.call(this.dataset, dk)) return String(this.dataset[dk]);
        }
        return attrs.has(key) ? attrs.get(key) : null;
      },
      hasAttribute(k) {
        return this.getAttribute(k) !== null;
      },
      removeAttribute(k) {
        const key = String(k).toLowerCase();
        attrs.delete(key);
        if (key === 'disabled') this.disabled = false;
        if (key === 'checked') this.checked = false;
        if (key.startsWith('data-')) delete this.dataset[camelFromDataAttr(key)];
      },
      appendChild(child) {
        if (child.parentNode) child.remove();
        child.parentNode = this;
        child.parentElement = this;
        this.children.push(child);
        return child;
      },
      prepend(child) {
        if (child.parentNode) child.remove();
        child.parentNode = this;
        child.parentElement = this;
        this.children.unshift(child);
      },
      insertBefore(child, ref) {
        if (child.parentNode) child.remove();
        child.parentNode = this;
        child.parentElement = this;
        const idx = ref ? this.children.indexOf(ref) : -1;
        if (idx >= 0) this.children.splice(idx, 0, child);
        else this.children.push(child);
        return child;
      },
      removeChild(child) {
        const idx = this.children.indexOf(child);
        if (idx >= 0) {
          this.children.splice(idx, 1);
          child.parentNode = null;
          child.parentElement = null;
        }
        return child;
      },
      remove() {
        if (this.parentNode) this.parentNode.removeChild(this);
      },
      replaceWith(nextEl) {
        if (!this.parentNode) return;
        const p = this.parentNode;
        const idx = p.children.indexOf(this);
        if (idx >= 0) {
          nextEl.parentNode = p;
          nextEl.parentElement = p;
          p.children.splice(idx, 1, nextEl);
          this.parentNode = null;
          this.parentElement = null;
        }
      },
      querySelector(sel) {
        let found = null;
        walk(this, (n) => {
          if (!found && matchesSelector(n, sel)) found = n;
        });
        return found;
      },
      querySelectorAll(sel) {
        const out = [];
        walk(this, (n) => {
          if (matchesSelector(n, sel)) out.push(n);
        });
        return out;
      },
      closest(sel) {
        let cur = this;
        while (cur) {
          if (matchesSelector(cur, sel)) return cur;
          cur = cur.parentNode;
        }
        return null;
      },
      contains(target) {
        if (target === this) return true;
        let found = false;
        walk(this, (n) => { if (n === target) found = true; });
        return found;
      },
      focus() { documentObj.activeElement = this; },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      dispatchEvent(ev) {
        const eventObj = Object.assign({ target: this, preventDefault() {}, stopPropagation() {} }, ev);
        let cur = this;
        while (cur) {
          for (const fn of (cur._listeners.get(eventObj.type) || [])) fn(eventObj);
          cur = cur.parentNode;
        }
      },
      _listeners: listeners,
    };
    el.classList = createClassList(el);
    return el;
  }

  const VOID_TAGS = new Set(['input', 'img', 'br', 'hr', 'meta', 'link']);

  function parseAttributes(attrStr, el) {
    const attrRegex = /([a-zA-Z0-9_:-]+)(?:\s*=\s*"([^"]*)")?/g;
    let m;
    while ((m = attrRegex.exec(attrStr)) !== null) {
      const name = m[1].toLowerCase();
      const val = m[2] !== undefined ? decodeHtml(m[2]) : '';
      if (name === 'type') el.type = val;
      if (name === 'selected') el.selected = true;
      el.setAttribute(name, val);
    }
  }

  function parseHtmlInto(parent, html) {
    const stack = [parent];
    const tokenRegex = /<\/([a-zA-Z0-9-]+)\s*>|<([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
    let m;
    while ((m = tokenRegex.exec(html)) !== null) {
      if (m[1]) {
        const closeTag = m[1].toUpperCase();
        for (let i = stack.length - 1; i > 0; i--) {
          if (stack[i].tagName === closeTag) {
            const closed = stack[i];
            if (closed.tagName === 'SELECT') {
              const opts = closed.querySelectorAll('option');
              const selOpt = opts.find((o) => o.selected) || opts[0];
              if (selOpt) closed.value = selOpt.value;
            }
            if (closed.tagName === 'TEXTAREA') {
              closed.value = closed.textContent;
            }
            stack.length = i;
            break;
          }
        }
      } else if (m[2]) {
        const tag = m[2].toLowerCase();
        const attrStr = m[3] || '';
        const selfClosing = attrStr.trim().endsWith('/') || VOID_TAGS.has(tag);
        const cleanAttrs = attrStr.replace(/\/\s*$/, '');
        const el = createElement(tag);
        parseAttributes(cleanAttrs, el);
        stack[stack.length - 1].appendChild(el);
        if (!selfClosing) stack.push(el);
      } else if (m[4]) {
        const text = decodeHtml(m[4]);
        stack[stack.length - 1].textContent += text;
      }
    }
  }

  function registerRoot(id, tag = 'div', classes = '') {
    const el = createElement(tag, id, classes);
    rootElements.set(id, el);
    return el;
  }

  function getElementById(id) {
    if (rootElements.has(id)) return rootElements.get(id);
    for (const root of rootElements.values()) {
      const found = root.querySelector('#' + id);
      if (found) return found;
    }
    return null;
  }

  function querySelectorAll(sel) {
    const out = [];
    for (const root of rootElements.values()) {
      if (matchesSelector(root, sel)) out.push(root);
      out.push(...root.querySelectorAll(sel));
    }
    return out;
  }

  function querySelector(sel) {
    return querySelectorAll(sel)[0] || null;
  }

  const documentObj = {
    hidden: false,
    activeElement: null,
    documentElement: { lang: 'en', getAttribute: () => 'dark' },
    title: '',
    createElement: (tag) => createElement(tag),
    getElementById,
    querySelector,
    querySelectorAll,
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
  };

  return { documentObj, registerRoot, createElement };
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
  assert.ok(sandbox.window.AilaI18n, 'AilaI18n must be defined');
  return sandbox.window.AilaI18n;
}

function createExtrasHarness(i18n, opts = {}) {
  const { documentObj, registerRoot, createElement } = createFakeDom();
  const mediaModal = registerRoot('media-modal', 'div', 'hidden');
  const mediaLabBody = createElement('div', 'media-lab-body', '');
  mediaModal.appendChild(mediaLabBody);
  const mediaStatusPills = createElement('div', 'media-status-pills', '');
  mediaModal.appendChild(mediaStatusPills);
  const configModal = registerRoot('config-modal', 'div', 'hidden');
  const configFormBody = createElement('div', 'config-form-body', '');
  configModal.appendChild(configFormBody);
  registerRoot('logs-modal', 'div', 'hidden');

  for (const tab of ['asr', 'align', 'tts', 'yolo']) {
    const tabBtn = createElement('button', 'media-tab-' + tab, 'media-tab-btn');
    tabBtn.dataset.mediaTab = tab;
    mediaModal.appendChild(tabBtn);
  }

  const pendingFetches = [];
  const apiFetch = opts.apiFetch || ((url, init) => new Promise((resolve, reject) => {
    pendingFetches.push({ url, init, resolve, reject });
  }));

  const sandbox = {
    window: {
      AilaI18n: i18n,
      AilaAuth: { apiFetch },
      addEventListener() {},
      URL: {
        createObjectURL: () => 'blob:fake',
        revokeObjectURL: () => {},
      },
      CSS: { escape: (v) => String(v) },
    },
    document: documentObj,
    FormData: class FakeFormData {
      constructor() { this.entries = []; }
      append(k, v) { this.entries.push([k, v]); }
    },
    File: class FakeFile {
      constructor(parts, name) { this.parts = parts; this.name = name; }
    },
    Blob: class FakeBlob {
      constructor(parts) { this.parts = parts; }
    },
    URL: {
      createObjectURL: () => 'blob:fake',
      revokeObjectURL: () => {},
    },
    performance: { now: () => Date.now() },
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    console,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Map,
    Set,
    Date,
    Promise,
    RegExp,
    JSON,
  };

  const extrasCode = fs.readFileSync(extrasPath, 'utf8');
  vm.runInNewContext(extrasCode, sandbox, { filename: extrasPath });
  const extras = sandbox.window.AilaExtras;
  assert.ok(extras, 'window.AilaExtras must be defined');

  let configData = null;
  extras.init({
    getConfigData: () => configData,
    showConfigBanner() {},
    showToast() {},
    getLastHealth: () => ({ status: 'ok' }),
  });

  return {
    extras,
    documentObj,
    pendingFetches,
    setConfigData: (cfg) => { configData = cfg; },
    $: (id) => documentObj.getElementById(id),
  };
}

function extractFunctionSource(source, fnName) {
  const asyncMarker = `async function ${fnName}(`;
  const syncMarker = `function ${fnName}(`;
  let start = source.indexOf(asyncMarker);
  if (start === -1) start = source.indexOf(syncMarker);
  assert.notEqual(start, -1, `Could not find ${fnName}`);
  const parenStart = source.indexOf('(', start);
  assert.notEqual(parenStart, -1, `Could not find parameter list for ${fnName}`);
  let pDepth = 0;
  let parenEnd = -1;
  for (let i = parenStart; i < source.length; i++) {
    if (source[i] === '(') pDepth++;
    else if (source[i] === ')') {
      pDepth--;
      if (pDepth === 0) { parenEnd = i; break; }
    }
  }
  assert.notEqual(parenEnd, -1, `Could not find closing paren for ${fnName}`);
  const braceStart = source.indexOf('{', parenEnd);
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
  throw new Error(`Unclosed function body for ${fnName}`);
}

function testMediaLabInPlaceHealthSyncAcrossTabs() {
  const i18n = loadI18n();
  i18n.setLang('en');

  const cases = [
    {
      tab: 'asr',
      inputId: 'media-asr-prompt',
      draftVal: 'keep my asr prompt',
      buttons: ['media-asr-run', 'media-asr-mic-btn'],
      hintKey: 'asrNotLoadedHint',
    },
    {
      tab: 'align',
      inputId: 'media-align-text',
      draftVal: 'keep my align transcript',
      buttons: ['media-align-run', 'media-align-mic-btn'],
      hintKey: 'alignNotLoadedHint',
    },
    {
      tab: 'tts',
      inputId: 'media-tts-text',
      draftVal: 'keep my tts synthesis draft',
      buttons: ['media-tts-run'],
      hintKey: 'ttsNotLoadedHint',
    },
    {
      tab: 'yolo',
      inputId: 'media-yolo-max',
      draftVal: '42',
      buttons: ['media-yolo-run'],
      hintKey: 'yoloNotLoadedHint',
    },
  ];

  for (const tc of cases) {
    const { extras, $ } = createExtrasHarness(i18n);
    const body = $('media-lab-body');

    // Open Media Lab with all modalities unloaded
    extras.onHealthUpdate({
      modalities: { asr: false, align: false, tts: false, yolo: false },
    });
    extras.openMediaTab(tc.tab);

    assert.ok(body.querySelector('.config-banner.warn'), `${tc.tab}: warning banner must exist when unloaded`);
    for (const btnId of tc.buttons) {
      const btn = $(btnId);
      assert.ok(btn, `${tc.tab}: ${btnId} must exist`);
      assert.equal(btn.disabled, true, `${tc.tab}: ${btnId} must start disabled`);
    }

    // User types a draft into the active tab
    const inputEl = $(tc.inputId);
    assert.ok(inputEl, `${tc.tab}: ${tc.inputId} must exist`);
    inputEl.value = tc.draftVal;

    const writesBeforeLoad = body._innerHtmlWrites;

    // Health update reports loaded modality (ttsEngine unchanged)
    extras.onHealthUpdate({
      modalities: { asr: true, align: true, tts: true, yolo: true },
    });

    assert.equal(
      body._innerHtmlWrites,
      writesBeforeLoad,
      `${tc.tab}: onHealthUpdate must sync in place without rewriting #media-lab-body.innerHTML`
    );
    assert.equal(
      body.querySelector('.config-banner.warn'),
      null,
      `${tc.tab}: warning banner must be removed once loaded`
    );
    for (const btnId of tc.buttons) {
      const btn = $(btnId);
      assert.equal(btn.disabled, false, `${tc.tab}: ${btnId} must enable once loaded`);
      assert.equal(btn.hasAttribute('disabled'), false, `${tc.tab}: ${btnId} disabled attribute must be removed`);
    }
    assert.equal($(tc.inputId).value, tc.draftVal, `${tc.tab}: user input must remain untouched`);

    // Health update reports modality unloaded again -> restores warning banner and disables buttons in place
    extras.onHealthUpdate({
      modalities: { asr: false, align: false, tts: false, yolo: false },
    });

    assert.equal(
      body._innerHtmlWrites,
      writesBeforeLoad,
      `${tc.tab}: unloading must also sync in place without rewriting innerHTML`
    );
    const restoredBanner = body.querySelector('.config-banner.warn');
    assert.ok(restoredBanner, `${tc.tab}: warning banner must be re-added when unloaded`);
    assert.equal(restoredBanner.textContent, i18n.t(tc.hintKey));
    for (const btnId of tc.buttons) {
      const btn = $(btnId);
      assert.equal(btn.disabled, true, `${tc.tab}: ${btnId} must disable when unloaded`);
      assert.equal(btn.hasAttribute('disabled'), true, `${tc.tab}: ${btnId} disabled attribute must be set`);
    }
    assert.equal($(tc.inputId).value, tc.draftVal, `${tc.tab}: user input must survive unload transition`);
  }
}

async function testMediaLabBusyFlagRespectedDuringHealthSync() {
  const i18n = loadI18n();
  i18n.setLang('en');

  // Test TTS busy: clicking #media-tts-run starts in-flight fetch (ttsBusy = true)
  const { extras, $, pendingFetches } = createExtrasHarness(i18n);
  extras.onHealthUpdate({
    modalities: { asr: true, align: true, tts: true, yolo: true },
  });
  extras.openMediaTab('tts');

  $('media-tts-text').value = 'Synthesize while busy';
  const body = $('media-lab-body');
  $('media-tts-run').dispatchEvent({ type: 'click' });
  await Promise.resolve();

  assert.equal(pendingFetches.length, 1, 'Expected /v1/audio/speech request to be in-flight');
  assert.equal($('media-tts-run').disabled, true, 'TTS run button must be disabled while busy');

  // Health poll toggles tts false -> true while ttsBusy is still true
  const writesWhileBusy = body._innerHtmlWrites;
  extras.onHealthUpdate({ modalities: { asr: true, align: true, tts: false, yolo: true } });
  extras.onHealthUpdate({ modalities: { asr: true, align: true, tts: true, yolo: true } });

  assert.equal(body._innerHtmlWrites, writesWhileBusy, 'Health sync during busy must remain in-place');
  assert.equal(
    $('media-tts-run').disabled,
    true,
    'TTS run button must stay disabled while ttsBusy is true even after health reports loaded'
  );
  assert.equal(
    $('media-tts-run').hasAttribute('disabled'),
    true,
    'TTS run button disabled attribute must remain set while busy'
  );

  // Resolve in-flight TTS request -> busy clears and button re-enables
  pendingFetches.shift().resolve({
    ok: false,
    status: 500,
    headers: { get: () => 'application/json' },
    json: async () => ({ error: { message: 'done' } }),
    text: async () => JSON.stringify({ error: { message: 'done' } }),
  });
  for (let i = 0; i < 6; i++) await Promise.resolve();
  assert.equal($('media-tts-run').disabled, false, 'TTS run button must re-enable after busy clears');
}

function testMediaLabTtsEngineSwitchPreservesDrafts() {
  const i18n = loadI18n();
  i18n.setLang('en');
  const { extras, $ } = createExtrasHarness(i18n);
  const body = $('media-lab-body');

  extras.onHealthUpdate({
    modalities: { asr: false, align: false, tts: false, yolo: false },
    tts_backend: 'qwen3_tts',
  });
  extras.openMediaTab('tts');
  assert.ok($('media-tts-voice'), 'Qwen3-TTS voice input must exist initially');
  assert.equal($('media-tts-timesteps'), null, 'VoxCPM2 timesteps input must not exist for Qwen3-TTS');

  $('media-tts-text').value = 'Draft across TTS engine switch';
  $('media-tts-seed').value = '12345';
  const writesBeforeSwitch = body._innerHtmlWrites;

  extras.onHealthUpdate({
    modalities: { asr: false, align: false, tts: true, yolo: false },
    tts_backend: 'voxcpm2',
  });

  assert.ok(
    body._innerHtmlWrites > writesBeforeSwitch,
    'Changing ttsEngine must re-render Media Lab so VoxCPM2 controls appear'
  );
  assert.ok($('media-tts-timesteps'), 'VoxCPM2 timesteps control must be rendered');
  assert.equal($('media-tts-voice'), null, 'Qwen3-TTS voice control must be removed for VoxCPM2');
  assert.equal($('media-tts-text').value, 'Draft across TTS engine switch', 'TTS text draft must survive engine switch');
  assert.equal($('media-tts-seed').value, '12345', 'TTS seed draft must survive engine switch');
  assert.equal($('media-tts-run').disabled, false, 'TTS run button must be enabled when loaded');
}

function testMediaLabLangChangePreservesDrafts() {
  const i18n = loadI18n();
  i18n.setLang('en');
  const { extras, $ } = createExtrasHarness(i18n);

  extras.onHealthUpdate({
    modalities: { asr: true, align: true, tts: true, yolo: true },
    tts_backend: 'qwen3_tts',
  });

  // 1. ASR tab: text, numeric, checkbox
  extras.openMediaTab('asr');
  $('media-asr-lang').value = 'Japanese';
  $('media-asr-prompt').value = 'technical terms';
  $('media-asr-seg').value = '25';
  $('media-asr-past').checked = false;

  i18n.setLang('zh');
  extras.onLangChange();

  assert.equal($('media-asr-lang').value, 'Japanese');
  assert.equal($('media-asr-prompt').value, 'technical terms');
  assert.equal($('media-asr-seg').value, '25');
  assert.equal($('media-asr-past').checked, false);
  assert.equal($('media-asr-run').textContent, i18n.t('asrRunBtn'));

  // 2. TTS tab: textarea, select, numeric
  extras.openMediaTab('tts');
  $('media-tts-text').value = 'Preserve this TTS draft on language switch';
  $('media-tts-format').value = 'pcm';
  $('media-tts-clone-mode').value = '2';
  $('media-tts-temp').value = '0.75';

  i18n.setLang('en');
  extras.onLangChange();

  assert.equal($('media-tts-text').value, 'Preserve this TTS draft on language switch');
  assert.equal($('media-tts-format').value, 'pcm');
  assert.equal($('media-tts-clone-mode').value, '2');
  assert.equal($('media-tts-temp').value, '0.75');
  assert.equal($('media-tts-run').textContent, i18n.t('ttsRunBtn'));

  // 3. YOLO tab: range + number
  extras.openMediaTab('yolo');
  $('media-yolo-conf').value = '0.65';
  $('media-yolo-max').value = '77';

  i18n.setLang('zh');
  extras.onLangChange();

  assert.equal($('media-yolo-conf').value, '0.65');
  assert.equal($('media-yolo-max').value, '77');
}

function testServerConfigSwitchLanguagePreservesDraftsAndEnvState() {
  const i18n = loadI18n();
  i18n.setLang('en');

  const { extras, documentObj, setConfigData, $ } = createExtrasHarness(i18n);
  const { registerRoot } = (() => ({
    registerRoot: (id, tag = 'div', classes = '') => {
      const el = documentObj.createElement(tag);
      el.id = id;
      el.className = classes;
      return el;
    },
  }))();

  // Add elements required by renderConfigModal and switchLanguage
  const configModal = $('config-modal');
  configModal.classList.remove('hidden');

  const extraRoots = new Map([
    ['config-path-line', registerRoot('config-path-line', 'div', '')],
    ['config-restart-badge', registerRoot('config-restart-badge', 'span', 'hidden')],
    ['health-modal', registerRoot('health-modal', 'div', 'hidden')],
    ['api-modal', registerRoot('api-modal', 'div', 'hidden')],
  ]);

  const origGetById = documentObj.getElementById;
  documentObj.getElementById = (id) => {
    if (extraRoots.has(id)) return extraRoots.get(id);
    return origGetById(id);
  };

  const cfg = {
    config_path: '/tmp/aila-server.json',
    persistent_loaded: true,
    restart_pending: false,
    limits: { max_new_tokens_ceiling: 4096 },
    available_backends: ['auto', 'qwen3_nf4'],
    active: {
      immediate: {
        model_id: 'saved-model',
        log_level: 'info',
        default_temperature: 0.7,
        max_new_tokens: 512,
        max_body_bytes: 1048576,
        max_output_bytes: 2097152,
        request_timeout_ms: 60000,
        stream_stall_ms: 10000,
        stream_buffer_bytes: 65536,
      },
      restart_required: {
        model: '/models/qwen',
        backend: 'auto',
        kv_type: 'auto',
        host: '127.0.0.1',
        port: 8080,
        cors_origin: 'none',
        api_key_configured: true,
        enable_webui: true,
        context: 4096,
        prefill_chunk_size: 512,
        sessions: 4,
        decode_batch_size: 4,
        reuse_sessions: true,
        mtp: 'auto',
        mtp_max_context: 4096,
        warmup: true,
        memory_sample_ms: 1000,
        max_device_bytes: 0,
        max_pinned_host_bytes: 0,
        max_session_host_bytes: 0,
        env: { AILA_STANDARD_VAR: '1' },
      },
    },
    saved: null,
    effective_env: { AILA_STANDARD_VAR: '1' },
    env_catalog: [
      { key: 'AILA_STANDARD_VAR', tier: 'standard', group: 'General', type: 'int', default_val: '1', description: 'Standard knob' },
      { key: 'AILA_EXP_VAR', tier: 'experimental', group: 'Runtime', type: 'text', default_val: '', description: 'Experimental knob' },
    ],
  };
  cfg.saved = JSON.parse(JSON.stringify(cfg.active));
  setConfigData(cfg);
  extras.onConfigLoaded(cfg);

  const appCode = fs.readFileSync(appPath, 'utf8');
  const bundle = "'use strict';\n" +
    extractFunctionSource(appCode, 'getBackendSelectOptions') + '\n\n' +
    extractFunctionSource(appCode, 'cfgInputField') + '\n\n' +
    extractFunctionSource(appCode, 'captureConfigFormDraft') + '\n\n' +
    extractFunctionSource(appCode, 'restoreConfigFormDraft') + '\n\n' +
    extractFunctionSource(appCode, 'renderConfigModal') + '\n\n' +
    extractFunctionSource(appCode, 'switchLanguage') + '\n\n' +
    '({ renderConfigModal, switchLanguage });';

  const state = {
    configData: cfg,
    lastHealth: null,
    server: { maxNewTokensCeiling: 4096 },
  };
  const esc = (s) => String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
  const appSandbox = {
    $: (id) => documentObj.getElementById(id),
    esc,
    t: (key, vars) => i18n.t(key, vars),
    state,
    window: {
      AilaI18n: i18n,
      AilaExtras: extras,
      AilaMonitor: { onLangChange() {} },
    },
    updateHealthPillDisplay() {},
    syncDflash2TemperatureHint() {},
    updateModelUi() {},
    renderAll() {},
    renderHealthModal() {},
    renderApiModal() {},
    getBackendCatalog: () => ['auto', 'qwen3_nf4'],
    Boolean,
    String,
    Number,
    Array,
    Object,
    Set,
  };

  const api = vm.runInNewContext(bundle, appSandbox, { filename: appPath });
  api.renderConfigModal();

  // Verify initial English rendering
  assert.ok($('config-form-body').innerHTML.includes(i18n.t('cfgImmediateTitle')));
  assert.equal($('cfg-immediate-default_temperature').value, '0.7');
  assert.equal($('cfg-restart_required-reuse_sessions').checked, true);

  // User edits immediate, restart-required, API key, custom env, and envState controls
  $('cfg-immediate-default_temperature').value = '1.35';
  $('cfg-immediate-log_level').value = 'debug';
  $('cfg-immediate-model_id').value = 'unsaved-model-id';
  $('cfg-restart_required-port').value = '9090';
  $('cfg-restart_required-kv_type').value = 'int8';
  $('cfg-restart_required-reuse_sessions').checked = false;
  $('cfg-restart_required-api_key').value = 'sk-unsaved-secret';
  $('cfg-restart_required-api_key').dataset.clear = '0';

  // Switch env tier to experimental, set search, and edit an env draft via delegated events
  const expTab = $('config-form-body').querySelector('.env-tier-tab[data-env-tier="experimental"]');
  assert.ok(expTab, 'Experimental env tier tab must exist');
  expTab.dispatchEvent({ type: 'click' });

  const envSearch = $('env-search-input');
  envSearch.value = 'EXP';
  envSearch.dispatchEvent({ type: 'input' });

  const expInput = $('config-form-body').querySelector('.env-input[data-env-key="AILA_EXP_VAR"]');
  assert.ok(expInput, 'Experimental env input must be visible after selecting experimental tier');
  expInput.value = 'custom-exp-draft';
  expInput.dispatchEvent({ type: 'input' });

  $('env-custom-key-input').value = 'MY_CUSTOM_FLAG';
  $('env-custom-val-input').value = 'draft-value';

  // Switch language EN -> ZH
  api.switchLanguage('zh');

  // Verify localized labels updated to Chinese
  assert.ok(
    $('config-form-body').innerHTML.includes(i18n.t('cfgImmediateTitle')),
    'Config section title must re-render in zh'
  );
  assert.equal(i18n.getLang(), 'zh');

  // Verify all unsaved drafts survived
  assert.equal($('cfg-immediate-default_temperature').value, '1.35');
  assert.equal($('cfg-immediate-log_level').value, 'debug');
  assert.equal($('cfg-immediate-model_id').value, 'unsaved-model-id');
  assert.equal($('cfg-restart_required-port').value, '9090');
  assert.equal($('cfg-restart_required-kv_type').value, 'int8');
  assert.equal($('cfg-restart_required-reuse_sessions').checked, false);
  assert.equal($('cfg-restart_required-api_key').value, 'sk-unsaved-secret');
  assert.equal($('cfg-restart_required-api_key').dataset.clear, '0');
  assert.equal($('cfg-api-key-status').textContent, i18n.t('cfgPendingTag'));
  assert.equal($('env-custom-key-input').value, 'MY_CUSTOM_FLAG');
  assert.equal($('env-custom-val-input').value, 'draft-value');

  // Verify envState (tier, search, draftEnv) survived
  const activeTierTab = $('config-form-body').querySelector('.env-tier-tab.btn-active');
  assert.ok(activeTierTab);
  assert.equal(activeTierTab.dataset.envTier, 'experimental');
  assert.equal($('env-search-input').value, 'EXP');
  const restoredExpInput = $('config-form-body').querySelector('.env-input[data-env-key="AILA_EXP_VAR"]');
  assert.ok(restoredExpInput);
  assert.equal(restoredExpInput.value, 'custom-exp-draft');

  // Now test API key data-clear="1" state across ZH -> EN switch
  $('cfg-restart_required-api_key').value = '';
  $('cfg-restart_required-api_key').dataset.clear = '1';
  api.switchLanguage('en');

  assert.equal($('cfg-restart_required-api_key').value, '');
  assert.equal($('cfg-restart_required-api_key').dataset.clear, '1');
  assert.equal($('cfg-api-key-status').textContent, i18n.t('cfgApiKeyWillClear'));
  assert.equal($('cfg-immediate-default_temperature').value, '1.35');
}

(async () => {
  testMediaLabInPlaceHealthSyncAcrossTabs();
  await testMediaLabBusyFlagRespectedDuringHealthSync();
  testMediaLabTtsEngineSwitchPreservesDrafts();
  testMediaLabLangChangePreservesDrafts();
  testServerConfigSwitchLanguagePreservesDraftsAndEnvState();
  console.log('All webui media/config sync and draft preservation tests passed.');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
