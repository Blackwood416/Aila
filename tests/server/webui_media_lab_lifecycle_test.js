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

function createFakeDom(opts = {}) {
  const rootElements = new Map();
  const docListeners = new Map();
  const audioPauseCalls = [];

  function walk(node, visitor) {
    for (const child of node.children) {
      visitor(child);
      walk(child, visitor);
    }
  }

  function createElement(tagName = 'div', id = '', initialClasses = '') {
    const attrs = new Map();
    const listeners = new Map();
    const upperTag = String(tagName).toUpperCase();
    const el = {
      tagName: upperTag,
      id: id || '',
      _className: initialClasses || '',
      _innerHTML: '',
      textContent: '',
      value: '',
      checked: false,
      disabled: false,
      tabIndex: 0,
      style: {},
      dataset: {},
      children: [],
      parentNode: null,
      parentElement: null,
      isConnected: true,
      files: [],
      get firstChild() { return this.children[0] || null; },
      get className() { return this._className; },
      set className(v) { this._className = String(v || ''); },
      get innerHTML() { return this._innerHTML; },
      set innerHTML(html) {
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
    if (upperTag === 'AUDIO' && !opts.omitAudioPause) {
      el.paused = false;
      el.pauseCount = 0;
      el.pause = function pause() {
        this.paused = true;
        this.pauseCount += 1;
        audioPauseCalls.push({
          id: this.id || '',
          src: this.getAttribute('src') || '',
          isRef: this.hasAttribute('data-tts-ref-audio'),
        });
      };
    }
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
              const optsEl = closed.querySelectorAll('option');
              const selOpt = optsEl.find((o) => o.selected) || optsEl[0];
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

  const documentObj = {
    hidden: false,
    activeElement: null,
    documentElement: { lang: 'en', getAttribute: () => 'dark' },
    title: '',
    createElement: (tag) => createElement(tag),
    getElementById,
    querySelector: (sel) => querySelectorAll(sel)[0] || null,
    querySelectorAll,
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
  };

  return { documentObj, registerRoot, createElement, audioPauseCalls };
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
    localStorage: { getItem: () => null, setItem: () => {} },
    navigator: { language: 'en-US' },
  };
  vm.runInNewContext(code, sandbox, { filename: i18nPath });
  return sandbox.window.AilaI18n;
}

async function flushMicrotasks(turns = 8) {
  for (let i = 0; i < turns; i++) {
    await Promise.resolve();
  }
}

function createHarness(opts = {}) {
  const i18n = loadI18n();
  i18n.setLang('en');

  const { documentObj, registerRoot, createElement, audioPauseCalls } = createFakeDom(opts);
  const mediaModal = registerRoot('media-modal', 'div', 'hidden');
  const mediaLabBody = createElement('div', 'media-lab-body', '');
  mediaModal.appendChild(mediaLabBody);
  const mediaStatusPills = createElement('div', 'media-status-pills', '');
  mediaModal.appendChild(mediaStatusPills);
  registerRoot('logs-modal', 'div', 'hidden');

  for (const tab of ['asr', 'align', 'tts', 'yolo']) {
    const tabBtn = createElement('button', 'media-tab-' + tab, 'media-tab-btn');
    tabBtn.dataset.mediaTab = tab;
    mediaModal.appendChild(tabBtn);
  }

  let blobSeq = 0;
  const createdUrls = [];
  const revokedUrls = [];
  const liveUrls = new Set();
  const fakeUrlApi = {
    createObjectURL(obj) {
      const url = 'blob:media-' + (++blobSeq);
      createdUrls.push({ url, obj });
      liveUrls.add(url);
      return url;
    },
    revokeObjectURL(url) {
      revokedUrls.push(url);
      liveUrls.delete(url);
    },
  };

  const pendingFetches = [];
  const apiFetch = (url, init = {}) => new Promise((resolve, reject) => {
    const entry = { url, init, signal: init.signal || null, resolve, reject };
    if (init.signal && opts.rejectOnAbort) {
      init.signal.addEventListener('abort', () => {
        const err = new Error('The operation was aborted.');
        err.name = 'AbortError';
        reject(err);
      });
    }
    pendingFetches.push(entry);
  });

  const pendingFileReads = [];
  class FakeFileReader {
    constructor() {
      this.result = null;
      this.error = null;
      this.onload = null;
      this.onerror = null;
    }
    readAsDataURL(file) {
      const rec = {
        file,
        resolve: (b64 = 'UklGRg==') => {
          this.result = 'data:audio/wav;base64,' + b64;
          if (typeof this.onload === 'function') this.onload();
        },
        reject: (err = new Error('Disk read failed')) => {
          this.error = err;
          if (typeof this.onerror === 'function') this.onerror();
        },
      };
      pendingFileReads.push(rec);
      if (!opts.deferFileReader) {
        Promise.resolve().then(() => rec.resolve());
      }
    }
  }

  const sandbox = {
    window: {
      AilaI18n: i18n,
      AilaAuth: { apiFetch },
      addEventListener() {},
      URL: fakeUrlApi,
      CSS: { escape: (v) => String(v) },
    },
    document: documentObj,
    AbortController,
    FileReader: FakeFileReader,
    Image: class FakeImage {
      set src(v) { this._src = v; }
      get src() { return this._src || ''; }
    },
    FormData: class FakeFormData {
      constructor() { this.entries = []; }
      append(k, v, name) { this.entries.push([k, v, name]); }
    },
    File: class FakeFile {
      constructor(parts, name, init = {}) {
        this.parts = parts;
        this.name = name;
        this.type = init.type || '';
      }
    },
    Blob: class FakeBlob {
      constructor(parts, init = {}) {
        this.parts = parts;
        this.type = init.type || '';
      }
    },
    URL: fakeUrlApi,
    performance: { now: () => 1000 },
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
    Error,
  };

  const extrasCode = fs.readFileSync(extrasPath, 'utf8');
  vm.runInNewContext(extrasCode, sandbox, { filename: extrasPath });
  const extras = sandbox.window.AilaExtras;
  extras.init({
    getConfigData: () => null,
    showConfigBanner() {},
    showToast() {},
    getLastHealth: () => ({ status: 'ok' }),
  });
  extras.onHealthUpdate({
    modalities: { asr: true, align: true, tts: true, yolo: true },
    tts_backend: 'qwen3_tts',
  });

  return {
    extras,
    i18n,
    sandbox,
    pendingFetches,
    pendingFileReads,
    createdUrls,
    revokedUrls,
    liveUrls,
    audioPauseCalls,
    $: (id) => documentObj.getElementById(id),
    clickTab(tab) {
      documentObj.getElementById('media-tab-' + tab).dispatchEvent({ type: 'click' });
    },
    makeFile(name, type = 'audio/wav') {
      return new sandbox.File(['data'], name, { type });
    },
  };
}

async function testCrossTabDraftPreservationAcrossAsyncCompletions() {
  const h = createHarness();
  const { extras, $, pendingFetches } = h;

  // 1. Start ASR, switch to TTS and type an unsaved draft -> ASR completes without erasing TTS draft
  extras.openMediaTab('asr');
  const asrInput = $('media-asr-file');
  asrInput.files = [h.makeFile('speech.wav')];
  asrInput.dispatchEvent({ type: 'change' });
  $('media-asr-run').dispatchEvent({ type: 'click' });
  assert.equal(pendingFetches.length, 1);

  h.clickTab('tts');
  $('media-tts-text').value = 'Unsaved TTS draft during ASR';
  $('media-tts-voice').value = 'custom_voice';

  pendingFetches.shift().resolve({
    ok: true,
    json: async () => ({ text: 'hello from asr', language: 'English', duration_ms: 42 }),
  });
  await flushMicrotasks();

  assert.equal($('media-tts-text').value, 'Unsaved TTS draft during ASR', 'ASR completion must preserve active TTS draft');
  assert.equal($('media-tts-voice').value, 'custom_voice', 'ASR completion must preserve active TTS voice input');

  // 2. Start Align, switch to ASR and edit prompt -> Align completes without erasing ASR draft
  h.clickTab('align');
  const alignInput = $('media-align-file');
  alignInput.files = [h.makeFile('align.wav')];
  alignInput.dispatchEvent({ type: 'change' });
  $('media-align-text').value = 'hello world';
  $('media-align-run').dispatchEvent({ type: 'click' });
  assert.equal(pendingFetches.length, 1);

  h.clickTab('asr');
  $('media-asr-prompt').value = 'Unsaved ASR prompt during Align';

  pendingFetches.shift().resolve({
    ok: true,
    json: async () => ({ items: [{ text: 'hello', start_ms: 0, end_ms: 200 }], language: 'English', duration_ms: 15 }),
  });
  await flushMicrotasks();

  assert.equal($('media-asr-prompt').value, 'Unsaved ASR prompt during Align', 'Align completion must preserve active ASR prompt');

  // 3. Start TTS, edit TTS text while in flight -> TTS completes without reverting new text
  h.clickTab('tts');
  $('media-tts-run').dispatchEvent({ type: 'click' });
  assert.equal(pendingFetches.length, 1);
  $('media-tts-text').value = 'Next sentence typed while TTS is running';

  pendingFetches.shift().resolve({
    ok: true,
    blob: async () => new h.sandbox.Blob(['wav-bytes'], { type: 'audio/wav' }),
  });
  await flushMicrotasks();

  assert.equal($('media-tts-text').value, 'Next sentence typed while TTS is running', 'TTS completion must preserve in-flight edits');

  // 4. Start YOLO, switch to Align and edit transcript -> YOLO completes without erasing Align draft
  h.clickTab('yolo');
  const yoloInput = $('media-yolo-file');
  yoloInput.files = [h.makeFile('cat.png', 'image/png')];
  yoloInput.dispatchEvent({ type: 'change' });
  $('media-yolo-run').dispatchEvent({ type: 'click' });
  assert.equal(pendingFetches.length, 1);

  h.clickTab('align');
  $('media-align-text').value = 'Unsaved Align transcript during YOLO';

  pendingFetches.shift().resolve({
    ok: true,
    json: async () => ({ detections: [{ class_id: 0, class_name: 'cat', confidence: 0.9, x1: 1, y1: 2, x2: 30, y2: 40 }], duration_ms: 11 }),
  });
  await flushMicrotasks();

  assert.equal($('media-align-text').value, 'Unsaved Align transcript during YOLO', 'YOLO completion must preserve active Align draft');

  // 5. Preset chips must still update state (default preserveInputs = false remains intact)
  h.clickTab('tts');
  const vivianChip = $('media-lab-body').querySelector('[data-tts-voice="vivian"]');
  assert.ok(vivianChip, 'Expected vivian preset chip');
  vivianChip.dispatchEvent({ type: 'click' });
  assert.equal($('media-tts-voice').value, 'vivian', 'Preset chip must update ttsVoice instead of being overwritten by stale DOM value');
}

async function testAlignStaleResponseRejectedOnFileSwitchAndAsrTransfer() {
  // Part A: File switch aborts in-flight align request (both AbortError and late JSON response ignored)
  const h = createHarness({ rejectOnAbort: true });
  const { extras, $, pendingFetches } = h;

  extras.openMediaTab('align');
  $('media-align-file').files = [h.makeFile('first.wav')];
  $('media-align-file').dispatchEvent({ type: 'change' });
  $('media-align-text').value = 'first transcript';
  $('media-align-run').dispatchEvent({ type: 'click' });

  assert.equal(pendingFetches.length, 1);
  const req1 = pendingFetches[0];
  assert.ok(req1.signal, 'runAlignLab must pass AbortSignal to doFetch');
  assert.equal(req1.signal.aborted, false);
  assert.equal($('media-align-run').disabled, true);

  // Switch file while req1 is in flight -> req1 aborted, busy cleared, no error banner
  $('media-align-file').files = [h.makeFile('second.wav')];
  $('media-align-file').dispatchEvent({ type: 'change' });
  await flushMicrotasks();

  assert.equal(req1.signal.aborted, true, 'Switching align file must abort in-flight request');
  assert.equal($('media-align-run').disabled, false, 'Switching align file must clear alignBusy');
  assert.equal($('media-lab-body').querySelector('.config-banner.err'), null, 'AbortError from file switch must not show error banner');
  assert.equal($('media-lab-body').querySelector('.align-chip'), null, 'No stale alignment chips may render');

  // Part B: Even if a fetch ignores AbortSignal and resolves late with stale data, sequence guard drops it
  const h2 = createHarness({ rejectOnAbort: false });
  h2.extras.openMediaTab('align');
  h2.$('media-align-file').files = [h2.makeFile('old.wav')];
  h2.$('media-align-file').dispatchEvent({ type: 'change' });
  h2.$('media-align-text').value = 'old words';
  h2.$('media-align-run').dispatchEvent({ type: 'click' });
  assert.equal(h2.pendingFetches.length, 1);
  const staleAlignReq = h2.pendingFetches.shift();

  h2.$('media-align-file').files = [h2.makeFile('new.wav')];
  h2.$('media-align-file').dispatchEvent({ type: 'change' });

  staleAlignReq.resolve({
    ok: true,
    json: async () => ({ items: [{ text: 'STALE_WORD', start_ms: 0, end_ms: 100 }], language: 'English', duration_ms: 9 }),
  });
  await flushMicrotasks();

  assert.equal(h2.$('media-lab-body').querySelector('.align-chip'), null, 'Late stale align response must be dropped');

  // Part C: #media-asr-to-align cancels in-flight align request
  h2.$('media-align-run').dispatchEvent({ type: 'click' });
  assert.equal(h2.pendingFetches.length, 1);
  const alignBeforeTransfer = h2.pendingFetches.shift();
  assert.equal(alignBeforeTransfer.signal.aborted, false);

  h2.clickTab('asr');
  h2.$('media-asr-file').files = [h2.makeFile('from_asr.wav')];
  h2.$('media-asr-file').dispatchEvent({ type: 'change' });
  h2.$('media-asr-run').dispatchEvent({ type: 'click' });
  h2.pendingFetches.shift().resolve({
    ok: true,
    json: async () => ({ text: 'fresh from asr', language: 'English', duration_ms: 20 }),
  });
  await flushMicrotasks();

  const sendBtn = h2.$('media-asr-to-align');
  assert.ok(sendBtn, 'Expected #media-asr-to-align button');
  sendBtn.dispatchEvent({ type: 'click' });

  assert.equal(alignBeforeTransfer.signal.aborted, true, '#media-asr-to-align must abort in-flight align request');
  assert.equal(h2.$('media-align-run').disabled, false, '#media-asr-to-align must clear alignBusy');
  assert.equal(h2.$('media-align-text').value, 'fresh from asr');

  alignBeforeTransfer.resolve({
    ok: true,
    json: async () => ({ items: [{ text: 'STALE_BEFORE_TRANSFER', start_ms: 0, end_ms: 50 }], language: 'English', duration_ms: 5 }),
  });
  await flushMicrotasks();
  assert.equal(h2.$('media-lab-body').querySelector('.align-chip'), null, 'Stale pre-transfer align response must not overwrite new tab state');
}

async function testYoloStaleResponseRejectedOnFileSwitch() {
  const h = createHarness({ rejectOnAbort: false });
  const { extras, $, pendingFetches } = h;

  extras.openMediaTab('yolo');
  $('media-yolo-file').files = [h.makeFile('dog.png', 'image/png')];
  $('media-yolo-file').dispatchEvent({ type: 'change' });
  $('media-yolo-run').dispatchEvent({ type: 'click' });

  assert.equal(pendingFetches.length, 1);
  const req1 = pendingFetches.shift();
  assert.ok(req1.signal, 'runYoloLab must pass AbortSignal to doFetch');
  assert.equal($('media-yolo-run').disabled, true);

  // Switch preview file while req1 is in flight
  $('media-yolo-file').files = [h.makeFile('car.png', 'image/png')];
  $('media-yolo-file').dispatchEvent({ type: 'change' });
  assert.equal(req1.signal.aborted, true, 'Switching YOLO file must abort in-flight request');
  assert.equal($('media-yolo-run').disabled, false, 'Switching YOLO file must clear yoloBusy');

  // Start req2 for car.png, then resolve stale req1 first
  $('media-yolo-run').dispatchEvent({ type: 'click' });
  assert.equal(pendingFetches.length, 1);
  const req2 = pendingFetches.shift();

  req1.resolve({
    ok: true,
    json: async () => ({ detections: [{ class_id: 1, class_name: 'stale_dog', confidence: 0.99, x1: 0, y1: 0, x2: 10, y2: 10 }], duration_ms: 5 }),
  });
  await flushMicrotasks();

  assert.equal($('media-yolo-run').disabled, true, 'Stale req1 must not clear yoloBusy for req2');
  assert.ok(!$('media-lab-body').innerHTML.includes('stale_dog'), 'Stale YOLO detections must be dropped');

  // Resolve req2 -> car detections render cleanly
  req2.resolve({
    ok: true,
    json: async () => ({ detections: [{ class_id: 2, class_name: 'fresh_car', confidence: 0.88, x1: 5, y1: 5, x2: 50, y2: 50 }], duration_ms: 12 }),
  });
  await flushMicrotasks();

  assert.equal($('media-yolo-run').disabled, false);
  assert.ok($('media-lab-body').innerHTML.includes('fresh_car'), 'Fresh YOLO detections must render');
  assert.ok(!$('media-lab-body').innerHTML.includes('stale_dog'));

  // Also verify AbortError on file switch produces no error banner
  const hAbort = createHarness({ rejectOnAbort: true });
  hAbort.extras.openMediaTab('yolo');
  hAbort.$('media-yolo-file').files = [hAbort.makeFile('a.png', 'image/png')];
  hAbort.$('media-yolo-file').dispatchEvent({ type: 'change' });
  hAbort.$('media-yolo-run').dispatchEvent({ type: 'click' });
  hAbort.$('media-yolo-file').files = [hAbort.makeFile('b.png', 'image/png')];
  hAbort.$('media-yolo-file').dispatchEvent({ type: 'change' });
  await flushMicrotasks();
  assert.equal(hAbort.$('media-lab-body').querySelector('.config-banner.err'), null, 'YOLO AbortError must be handled silently');
}

async function testTtsSerializationErrorHandlingAndBlobRevocation() {
  const h = createHarness({ deferFileReader: true });
  const { extras, $, pendingFetches, pendingFileReads, revokedUrls } = h;

  extras.openMediaTab('tts');
  $('media-tts-text').value = 'Clone this voice';
  $('media-tts-ref-file').files = [h.makeFile('ref.wav')];
  $('media-tts-ref-file').dispatchEvent({ type: 'change' });
  const refUrl = h.createdUrls[0].url;

  // Trigger runTtsLab twice rapidly before FileReader completes
  $('media-tts-run').dispatchEvent({ type: 'click' });
  assert.equal($('media-tts-run').disabled, true, 'TTS button must disable immediately before FileReader resolves');
  assert.equal(pendingFileReads.length, 1, 'First click starts 1 FileReader');

  $('media-tts-run').dispatchEvent({ type: 'click' });
  assert.equal(pendingFileReads.length, 1, 'Second concurrent click must be ignored while ttsBusy is true');
  assert.equal(pendingFetches.length, 0, 'Fetch must not start before FileReader resolves');

  // Resolve FileReader -> single /v1/audio/speech request
  pendingFileReads.shift().resolve('QUJD');
  await flushMicrotasks();
  assert.equal(pendingFetches.length, 1, 'Expected exactly 1 /v1/audio/speech request');

  pendingFetches.shift().resolve({
    ok: true,
    blob: async () => new h.sandbox.Blob(['audio1'], { type: 'audio/wav' }),
  });
  await flushMicrotasks();

  assert.equal($('media-tts-run').disabled, false);
  const firstOutAudio = $('media-lab-body').querySelectorAll('audio')
    .find((a) => !a.hasAttribute('data-tts-ref-audio'));
  const firstOutUrl = firstOutAudio ? firstOutAudio.getAttribute('src') : null;
  assert.ok(firstOutUrl, 'First TTS output audio URL must exist');

  // Second TTS run revokes firstOutUrl and replaces it cleanly
  $('media-tts-run').dispatchEvent({ type: 'click' });
  assert.ok(revokedUrls.includes(firstOutUrl), 'Prior TTS blob URL must be revoked on next synthesis');
  pendingFileReads.shift().resolve('REVG');
  await flushMicrotasks();
  pendingFetches.shift().resolve({
    ok: true,
    blob: async () => new h.sandbox.Blob(['audio2'], { type: 'audio/wav' }),
  });
  await flushMicrotasks();

  const secondOutUrl = $('media-lab-body').querySelectorAll('audio')
    .find((a) => !a.hasAttribute('data-tts-ref-audio'))
    .getAttribute('src');
  assert.notEqual(secondOutUrl, firstOutUrl);
  assert.deepEqual(Array.from(h.liveUrls).sort(), [refUrl, secondOutUrl].sort(), 'Only active ref URL and latest TTS output URL may remain live');

  // FileReader failure must be caught cleanly (no unhandled rejection, ttsBusy cleared, error banner shown)
  let unhandled = null;
  const onUnhandled = (reason) => { unhandled = reason; };
  process.once('unhandledRejection', onUnhandled);

  $('media-tts-run').dispatchEvent({ type: 'click' });
  assert.equal($('media-tts-run').disabled, true);
  pendingFileReads.shift().reject(new Error('unreadable reference audio'));
  await flushMicrotasks();
  process.removeListener('unhandledRejection', onUnhandled);

  assert.equal(unhandled, null, 'FileReader failure must not cause an unhandled rejection');
  assert.equal($('media-tts-run').disabled, false, 'ttsBusy must clear after FileReader error');
  assert.ok($('media-lab-body').querySelector('.config-banner.err'), 'FileReader error must surface in TTS error banner');
}

async function testTtsFormatSeparation() {
  const h = createHarness();
  const { extras, $, pendingFetches } = h;

  extras.openMediaTab('tts');
  $('media-tts-text').value = 'Format separation test';
  $('media-tts-format').value = 'wav';

  // Start wav synthesis, then switch pending dropdown to pcm while in flight
  $('media-tts-run').dispatchEvent({ type: 'click' });
  assert.equal(pendingFetches.length, 1);
  $('media-tts-format').value = 'pcm';

  pendingFetches.shift().resolve({
    ok: true,
    blob: async () => new h.sandbox.Blob(['wav-data'], { type: 'audio/wav' }),
  });
  await flushMicrotasks();

  assert.equal($('media-tts-format').value, 'pcm', 'Pending format selector must remain pcm');
  const dlLink = $('media-lab-body').querySelector('a[download]');
  assert.ok(dlLink, 'Download link must exist');
  assert.equal(dlLink.getAttribute('download'), 'aila_tts.wav', 'Rendered download filename must reflect output format (wav)');
  const outAudio = $('media-lab-body').querySelector('audio');
  assert.ok(outAudio, 'WAV audio player must remain visible when pending dropdown is switched to pcm');

  // Re-rendering via language change must still keep dropdown at pcm and output at wav
  h.i18n.setLang('zh');
  extras.onLangChange();
  assert.equal($('media-tts-format').value, 'pcm');
  assert.equal($('media-lab-body').querySelector('a[download]').getAttribute('download'), 'aila_tts.wav');
  assert.ok($('media-lab-body').querySelector('audio'), 'WAV player must survive re-render while dropdown is pcm');
}

async function testOpenMediaModalClosePausesAllAudio() {
  const h = createHarness();
  const { extras, $, pendingFetches, audioPauseCalls } = h;

  // 1. TTS tab with both reference audio and output audio
  extras.openMediaTab('tts');
  $('media-tts-text').value = 'Pause me on close';
  $('media-tts-ref-file').files = [h.makeFile('ref.wav')];
  $('media-tts-ref-file').dispatchEvent({ type: 'change' });
  $('media-tts-run').dispatchEvent({ type: 'click' });
  await flushMicrotasks();
  pendingFetches.shift().resolve({
    ok: true,
    blob: async () => new h.sandbox.Blob(['wav-data'], { type: 'audio/wav' }),
  });
  await flushMicrotasks();

  const ttsAudios = $('media-modal').querySelectorAll('audio');
  assert.equal(ttsAudios.length, 2, 'Expected both TTS ref audio and TTS output audio');

  extras.openMediaModal(false);
  assert.equal(audioPauseCalls.length, 2, 'openMediaModal(false) must pause every <audio> inside #media-modal');
  assert.equal(ttsAudios.every((a) => a.paused && a.pauseCount === 1), true);

  // 2. Align tab with #align-audio-player
  audioPauseCalls.length = 0;
  extras.openMediaTab('align');
  $('media-align-file').files = [h.makeFile('align.wav')];
  $('media-align-file').dispatchEvent({ type: 'change' });
  const alignPlayer = $('align-audio-player');
  assert.ok(alignPlayer, 'Expected #align-audio-player');

  extras.openMediaModal(false);
  assert.equal(audioPauseCalls.length, 1, 'openMediaModal(false) must pause #align-audio-player');
  assert.equal(alignPlayer.paused, true);

  // 3. Minimal DOM stub without audio.pause must not throw
  const hStub = createHarness({ omitAudioPause: true });
  hStub.extras.openMediaTab('align');
  hStub.$('media-align-file').files = [hStub.makeFile('stub.wav')];
  hStub.$('media-align-file').dispatchEvent({ type: 'change' });
  assert.doesNotThrow(() => hStub.extras.openMediaModal(false));
}

async function main() {
  await testCrossTabDraftPreservationAcrossAsyncCompletions();
  await testAlignStaleResponseRejectedOnFileSwitchAndAsrTransfer();
  await testYoloStaleResponseRejectedOnFileSwitch();
  await testTtsSerializationErrorHandlingAndBlobRevocation();
  await testTtsFormatSeparation();
  await testOpenMediaModalClosePausesAllAudio();
  console.log('webui_media_lab_lifecycle_test: ALL PASSED (6 cases)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
