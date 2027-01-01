#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const appPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');
const indexHtmlPath = path.join(repoRoot, 'src', 'server', 'webui', 'index.html');
const i18nPath = path.join(repoRoot, 'src', 'server', 'webui', 'i18n.js');

function extractFunctionSource(source, fnName) {
  const asyncMarker = `async function ${fnName}(`;
  const syncMarker = `function ${fnName}(`;
  let start = source.indexOf(asyncMarker);
  if (start === -1) start = source.indexOf(syncMarker);
  assert.notEqual(start, -1, `Could not find ${fnName}`);
  const parenStart = source.indexOf('(', start);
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
    if (ch === '/' && next === '/' && source[i - 1] !== '\\') { inLineComment = true; i++; continue; }
    if (ch === '/' && next === '*' && source[i - 1] !== '\\') { inBlockComment = true; i++; continue; }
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

function createClassList(initial = []) {
  const set = new Set(initial);
  return {
    add(...cls) { cls.forEach((c) => set.add(c)); },
    remove(...cls) { cls.forEach((c) => set.delete(c)); },
    contains(c) { return set.has(c); },
    toggle(c, force) {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) set.add(c); else set.delete(c);
      return Boolean(force);
    },
  };
}

function createFakeElement(id = '', initialClasses = []) {
  const attrs = new Map();
  const el = {
    id,
    classList: createClassList(initialClasses),
    src: '',
    alt: '',
    isConnected: true,
    focused: false,
    focus() { this.focused = true; },
    setAttribute(k, v) {
      attrs.set(k, String(v));
      if (k === 'src') this.src = String(v);
      if (k === 'alt') this.alt = String(v);
    },
    getAttribute(k) {
      if (attrs.has(k)) return attrs.get(k);
      if (k === 'src') return this.src || null;
      if (k === 'alt') return this.alt || null;
      return null;
    },
    removeAttribute(k) {
      attrs.delete(k);
      if (k === 'src') this.src = '';
      if (k === 'alt') this.alt = '';
    },
    closest() { return null; },
    querySelector() { return null; },
  };
  return el;
}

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

function createHarness({
  imageBehavior = () => ({ ok: true, width: 64, height: 64 }),
  mediaOnly = false,
  modalsVisible = false,
} = {}) {
  const appSource = fs.readFileSync(appPath, 'utf8');
  const i18n = loadI18n('en');
  const toasts = [];
  let renderPendingCalls = 0;

  const modalEl = createFakeElement('image-preview-modal', ['modal', 'hidden']);
  const imgEl = createFakeElement('image-preview-img', ['image-preview-img']);
  const closeBtnEl = createFakeElement('image-preview-close-btn', ['btn']);
  const elements = {
    'image-preview-modal': modalEl,
    'image-preview-img': imgEl,
    'image-preview-close-btn': closeBtnEl,
  };

  let visibleModalOverride = modalsVisible;

  const state = {
    modalities: { llm: true, vision: true, asr: false, align: false, tts: false, yolo: false },
    workspace: 'chat',
    viewMode: 'single',
    pendingImages: [],
    editIndex: null,
    imagePreviewReturnFocus: null,
  };

  class FakeFileReader {
    readAsDataURL(file) {
      queueMicrotask(() => {
        if (file && file._readerError) {
          if (this.onerror) this.onerror(new Error('read failed'));
          return;
        }
        this.result = file && file._dataUrl !== undefined ? file._dataUrl : 'data:image/png;base64,AAAA';
        if (this.onload) this.onload();
      });
    }
  }

  class FakeImage {
    set src(val) {
      this._src = val;
      const spec = imageBehavior(val);
      queueMicrotask(() => {
        if (!spec || !spec.ok) {
          if (this.onerror) this.onerror(new Error('decode failed'));
          return;
        }
        this.naturalWidth = spec.width;
        this.naturalHeight = spec.height;
        this.width = spec.width;
        this.height = spec.height;
        if (this.onload) this.onload();
      });
    }
    get src() { return this._src || ''; }
  }

  const document = {
    body: { id: 'body' },
    activeElement: null,
    getElementById: (id) => elements[id] || null,
    querySelector(sel) {
      if (sel === '.modal:not(.hidden)') {
        if (visibleModalOverride) return { id: 'other-modal' };
        if (!modalEl.classList.contains('hidden')) return modalEl;
        return null;
      }
      return null;
    },
    createElement(tag) {
      if (tag === 'canvas') {
        return {
          width: 0,
          height: 0,
          getContext: () => ({ drawImage() {} }),
          toDataURL: () => 'data:image/jpeg;base64,RESIZED',
        };
      }
      return createFakeElement(tag);
    },
  };

  const sandbox = {
    $: (id) => elements[id] || null,
    t: (k, vars) => i18n.t(k, vars),
    state,
    document,
    FileReader: FakeFileReader,
    Image: FakeImage,
    isMediaOnlyMode: () => mediaOnly,
    getMaxVisionImages: () => 8,
    getActiveSession: () => ({ id: 's1', messages: [] }),
    countHistoryImages: () => 0,
    renderPendingImages: () => { renderPendingCalls++; },
    showToast: (msg, kind, ms) => { toasts.push({ msg, kind, ms }); },
    Promise,
    Error,
    Array,
    String,
    Math,
    Number,
    Boolean,
  };

  const fns = [
    extractFunctionSource(appSource, 'readImageFileAsDataUrl'),
    extractFunctionSource(appSource, 'addPendingImageFiles'),
    extractFunctionSource(appSource, 'openImagePreviewModal'),
    extractFunctionSource(appSource, 'openImagePreviewFromTarget'),
    extractFunctionSource(appSource, 'canAcceptSingleChatImagePaste'),
  ].join('\n\n');

  vm.runInNewContext(
    `${fns}\nthis.__exports = { readImageFileAsDataUrl, addPendingImageFiles, openImagePreviewModal, openImagePreviewFromTarget, canAcceptSingleChatImagePaste };`,
    sandbox,
    { filename: 'app-vision-subset.js' }
  );

  return {
    ...sandbox.__exports,
    state,
    toasts,
    modalEl,
    imgEl,
    closeBtnEl,
    getRenderPendingCalls: () => renderPendingCalls,
    setVisibleModalOverride: (v) => { visibleModalOverride = v; },
    i18n,
  };
}

function testStaticMarkupAndI18nParity() {
  const html = fs.readFileSync(indexHtmlPath, 'utf8');
  assert.match(html, /id="image-preview-modal"[^>]*class="modal hidden"/);
  assert.match(html, /id="image-preview-modal"[^>]*role="dialog"/);
  assert.match(html, /id="image-preview-modal"[^>]*aria-modal="true"/);
  assert.match(html, /id="image-preview-modal"[^>]*aria-labelledby="image-preview-modal-title"/);
  assert.match(html, /id="image-preview-img"/);
  assert.match(html, /id="image-preview-close-btn"/);

  const appSource = fs.readFileSync(appPath, 'utf8');
  assert.doesNotMatch(appSource, /window\.open\s*\(\s*thumb\.src/, 'Thumbnail click must not call window.open');
  assert.match(appSource, /id:\s*'image-preview-modal'/, 'Escape handler must register image-preview-modal');

  const en = loadI18n('en');
  const zh = loadI18n('zh');
  for (const key of ['imagePreviewTitle', 'imagePreviewOpenLabel', 'imagePreviewAlt', 'vlBadImageErr']) {
    assert.notEqual(en.t(key), key, `Missing EN i18n key: ${key}`);
    assert.notEqual(zh.t(key), key, `Missing ZH i18n key: ${key}`);
  }
}

async function testDecodeValidationAndMixedBatch() {
  const validUrl = 'data:image/png;base64,VALID';
  const corruptUrl = 'data:image/png;base64,CORRUPT';
  const zeroDimUrl = 'data:image/png;base64,ZERODIM';

  const h = createHarness({
    imageBehavior(url) {
      if (url === corruptUrl) return { ok: false };
      if (url === zeroDimUrl) return { ok: true, width: 0, height: 0 };
      return { ok: true, width: 120, height: 80 };
    },
  });

  await assert.rejects(
    () => h.readImageFileAsDataUrl({ type: 'image/png', size: 16, name: 'bad.png', _dataUrl: corruptUrl }),
    /Could not read image file/
  );
  await assert.rejects(
    () => h.readImageFileAsDataUrl({ type: 'image/png', size: 16, name: 'zero.png', _dataUrl: zeroDimUrl }),
    /Could not read image file/
  );

  // Corrupt-only upload shows error toast and adds no pending chips
  await h.addPendingImageFiles([{ type: 'image/png', size: 16, name: 'bad.png', _dataUrl: corruptUrl }]);
  assert.equal(h.state.pendingImages.length, 0);
  assert.equal(h.getRenderPendingCalls(), 0);
  assert.equal(h.toasts.length, 1);
  assert.equal(h.toasts[0].kind, 'err');
  assert.equal(h.toasts[0].msg, h.i18n.t('vlBadImageErr'));

  // Mixed batch: corrupt file rejected, valid sibling still attaches
  h.toasts.length = 0;
  await h.addPendingImageFiles([
    { type: 'image/png', size: 16, name: 'bad.png', _dataUrl: corruptUrl },
    { type: 'image/png', size: 64, name: 'good.png', _dataUrl: validUrl },
  ]);
  assert.equal(h.state.pendingImages.length, 1);
  assert.equal(h.state.pendingImages[0].name, 'good.png');
  assert.equal(h.state.pendingImages[0].dataUrl, validUrl);
  assert.equal(h.getRenderPendingCalls(), 1);
  assert.equal(h.toasts.some((item) => item.kind === 'err'), true);
  assert.equal(h.toasts.some((item) => item.kind === 'ok'), true);
}

function testImagePreviewModalOpenCloseAndFocus() {
  const h = createHarness();
  const triggerBtn = createFakeElement('thumb-btn');
  const dataUrl = 'data:image/png;base64,VALIDIMG';

  // Rejects non-data:image/ sources
  assert.equal(h.openImagePreviewModal(true, { src: 'https://example.com/a.png', triggerEl: triggerBtn }), false);
  assert.equal(h.modalEl.classList.contains('hidden'), true);

  // Opens for data:image/ sources and focuses close button
  assert.equal(h.openImagePreviewModal(true, { src: dataUrl, alt: 'sample', triggerEl: triggerBtn }), true);
  assert.equal(h.modalEl.classList.contains('hidden'), false);
  assert.equal(h.imgEl.src, dataUrl);
  assert.equal(h.imgEl.alt, 'sample');
  assert.equal(h.closeBtnEl.focused, true);

  // Close hides modal, clears image src, and restores focus to trigger
  assert.equal(h.openImagePreviewModal(false), true);
  assert.equal(h.modalEl.classList.contains('hidden'), true);
  assert.equal(h.imgEl.src, '');
  assert.equal(h.imgEl.alt, '');
  assert.equal(triggerBtn.focused, true);
}

function testScopedPasteGuard() {
  const h = createHarness();
  assert.equal(h.canAcceptSingleChatImagePaste(), true);

  // Blocked in Concurrent Arena (grid view)
  h.state.viewMode = 'grid';
  assert.equal(h.canAcceptSingleChatImagePaste(), false);
  h.state.viewMode = 'single';

  // Blocked in Monitor workspace
  h.state.workspace = 'monitor';
  assert.equal(h.canAcceptSingleChatImagePaste(), false);
  h.state.workspace = 'chat';

  // Blocked when image-preview-modal is visible
  h.openImagePreviewModal(true, { src: 'data:image/png;base64,AAA' });
  assert.equal(h.canAcceptSingleChatImagePaste(), false);
  h.openImagePreviewModal(false);
  assert.equal(h.canAcceptSingleChatImagePaste(), true);

  // Blocked when any other modal is visible
  h.setVisibleModalOverride(true);
  assert.equal(h.canAcceptSingleChatImagePaste(), false);
  h.setVisibleModalOverride(false);

  // Blocked when vision modality is disabled
  h.state.modalities.vision = false;
  assert.equal(h.canAcceptSingleChatImagePaste(), false);
}

async function main() {
  testStaticMarkupAndI18nParity();
  await testDecodeValidationAndMixedBatch();
  testImagePreviewModalOpenCloseAndFocus();
  testScopedPasteGuard();
  console.log('All webui vision image tests passed.');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
