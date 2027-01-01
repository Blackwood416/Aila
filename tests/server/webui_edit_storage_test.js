#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const appPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');
const i18nPath = path.join(repoRoot, 'src', 'server', 'webui', 'i18n.js');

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
  const listeners = new Map();
  const children = new Map();
  return {
    id,
    classList: createClassList(initialClasses),
    textContent: '',
    innerHTML: '',
    value: '',
    checked: false,
    disabled: false,
    scrollHeight: 40,
    dataset: {},
    style: {},
    focused: false,
    focus() { this.focused = true; },
    getClientRects() { return [{}]; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      for (const fn of (listeners.get(ev.type) || [])) fn(ev);
    },
    setChild(selector, el) { children.set(selector, el); },
    querySelector(selector) { return children.get(selector) || null; },
    querySelectorAll(selector) {
      const hit = children.get(selector);
      return Array.isArray(hit) ? hit : (hit ? [hit] : []);
    },
    closest() { return null; },
    getAttribute() { return ''; },
    setAttribute() {},
  };
}

function extractFunctionSource(source, fnName) {
  const asyncMarker = `async function ${fnName}(`;
  const syncMarker = `function ${fnName}(`;
  let start = source.indexOf(asyncMarker);
  if (start === -1) start = source.indexOf(syncMarker);
  assert.notEqual(start, -1, `Could not find ${fnName}`);
  const parenStart = source.indexOf('(', start);
  assert.notEqual(parenStart, -1, `Could not find opening paren for ${fnName}`);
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
  throw new Error(`Unbalanced braces for ${fnName}`);
}

function extractConstArrowSource(source, name) {
  const marker = `const ${name} = `;
  const start = source.indexOf(marker);
  assert.notEqual(start, -1, `Could not find ${marker}`);
  const braceStart = source.indexOf('{', start);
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
      if (depth === 0) return source.slice(start, i + 1) + ';';
    }
  }
  throw new Error(`Unbalanced braces for ${name}`);
}

function loadI18nT() {
  const code = fs.readFileSync(i18nPath, 'utf8');
  const sandbox = {
    window: {},
    document: { documentElement: { lang: 'en' }, title: '', querySelectorAll: () => [] },
    navigator: { language: 'en-US' },
    localStorage: { getItem: () => null, setItem: () => {} },
  };
  vm.runInNewContext(code, sandbox, { filename: i18nPath });
  return sandbox.window.AilaI18n.t;
}

function createAppHarness(opts = {}) {
  const source = fs.readFileSync(appPath, 'utf8');
  const t = loadI18nT();
  const storage = new Map();
  const storageWrites = [];
  const toasts = [];
  const sentCalls = [];
  let uidSeq = 1;
  let nowMs = 100000;

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) elements.set(id, createFakeElement(id));
    return elements.get(id);
  };
  // Pre-seed elements used by edit/storage paths
  getEl('edit-banner').classList.add('hidden');
  getEl('composer-images').classList.add('hidden');
  getEl('api-modal').classList.add('hidden');
  getEl('param-system').value = 'You are helpful';
  getEl('param-thinking').checked = true;
  getEl('param-reasoning-effort').value = 'medium';
  getEl('param-thinking-budget').value = '1024';
  getEl('param-max-tokens').value = '512';
  getEl('param-temperature').value = '0.7';
  getEl('param-top-p').value = '0.9';
  getEl('param-top-k').value = '40';
  getEl('param-rep-penalty').value = '1.05';

  // Concurrent panes 0..3
  const gridCount = opts.gridCount || 2;
  const panes = [];
  const syncedPanes = [];
  const gridEl = getEl('concurrent-grid');
  for (let i = 0; i < gridCount; i++) {
    const pane = createFakeElement('pane-' + i);
    const banner = createFakeElement('pane-' + i + '-banner', ['hidden']);
    const label = createFakeElement('pane-' + i + '-label');
    const cancel = createFakeElement('pane-' + i + '-cancel');
    banner.setChild('.pane-edit-label', label);
    banner.setChild('.pane-cancel-edit-btn', cancel);
    const input = createFakeElement('pane-' + i + '-input');
    pane.setChild('.pane-edit-banner', banner);
    pane.setChild('.pane-input', input);
    pane.dataset.paneIdx = String(i);
    gridEl.setChild('.concurrent-pane[data-pane-idx="' + i + '"]', pane);
    panes.push({ pane, banner, input });
  }
  gridEl.setChild('.concurrent-pane', panes.map((p) => p.pane));
  const pane0 = panes[0].pane;
  const pane0Banner = panes[0].banner;
  const pane0Input = panes[0].input;

  const maxBytes = opts.maxStorageBytes ?? Infinity;
  const localStorage = {
    getItem(k) { return storage.has(k) ? storage.get(k) : null; },
    setItem(k, v) {
      const str = String(v);
      storageWrites.push({ key: k, bytes: str.length });
      if (k === 'aila.sessions.v1' && str.length > maxBytes) {
        const err = new Error('QuotaExceededError');
        err.name = 'QuotaExceededError';
        throw err;
      }
      storage.set(k, str);
    },
  };

  const state = {
    sessions: [],
    activeId: null,
    settings: {
      systemPrompt: '',
      enableThinking: true,
      reasoningEffort: '',
      maxThinkingTokens: 0,
      maxTokens: 0,
      temperature: 0.7,
      topP: 0.9,
      topK: 40,
      repetitionPenalty: 1.0,
    },
    server: { maxVisionImages: 8 },
    activeStreams: new Map(),
    editIndex: null,
    paneEditIndex: new Map(),
    paneEditImages: new Map(),
    lastStorageWarnKey: '',
    lastStorageWarnAt: 0,
    viewMode: opts.viewMode || 'single',
    gridCount,
    paneSessionIds: [],
    modalities: { llm: true, vision: Boolean(opts.vision) },
    pendingImages: [],
  };

  const fnNames = [
    'notifyStorageWarning',
    'saveSettings',
    'saveUiState',
    'buildPrunedSessionsSnapshot',
    'saveSessions',
    'saveState',
    'isDefaultTitle',
    'createSession',
    'ensurePaneSessions',
    'renderConcurrentPaneBySession',
    'assignPaneSession',
    'clearConcurrentPaneSession',
    'readSettingsFromInputs',
    'resetSingleEditState',
    'clearPaneEditState',
    'clearAllPaneEdits',
    'setEditMode',
    'cancelEdit',
    'setPaneEditMode',
    'cancelPaneEdit',
    'autoResizeInput',
    'countHistoryImages',
    'checkVisionImageLimit',
    'sendMessage',
    'renderPendingImages',
    'cloneSessionMessages',
    'forkSession',
    'importSessionsFromFile',
    'deleteSessionById',
  ];

  const extracted = fnNames.map((n) => extractFunctionSource(source, n)).join('\n\n');
  const submitPaneSrc = extractConstArrowSource(source, 'submitPaneInput');

  const sandbox = {
    STORAGE_SESSIONS: 'aila.sessions.v1',
    STORAGE_ACTIVE: 'aila.activeSessionId.v1',
    STORAGE_SETTINGS: 'aila.settings.v1',
    STORAGE_VIEW: 'aila.viewMode.v1',
    STORAGE_GRID_COUNT: 'aila.gridCount.v1',
    state,
    localStorage,
    Date: { now: () => nowMs },
    window: { confirm: () => true },
    $: getEl,
    t,
    esc: (s) => String(s || ''),
    uid: () => 'sid-' + (uidSeq++),
    showToast: (msg, kind, ms) => toasts.push({ msg, kind, ms }),
    getActiveSession: () => state.sessions.find((s) => s.id === state.activeId) || null,
    getSessionById: (id) => state.sessions.find((s) => s.id === id) || null,
    ensureSession: () => state.sessions.find((s) => s.id === state.activeId) || state.sessions[0],
    isSessionStreaming: (id) => state.activeStreams.has(id),
    isMediaOnlyMode: () => false,
    getMaxVisionImages: () => state.server.maxVisionImages,
    clampSettings: () => {},
    syncReasoningEffortControl: () => {},
    syncDflash2TemperatureHint: () => {},
    updateModelUi: () => {},
    renderApiModal: () => {},
    renderSessions: () => {},
    renderSingleMessages: () => {},
    refreshPaneSelectOptions: () => {},
    renderConcurrentGrid: () => {},
    syncConcurrentPane: (paneIdx, syncOpts = {}) => {
      syncedPanes.push({ paneIdx, opts: { ...syncOpts } });
      const entry = panes[paneIdx];
      if (!entry) return;
      entry.pane.dataset.sessionId = state.paneSessionIds[paneIdx];
      if (syncOpts.clearInput) entry.input.value = '';
      entry.banner.classList.toggle('hidden', !state.paneEditIndex.has(paneIdx));
    },
    restoreFocusAfterDelete: () => {},
    revokeTtsForMessages: () => {},
    revokeTtsForSession: () => {},
    autoResizePaneInput: () => {},
    renderComposerState: () => {
      getEl('edit-banner').classList.toggle('hidden', state.editIndex === null);
    },
    renderAll: () => {
      getEl('edit-banner').classList.toggle('hidden', state.editIndex === null);
    },
    sendToSession: async (session, text, images) => {
      sentCalls.push({ sessionId: session.id, text, images: Array.isArray(images) ? images.slice() : [] });
      session.messages.push({ id: 'm-new', role: 'user', content: text, ...(images && images.length ? { images: images.slice() } : {}) });
    },
    setNow: (v) => { nowMs = v; },
  };

  vm.runInNewContext(
    extracted + '\n' + submitPaneSrc + '\nthis.__api = { ' + fnNames.join(', ') + ', submitPaneInput };',
    sandbox,
    { filename: 'app-harness.js' }
  );

  return {
    api: sandbox.__api,
    state,
    storage,
    storageWrites,
    toasts,
    sentCalls,
    getEl,
    pane0,
    pane0Banner,
    pane0Input,
    panes,
    syncedPanes,
    setNow: sandbox.setNow,
    source,
  };
}

async function testDeleteActiveSessionResetsEditState() {
  const h = createAppHarness({ vision: true });
  const imgA = 'data:image/png;base64,AAA';
  const sessionA = {
    id: 'A',
    title: 'Session A',
    updatedAt: 10,
    messages: [
      { id: 'a1', role: 'user', content: 'edit draft A', images: [imgA] },
      { id: 'a2', role: 'assistant', content: 'reply A' },
    ],
  };
  const sessionB = {
    id: 'B',
    title: 'Session B',
    updatedAt: 20,
    messages: [
      { id: 'b1', role: 'user', content: 'b1' },
      { id: 'b2', role: 'assistant', content: 'b2' },
      { id: 'b3', role: 'user', content: 'b3' },
      { id: 'b4', role: 'assistant', content: 'b4' },
    ],
  };
  h.state.sessions = [sessionA, sessionB];
  h.state.activeId = 'A';

  h.api.setEditMode(0);
  assert.equal(h.state.editIndex, 0);
  assert.equal(h.getEl('prompt-input').value, 'edit draft A');
  assert.equal(h.getEl('edit-banner').classList.contains('hidden'), false);
  assert.equal(h.state.pendingImages.length, 1);

  // Delete Session A while editing it
  h.api.deleteSessionById('A', { source: 'topbar' });
  assert.equal(h.state.activeId, 'B');
  assert.equal(h.state.editIndex, null, 'Deleting active edited session must clear editIndex');
  assert.equal(h.getEl('prompt-input').value, '', 'Deleting active edited session must clear edit draft');
  assert.equal(h.getEl('edit-banner').classList.contains('hidden'), true, 'Edit banner must hide');
  assert.equal(h.state.pendingImages.length, 0, 'Restored edit images must be cleared');

  // Sending a new prompt in Session B must NOT truncate Session B's 4 messages
  h.getEl('prompt-input').value = 'fresh prompt in B';
  await h.api.sendMessage();
  assert.equal(sessionB.messages.length, 5, 'Session B must keep all 4 existing messages plus the new one');
  assert.equal(sessionB.messages[0].content, 'b1');
  assert.equal(sessionB.messages[4].content, 'fresh prompt in B');
}

function testClearSessionsResetsEditDraftAndSourceCheck() {
  const h = createAppHarness({ vision: true });
  h.state.sessions = [{
    id: 'A',
    title: 'A',
    messages: [{ id: 'a1', role: 'user', content: 'stale draft', images: ['data:image/png;base64,BBB'] }],
  }];
  h.state.activeId = 'A';
  h.api.setEditMode(0);
  assert.equal(h.getEl('prompt-input').value, 'stale draft');

  // Emulate clear-sessions-btn sequence: resetSingleEditState + createSession(true)
  h.api.resetSingleEditState();
  h.state.sessions = [];
  h.api.createSession(true);
  assert.equal(h.state.editIndex, null);
  assert.equal(h.getEl('prompt-input').value, '');
  assert.equal(h.state.pendingImages.length, 0);

  // Verify real clear-sessions-btn handler in app.js calls resetSingleEditState()
  const clearIdx = h.source.indexOf("$('clear-sessions-btn').addEventListener('click'");
  assert.notEqual(clearIdx, -1);
  const clearBlock = h.source.slice(clearIdx, clearIdx + 400);
  assert.match(clearBlock, /resetSingleEditState\s*\(/, 'clear-sessions-btn handler must call resetSingleEditState()');
}

async function testEditModePreservesImagesSingleAndPane() {
  // Even before vision modality flag is hydrated, editing an existing multimodal message must keep images
  const h = createAppHarness({ vision: false });
  const img1 = 'data:image/png;base64,IMG1';
  const img2 = 'data:image/png;base64,IMG2';
  const session = {
    id: 'V1',
    title: 'Vision',
    messages: [
      { id: 'u1', role: 'user', content: 'old question', images: [img1, img2] },
      { id: 'a1', role: 'assistant', content: 'old answer' },
    ],
  };
  h.state.sessions = [session];
  h.state.activeId = 'V1';

  // Single-pane edit preserves images and renders chips
  h.api.setEditMode(0);
  assert.equal(h.state.pendingImages.length, 2);
  assert.equal(h.getEl('composer-images').classList.contains('hidden'), false);
  assert.match(h.getEl('composer-images').innerHTML, /composer-img-chip/);

  h.getEl('prompt-input').value = 'edited question';
  await h.api.sendMessage();
  assert.equal(h.sentCalls.length, 1);
  assert.deepEqual(h.sentCalls[0].images, [img1, img2]);
  assert.equal(h.state.pendingImages.length, 0);

  // Cancel edit clears restored images
  h.api.setEditMode(0);
  assert.equal(h.state.pendingImages.length, 2);
  h.api.cancelEdit();
  assert.equal(h.state.pendingImages.length, 0);
  assert.equal(h.getEl('prompt-input').value, '');

  // Concurrent pane edit preserves images on re-send
  h.api.setPaneEditMode(0, session, 0);
  assert.deepEqual(h.state.paneEditImages.get(0), [img1, img2]);
  h.pane0Input.value = 'pane edited question';
  h.api.submitPaneInput(h.pane0, 0, session);
  assert.equal(h.sentCalls.length, 2);
  assert.deepEqual(h.sentCalls[1].images, [img1, img2]);
  assert.equal(h.state.paneEditImages.has(0), false);
}

function testSettingsInputsDoNotSerializeSessions() {
  const h = createAppHarness({ vision: true });
  h.state.sessions = [{
    id: 'big',
    title: 'Big Vision Chat',
    messages: [{ id: 'm1', role: 'user', content: 'hi', images: ['data:image/png;base64,' + 'A'.repeat(200000)] }],
  }];
  h.state.activeId = 'big';

  h.api.readSettingsFromInputs();
  const sessionWrites = h.storageWrites.filter((w) => w.key === 'aila.sessions.v1');
  const settingsWrites = h.storageWrites.filter((w) => w.key === 'aila.settings.v1');
  assert.equal(sessionWrites.length, 0, 'readSettingsFromInputs must never serialize STORAGE_SESSIONS');
  assert.equal(settingsWrites.length, 1, 'readSettingsFromInputs must persist STORAGE_SETTINGS');
}

function testQuotaPruningPreservesNewestImagesAndNotifiesUser() {
  const imgPayload = 'data:image/png;base64,' + 'X'.repeat(400);
  // 3 sessions each with 1 image (~450B each). Total ~1600B.
  // Quota of 1100B fits 1 session with image + 2 sessions without images, or 2 with images depending on overhead.
  const h = createAppHarness({ maxStorageBytes: 1150, vision: true });
  const oldSession = {
    id: 'old',
    title: 'Old',
    updatedAt: 100,
    messages: [{ id: 'm1', role: 'user', content: 'old', images: [imgPayload] }],
  };
  const midSession = {
    id: 'mid',
    title: 'Mid',
    updatedAt: 200,
    messages: [{ id: 'm2', role: 'user', content: 'mid', images: [imgPayload] }],
  };
  const activeSession = {
    id: 'cur',
    title: 'Current',
    updatedAt: 150,
    messages: [{ id: 'm3', role: 'user', content: 'cur', images: [imgPayload] }],
  };
  h.state.sessions = [activeSession, midSession, oldSession];
  h.state.activeId = 'cur';

  const res = h.api.saveSessions();
  assert.equal(res.ok, true);
  assert.ok(res.strippedImages >= 1 && res.strippedImages < 3, `Expected partial pruning, got stripped=${res.strippedImages}`);
  assert.ok(res.keptImages >= 1, 'Active/newest session images must be preserved when quota allows');

  // In-memory sessions must NEVER be mutated
  assert.equal(oldSession.messages[0].images.length, 1, 'In-memory old session image must remain intact');
  assert.equal(activeSession.messages[0].images.length, 1, 'In-memory active session image must remain intact');

  // Stored JSON must keep active session's image and omit oldest non-active session's image first
  const stored = JSON.parse(h.storage.get('aila.sessions.v1'));
  const storedOld = stored.find((s) => s.id === 'old');
  const storedCur = stored.find((s) => s.id === 'cur');
  assert.equal(storedOld.messages[0].images, undefined, 'Oldest non-active session image should be pruned first');
  assert.deepEqual(storedCur.messages[0].images, [imgPayload], 'Active session image should be preserved');

  // User must be notified via toast
  assert.equal(h.toasts.length, 1, 'Quota pruning must display a warning toast');
  assert.equal(h.toasts[0].kind, 'warn');
  assert.match(h.toasts[0].msg, /omitted/i);
}

function testQuotaTotalFailureNotifiesUser() {
  const h = createAppHarness({ maxStorageBytes: 10, vision: true });
  h.state.sessions = [{ id: 's1', title: 'S1', messages: [{ id: 'm1', role: 'user', content: 'hello world' }] }];
  h.state.activeId = 's1';

  const res = h.api.saveSessions();
  assert.equal(res.ok, false);
  assert.equal(h.toasts.length, 1);
  assert.equal(h.toasts[0].kind, 'err');
}

async function testForkAndImportPreserveValidatedUserImages() {
  const h = createAppHarness({ vision: true });
  const img1 = 'data:image/png;base64,AAAA';
  const img2 = '  DATA:IMAGE/jpeg;base64,BBBB  ';
  const srcSession = {
    id: 'src-1',
    title: 'Vision Session',
    createdAt: 10,
    updatedAt: 20,
    messages: [
      {
        id: 'u1',
        role: 'user',
        content: 'describe both',
        images: [img1, img2, 'javascript:alert(1)', 'data:text/html;base64,QQ==', 'https://evil.example/x.png', 123, ''],
      },
      {
        id: 'a1',
        role: 'assistant',
        content: 'looks great',
        images: ['data:image/png;base64,SHOULD_BE_STRIPPED'],
      },
      {
        id: 'u2',
        role: 'user',
        content: 'bad images only',
        images: ['javascript:void(0)', 'data:application/pdf;base64,AA=='],
      },
    ],
  };
  h.state.sessions = [srcSession];
  h.state.activeId = 'src-1';

  // 1. Fork preserves only validated trimmed data:image/ entries on user messages
  const forked = h.api.forkSession(srcSession);
  assert.ok(forked, 'forkSession should return a new session');
  assert.deepEqual(Array.from(forked.messages[0].images), [img1, 'DATA:IMAGE/jpeg;base64,BBBB']);
  assert.equal(forked.messages[1].images, undefined, 'assistant images must be stripped');
  assert.equal(forked.messages[2].images, undefined, 'empty filtered image list must omit images field');

  // Mutating forked images must not mutate source session
  forked.messages[0].images.push('data:image/png;base64,MUTATED');
  assert.equal(srcSession.messages[0].images.length, 7);

  // 2. JSON backup import preserves validated user images and strips unsafe URIs
  const payload = JSON.stringify({
    sessions: [
      {
        id: 'imp-1',
        title: 'Imported Vision',
        createdAt: 30,
        updatedAt: 40,
        messages: [
          { role: 'user', content: 'from backup', images: [' ' + img1 + ' ', 'javascript:alert(2)'] },
          { role: 'assistant', content: 'reply', images: [img1] },
        ],
      },
    ],
  });
  await h.api.importSessionsFromFile({ text: async () => payload });
  const imported = h.state.sessions.find((s) => s.title === 'Imported Vision');
  assert.ok(imported, 'imported session must be inserted');
  assert.deepEqual(Array.from(imported.messages[0].images), [img1]);
  assert.equal(imported.messages[1].images, undefined);
}

function testConcurrentDeletePreservesUnaffectedPaneSlotsAndDrafts() {
  for (const gridCount of [2, 3, 4]) {
    // 1. Extra session available: deleting slot 0 fills slot 0 with next unused session; other panes stay put
    const h = createAppHarness({ viewMode: 'grid', gridCount });
    const sessions = [];
    for (let i = 0; i < gridCount + 1; i++) {
      sessions.push({
        id: 'S' + i,
        title: 'Session ' + i,
        updatedAt: 100 + i,
        messages: [{ id: 'm' + i, role: 'user', content: 'msg ' + i }],
      });
    }
    h.state.sessions = sessions;
    h.state.activeId = 'S0';
    h.state.paneSessionIds = sessions.slice(0, gridCount).map((s) => s.id);
    for (let i = 0; i < gridCount; i++) {
      h.panes[i].pane.dataset.sessionId = h.state.paneSessionIds[i];
      h.panes[i].input.value = 'draft-' + i;
      h.api.setPaneEditMode(i, sessions[i], 0);
      h.panes[i].input.value = 'draft-' + i;
    }

    h.api.deleteSessionById('S0', { source: 'sidebar' });

    assert.equal(h.state.paneSessionIds.length, gridCount);
    assert.equal(h.state.paneSessionIds[0], 'S' + gridCount, `grid=${gridCount}: slot 0 should receive unused session`);
    for (let i = 1; i < gridCount; i++) {
      assert.equal(h.state.paneSessionIds[i], 'S' + i, `grid=${gridCount}: slot ${i} must keep its session`);
      assert.equal(h.panes[i].input.value, 'draft-' + i, `grid=${gridCount}: slot ${i} must preserve draft`);
      assert.equal(h.state.paneEditIndex.get(i), 0, `grid=${gridCount}: slot ${i} must preserve edit state`);
    }
    assert.equal(h.state.paneEditIndex.has(0), false, 'Deleted slot 0 edit state must clear');
    assert.equal(h.panes[0].input.value, '', 'Deleted slot 0 input must clear');
    assert.deepEqual(
      h.syncedPanes.map((c) => c.paneIdx),
      [0],
      `grid=${gridCount}: only deleted slot 0 should be resynced`
    );

    // 2. Fewer than gridCount sessions remain: deleting slot 1 creates a replacement session for slot 1 only
    const hSparse = createAppHarness({ viewMode: 'grid', gridCount });
    const sparseSessions = [];
    for (let i = 0; i < gridCount; i++) {
      sparseSessions.push({
        id: 'P' + i,
        title: 'Sparse ' + i,
        updatedAt: 200 + i,
        messages: [],
      });
    }
    hSparse.state.sessions = sparseSessions;
    hSparse.state.activeId = 'P0';
    hSparse.state.paneSessionIds = sparseSessions.map((s) => s.id);
    for (let i = 0; i < gridCount; i++) {
      hSparse.panes[i].pane.dataset.sessionId = hSparse.state.paneSessionIds[i];
      hSparse.panes[i].input.value = 'keep-' + i;
    }

    hSparse.api.deleteSessionById('P1', { source: 'sidebar' });

    assert.equal(hSparse.state.paneSessionIds.length, gridCount);
    assert.equal(new Set(hSparse.state.paneSessionIds).size, gridCount, 'All slots must hold unique sessions');
    assert.notEqual(hSparse.state.paneSessionIds[1], 'P1');
    for (let i = 0; i < gridCount; i++) {
      if (i === 1) continue;
      assert.equal(hSparse.state.paneSessionIds[i], 'P' + i, `grid=${gridCount}: unaffected slot ${i} must not shift`);
      assert.equal(hSparse.panes[i].input.value, 'keep-' + i, `grid=${gridCount}: unaffected slot ${i} must keep draft`);
    }
  }
}

function testPaneSelectSwapsDuplicateSessionAndClearsBothPanes() {
  const h = createAppHarness({ viewMode: 'grid', gridCount: 3 });
  const sA = { id: 'A', title: 'A', messages: [{ id: 'a1', role: 'user', content: 'ua' }] };
  const sB = { id: 'B', title: 'B', messages: [{ id: 'b1', role: 'user', content: 'ub' }] };
  const sC = { id: 'C', title: 'C', messages: [{ id: 'c1', role: 'user', content: 'uc' }] };
  const sD = { id: 'D', title: 'D', messages: [] };
  h.state.sessions = [sA, sB, sC, sD];
  h.state.activeId = 'A';
  h.state.paneSessionIds = ['A', 'B', 'C'];
  for (let i = 0; i < 3; i++) {
    h.panes[i].pane.dataset.sessionId = h.state.paneSessionIds[i];
    h.api.setPaneEditMode(i, h.state.sessions[i], 0);
    h.panes[i].input.value = 'draft-' + i;
  }

  // Selecting B (already in pane 1) on pane 0 swaps panes 0 and 1
  h.api.assignPaneSession(0, 'B');
  assert.deepEqual(h.state.paneSessionIds, ['B', 'A', 'C']);
  assert.equal(h.state.paneEditIndex.has(0), false, 'Pane 0 edit state must clear on swap');
  assert.equal(h.state.paneEditIndex.has(1), false, 'Pane 1 edit state must clear on swap');
  assert.equal(h.state.paneEditIndex.get(2), 0, 'Unrelated pane 2 edit state must stay intact');
  assert.equal(h.panes[0].input.value, '', 'Pane 0 input must clear on swap');
  assert.equal(h.panes[1].input.value, '', 'Pane 1 input must clear on swap');
  assert.equal(h.panes[2].input.value, 'draft-2', 'Unrelated pane 2 draft must stay intact');
  assert.deepEqual(
    h.syncedPanes,
    [
      { paneIdx: 0, opts: { clearInput: true } },
      { paneIdx: 1, opts: { clearInput: true } },
    ]
  );

  // Selecting unassigned D on pane 0 updates only pane 0
  h.syncedPanes.length = 0;
  h.panes[1].input.value = 'draft-1-new';
  h.api.assignPaneSession(0, 'D');
  assert.deepEqual(h.state.paneSessionIds, ['D', 'A', 'C']);
  assert.equal(h.panes[1].input.value, 'draft-1-new');
  assert.deepEqual(h.syncedPanes, [{ paneIdx: 0, opts: { clearInput: true } }]);
}

function testPaneClearSyncsAllMatchingPanesAndDeduplicates() {
  const h = createAppHarness({ viewMode: 'grid', gridCount: 2 });
  const sA = {
    id: 'A',
    title: 'A',
    messages: [
      { id: 'a1', role: 'user', content: 'hello' },
      { id: 'a2', role: 'assistant', content: 'world' },
    ],
  };
  const sB = { id: 'B', title: 'B', messages: [{ id: 'b1', role: 'user', content: 'other' }] };
  h.state.sessions = [sA, sB];
  h.state.activeId = 'A';
  // Simulate pre-existing duplicate pane assignment
  h.state.paneSessionIds = ['A', 'A'];
  h.panes[0].pane.dataset.sessionId = 'A';
  h.panes[1].pane.dataset.sessionId = 'A';
  h.api.setPaneEditMode(0, sA, 0);
  h.api.setPaneEditMode(1, sA, 0);

  const cleared = h.api.clearConcurrentPaneSession('A');
  assert.equal(cleared, true);
  assert.equal(sA.messages.length, 0, 'Session A messages must be cleared');
  assert.equal(h.state.paneEditIndex.has(0), false, 'Pane 0 edit state must clear');
  assert.equal(h.state.paneEditIndex.has(1), false, 'Pane 1 edit state must clear');
  assert.deepEqual(Array.from(h.state.paneSessionIds), ['A', 'B'], 'Duplicate pane assignment must be deduplicated');
  assert.deepEqual(
    h.syncedPanes.map((c) => c.paneIdx),
    [0, 1],
    'Both panes displaying A must be refreshed together'
  );
  assert.equal(h.panes[0].pane.dataset.sessionId, 'A');
  assert.equal(h.panes[1].pane.dataset.sessionId, 'B');
}

(async () => {
  await testDeleteActiveSessionResetsEditState();
  testClearSessionsResetsEditDraftAndSourceCheck();
  await testEditModePreservesImagesSingleAndPane();
  testSettingsInputsDoNotSerializeSessions();
  testQuotaPruningPreservesNewestImagesAndNotifiesUser();
  testQuotaTotalFailureNotifiesUser();
  await testForkAndImportPreserveValidatedUserImages();
  testConcurrentDeletePreservesUnaffectedPaneSlotsAndDrafts();
  testPaneSelectSwapsDuplicateSessionAndClearsBothPanes();
  testPaneClearSyncsAllMatchingPanesAndDeduplicates();
  console.log('webui_edit_storage_test.js: all 10 tests passed');
})();
