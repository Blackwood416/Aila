#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const appPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');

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
  const children = new Map();
  return {
    id,
    classList: createClassList(initialClasses),
    textContent: '',
    innerHTML: '',
    value: '',
    scrollHeight: 200,
    scrollTop: 0,
    clientHeight: 200,
    dataset: {},
    style: {},
    setChild(selector, el) { children.set(selector, el); },
    querySelector(selector) { return children.get(selector) || null; },
    querySelectorAll(selector) {
      const hit = children.get(selector);
      return Array.isArray(hit) ? hit : (hit ? [hit] : []);
    },
    contains() { return false; },
  };
}

function createAudioStub() {
  return {
    pausedCount: 0,
    pause() { this.pausedCount += 1; },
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

function createHarness(apiFetchImpl) {
  const source = fs.readFileSync(appPath, 'utf8');
  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) elements.set(id, createFakeElement(id));
    return elements.get(id);
  };

  let blobSeq = 0;
  const createdUrls = [];
  const revokedUrls = [];
  const syncCalls = [];
  const renderSingleCalls = [];
  const sentCalls = [];
  const streamCalls = [];

  const state = {
    sessions: [],
    activeId: null,
    activeStreams: new Map(),
    ttsRuntime: new Map(),
    editIndex: null,
    paneEditIndex: new Map(),
    paneEditImages: new Map(),
    viewMode: 'single',
    gridCount: 2,
    paneSessionIds: [],
    modalities: { llm: true, vision: false },
    pendingImages: [],
  };

  const fnNames = [
    'revokeTtsForMessageId',
    'revokeTtsForMessages',
    'revokeTtsForSession',
    'revokeAllTts',
    'updateAssistantDomForSession',
    'sendMessage',
    'regenerateAt',
    'toggleMessageTts',
    'deleteSessionById',
  ];

  const extracted = fnNames.map((n) => extractFunctionSource(source, n)).join('\n\n');
  const submitPaneSrc = extractConstArrowSource(source, 'submitPaneInput');

  const sandbox = {
    state,
    AbortController,
    URL: {
      createObjectURL: () => {
        const url = `blob:tts-${++blobSeq}`;
        createdUrls.push(url);
        return url;
      },
      revokeObjectURL: (url) => {
        revokedUrls.push(url);
      },
    },
    window: {
      confirm: () => true,
    },
    document: {
      activeElement: null,
    },
    $: getEl,
    t: (k, params) => (params && params.err ? `${k}:${params.err}` : k),
    isDefaultTitle: (title) => !title || title === 'New Chat',
    isMediaOnlyMode: () => false,
    isSessionStreaming: (id) => state.activeStreams.has(id),
    isThinkingBodyFocused: () => false,
    getSessionById: (id) => state.sessions.find((s) => s.id === id) || null,
    ensureSession: () => state.sessions.find((s) => s.id === state.activeId) || state.sessions[0],
    checkVisionImageLimit: () => true,
    cleanTextForTts: (raw) => String(raw || '').trim(),
    apiFetch: apiFetchImpl || (async () => ({ ok: true, blob: async () => ({ size: 16 }) })),
    autoResizeInput: () => {},
    autoResizePaneInput: () => {},
    renderPendingImages: () => {},
    resetSingleEditState: () => { state.editIndex = null; },
    clearPaneEditState: (paneIdx) => {
      state.paneEditIndex.delete(paneIdx);
      state.paneEditImages.delete(paneIdx);
    },
    clearAllPaneEdits: () => {
      state.paneEditIndex.clear();
      state.paneEditImages.clear();
    },
    saveSessions: () => {},
    saveUiState: () => {},
    createSession: () => {},
    ensurePaneSessions: () => {},
    renderSessions: () => {},
    renderAll: () => {},
    renderSingleMessages: (force) => { renderSingleCalls.push(Boolean(force)); },
    updateSingleSessionHeader: () => {},
    renderComposerState: () => {},
    refreshPaneSelectOptions: () => {},
    syncConcurrentPane: () => {},
    updateModelUi: () => {},
    restoreFocusAfterDelete: () => {},
    showToast: () => {},
    syncAssistantElement: (el, msg, idx) => {
      syncCalls.push({ el, msgId: msg.id, idx });
    },
    sendToSession: async (session, text, images) => {
      sentCalls.push({ sessionId: session.id, text, images });
    },
    streamAssistantResponse: async (session) => {
      streamCalls.push(session.id);
    },
  };

  vm.runInNewContext(
    extracted + '\n' + submitPaneSrc + '\nthis.__api = { ' + fnNames.join(', ') + ', submitPaneInput };',
    sandbox,
    { filename: 'app-tts-lifecycle-harness.js' }
  );

  return {
    api: sandbox.__api,
    state,
    getEl,
    createdUrls,
    revokedUrls,
    syncCalls,
    renderSingleCalls,
    sentCalls,
    streamCalls,
  };
}

async function testRevokesTtsOnSingleEditTruncation() {
  let pendingFetch = null;
  const h = createHarness((url, init) => new Promise((resolve) => {
    pendingFetch = { url, init, resolve };
  }));

  const session = {
    id: 's1',
    title: 'Single Edit',
    messages: [
      { id: 'u1', role: 'user', content: 'q1' },
      { id: 'a1', role: 'assistant', content: 'ans1' },
      { id: 'u2', role: 'user', content: 'q2' },
      { id: 'a2', role: 'assistant', content: 'ans2' },
      { id: 'u3', role: 'user', content: 'q3' },
      { id: 'a3', role: 'assistant', content: 'ans3' },
    ],
  };
  h.state.sessions = [session];
  h.state.activeId = 's1';
  h.state.ttsRuntime.set('a1', { url: 'blob:keep-a1', loading: false, open: true, error: '', abortController: null });
  h.state.ttsRuntime.set('a2', { url: 'blob:drop-a2', loading: false, open: true, error: '', abortController: null });

  // Start an in-flight TTS request on a3 which will also be truncated
  const inFlight = h.api.toggleMessageTts(session, 5);
  assert.ok(pendingFetch && pendingFetch.init.signal, 'toggleMessageTts must pass AbortSignal to apiFetch');
  assert.equal(pendingFetch.init.signal.aborted, false);

  h.state.editIndex = 2;
  h.getEl('prompt-input').value = 'edited q2';
  await h.api.sendMessage();

  assert.deepEqual(h.revokedUrls, ['blob:drop-a2'], 'Truncated cached TTS URL must be revoked');
  assert.equal(h.state.ttsRuntime.has('a1'), true, 'Untruncated earlier message TTS must stay cached');
  assert.equal(h.state.ttsRuntime.has('a2'), false, 'Truncated cached message must be removed from ttsRuntime');
  assert.equal(h.state.ttsRuntime.has('a3'), false, 'Truncated in-flight message must be removed from ttsRuntime');
  assert.equal(pendingFetch.init.signal.aborted, true, 'In-flight TTS fetch on truncated message must be aborted');

  // Late response after truncation must not allocate a Blob URL or re-insert entry
  pendingFetch.resolve({ ok: true, blob: async () => ({ size: 16 }) });
  await inFlight;
  assert.equal(h.createdUrls.length, 0, 'Late response for truncated message must not call URL.createObjectURL');
  assert.equal(h.state.ttsRuntime.has('a3'), false, 'Late response must not re-insert truncated message into ttsRuntime');
}

async function testRevokesTtsOnRegenerateTruncation() {
  let pendingFetch = null;
  const h = createHarness((url, init) => new Promise((resolve) => {
    pendingFetch = { url, init, resolve };
  }));

  const session = {
    id: 's1',
    title: 'Regen',
    messages: [
      { id: 'u1', role: 'user', content: 'q1' },
      { id: 'a1', role: 'assistant', content: 'ans1' },
      { id: 'u2', role: 'user', content: 'q2' },
      { id: 'a2', role: 'assistant', content: 'ans2' },
      { id: 'u3', role: 'user', content: 'q3' },
      { id: 'a3', role: 'assistant', content: 'ans3' },
    ],
  };
  h.state.sessions = [session];
  h.state.activeId = 's1';
  h.state.ttsRuntime.set('a1', { url: 'blob:keep-a1', loading: false, open: true, error: '', abortController: null });
  h.state.ttsRuntime.set('a2', { url: 'blob:drop-a2', loading: false, open: true, error: '', abortController: null });

  const inFlight = h.api.toggleMessageTts(session, 5);
  assert.equal(pendingFetch.init.signal.aborted, false);

  await h.api.regenerateAt(session, 3);

  assert.deepEqual(h.revokedUrls, ['blob:drop-a2'], 'regenerateAt must revoke cached TTS URLs in truncated tail');
  assert.equal(h.state.ttsRuntime.has('a1'), true, 'regenerateAt must preserve earlier message TTS');
  assert.equal(h.state.ttsRuntime.has('a2'), false);
  assert.equal(h.state.ttsRuntime.has('a3'), false);
  assert.equal(pendingFetch.init.signal.aborted, true, 'regenerateAt must abort in-flight TTS in truncated tail');

  pendingFetch.resolve({ ok: true, blob: async () => ({ size: 16 }) });
  await inFlight;
  assert.equal(h.createdUrls.length, 0);
  assert.equal(h.state.ttsRuntime.has('a3'), false);
}

async function testRevokesTtsOnPaneEditTruncation() {
  let pendingFetch = null;
  const h = createHarness((url, init) => new Promise((resolve) => {
    pendingFetch = { url, init, resolve };
  }));

  const session = {
    id: 's1',
    title: 'Pane Edit',
    messages: [
      { id: 'u1', role: 'user', content: 'q1' },
      { id: 'a1', role: 'assistant', content: 'ans1' },
      { id: 'u2', role: 'user', content: 'q2' },
      { id: 'a2', role: 'assistant', content: 'ans2' },
      { id: 'u3', role: 'user', content: 'q3' },
      { id: 'a3', role: 'assistant', content: 'ans3' },
    ],
  };
  h.state.sessions = [session];
  h.state.activeId = 's1';
  h.state.viewMode = 'grid';
  h.state.ttsRuntime.set('a1', { url: 'blob:keep-a1', loading: false, open: true, error: '', abortController: null });
  h.state.ttsRuntime.set('a2', { url: 'blob:drop-a2', loading: false, open: true, error: '', abortController: null });

  const inFlight = h.api.toggleMessageTts(session, 5);
  assert.equal(pendingFetch.init.signal.aborted, false);

  const pane = createFakeElement('pane-0');
  const paneInput = createFakeElement('pane-0-input');
  const paneBanner = createFakeElement('pane-0-banner');
  paneInput.value = 'pane edited q2';
  pane.setChild('.pane-input', paneInput);
  pane.setChild('.pane-edit-banner', paneBanner);
  h.state.paneEditIndex.set(0, 2);

  h.api.submitPaneInput(pane, 0, session);

  assert.deepEqual(h.revokedUrls, ['blob:drop-a2'], 'submitPaneInput must revoke cached TTS URLs in truncated tail');
  assert.equal(h.state.ttsRuntime.has('a1'), true);
  assert.equal(h.state.ttsRuntime.has('a2'), false);
  assert.equal(h.state.ttsRuntime.has('a3'), false);
  assert.equal(pendingFetch.init.signal.aborted, true, 'submitPaneInput must abort in-flight TTS in truncated tail');

  pendingFetch.resolve({ ok: true, blob: async () => ({ size: 16 }) });
  await inFlight;
  assert.equal(h.createdUrls.length, 0);
  assert.equal(h.state.ttsRuntime.has('a3'), false);
}

async function testInFlightTtsAbortedOnDeleteClearAndLateBlob() {
  const fetches = [];
  const h = createHarness((url, init) => new Promise((resolve, reject) => {
    fetches.push({ url, init, resolve, reject });
  }));

  const sessionA = {
    id: 'A',
    title: 'Session A',
    messages: [
      { id: 'ua1', role: 'user', content: 'hi' },
      { id: 'aa1', role: 'assistant', content: 'hello from A' },
    ],
  };
  const sessionB = {
    id: 'B',
    title: 'Session B',
    messages: [
      { id: 'ub1', role: 'user', content: 'hi' },
      { id: 'ab1', role: 'assistant', content: 'hello from B' },
    ],
  };
  const sessionC = {
    id: 'C',
    title: 'Session C',
    messages: [
      { id: 'uc1', role: 'user', content: 'hi' },
      { id: 'ac1', role: 'assistant', content: 'hello from C' },
    ],
  };
  h.state.sessions = [sessionA, sessionB, sessionC];
  h.state.activeId = 'A';

  // 1. Delete session while fetch is in-flight; late response resolves
  const pA = h.api.toggleMessageTts(sessionA, 1);
  assert.equal(fetches.length, 1);
  assert.equal(fetches[0].init.signal.aborted, false);
  h.api.deleteSessionById('A');
  assert.equal(fetches[0].init.signal.aborted, true, 'deleteSessionById must abort in-flight TTS fetch');
  assert.equal(h.state.ttsRuntime.has('aa1'), false);
  fetches[0].resolve({ ok: true, blob: async () => ({ size: 32 }) });
  await pA;
  assert.equal(h.createdUrls.length, 0, 'Deleted session late resolve must not allocate Blob URL');
  assert.equal(h.state.ttsRuntime.has('aa1'), false, 'Deleted session late resolve must not re-insert ttsRuntime entry');

  // 2. revokeAllTts while fetch is in-flight; fetch rejects with AbortError
  const pB = h.api.toggleMessageTts(sessionB, 1);
  assert.equal(fetches.length, 2);
  h.api.revokeAllTts();
  assert.equal(fetches[1].init.signal.aborted, true, 'revokeAllTts must abort in-flight TTS fetch');
  const abortErr = new Error('The operation was aborted');
  abortErr.name = 'AbortError';
  fetches[1].reject(abortErr);
  await pB;
  assert.equal(h.state.ttsRuntime.has('ab1'), false, 'AbortError must be ignored without storing an error entry');

  // 3. Message removed while awaiting resp.blob()
  let resolveBlob = null;
  let notifyBlobStarted = null;
  const blobStarted = new Promise((res) => { notifyBlobStarted = res; });
  const pC = h.api.toggleMessageTts(sessionC, 1);
  assert.equal(fetches.length, 3);
  fetches[2].resolve({
    ok: true,
    blob: () => new Promise((res) => {
      resolveBlob = res;
      notifyBlobStarted();
    }),
  });
  await blobStarted;
  assert.ok(resolveBlob, 'toggleMessageTts should be awaiting resp.blob()');
  h.api.revokeTtsForSession(sessionC);
  sessionC.messages = [];
  resolveBlob({ size: 64 });
  await pC;
  assert.equal(h.createdUrls.length, 0, 'Stale resp.blob() must not allocate Blob URL');
  assert.equal(h.state.ttsRuntime.has('ac1'), false, 'Stale resp.blob() must not re-insert ttsRuntime entry');
}

async function testInactiveSessionTtsCompletionSkipsSingleViewRerender() {
  let resolveFetch = null;
  const h = createHarness(() => new Promise((resolve) => {
    resolveFetch = () => resolve({ ok: true, blob: async () => ({ size: 16 }) });
  }));

  const sessionA = {
    id: 'A',
    title: 'Session A',
    messages: [
      { id: 'ua1', role: 'user', content: 'qA' },
      { id: 'aa1', role: 'assistant', content: 'ansA' },
    ],
  };
  const sessionB = {
    id: 'B',
    title: 'Session B',
    messages: [
      { id: 'ub1', role: 'user', content: 'qB' },
      { id: 'ab1', role: 'assistant', content: 'ansB' },
    ],
  };
  h.state.sessions = [sessionA, sessionB];
  h.state.activeId = 'A';
  h.state.viewMode = 'single';

  const msgEl = createFakeElement('msg-1');
  h.getEl('chat-messages').setChild('.msg[data-idx="1"]', msgEl);

  const pending = h.api.toggleMessageTts(sessionA, 1);
  assert.equal(h.syncCalls.length, 1, 'Initial loading state updates active session A');
  assert.equal(h.renderSingleCalls.length, 0);

  // Switch active session to B before synthesis finishes
  h.state.activeId = 'B';
  resolveFetch();
  await pending;

  assert.equal(h.createdUrls.length, 1, 'Live background session should still cache its TTS Blob URL');
  assert.equal(h.state.ttsRuntime.get('aa1').url, 'blob:tts-1');
  assert.equal(h.syncCalls.length, 1, 'Completion on inactive session A must not sync active session B DOM');
  assert.equal(h.renderSingleCalls.length, 0, 'Completion on inactive session A must not call renderSingleMessages');
}

async function testGridModeHidePausesOnlyMatchingSessionPanes() {
  const h = createHarness();
  const sessionA = {
    id: 'A',
    title: 'Session A',
    messages: [
      { id: 'ua1', role: 'user', content: 'qA' },
      { id: 'aa1', role: 'assistant', content: 'ansA' },
    ],
  };
  const sessionB = {
    id: 'B',
    title: 'Session B',
    messages: [
      { id: 'ub1', role: 'user', content: 'qB' },
      { id: 'ab1', role: 'assistant', content: 'ansB' },
    ],
  };
  h.state.sessions = [sessionA, sessionB];
  h.state.activeId = 'A';
  h.state.viewMode = 'grid';
  h.state.ttsRuntime.set('aa1', { url: 'blob:a1', loading: false, open: true, error: '', abortController: null });

  const audioPane0 = createAudioStub();
  const audioPane1 = createAudioStub();
  const audioPane2 = createAudioStub();

  const pane0 = createFakeElement('pane-0');
  pane0.dataset.sessionId = 'A';
  pane0.setChild('.msg[data-idx="1"] .msg-tts-bar audio', audioPane0);
  const pane0Msgs = createFakeElement('pane-0-msgs');
  pane0Msgs.setChild('.msg[data-idx="1"]', createFakeElement('p0-m1'));
  pane0.setChild('.pane-messages', pane0Msgs);

  const pane1 = createFakeElement('pane-1');
  pane1.dataset.sessionId = 'B';
  pane1.setChild('.msg[data-idx="1"] .msg-tts-bar audio', audioPane1);
  const pane1Msgs = createFakeElement('pane-1-msgs');
  pane1Msgs.setChild('.msg[data-idx="1"]', createFakeElement('p1-m1'));
  pane1.setChild('.pane-messages', pane1Msgs);

  const pane2 = createFakeElement('pane-2');
  pane2.dataset.sessionId = 'A';
  pane2.setChild('.msg[data-idx="1"] .msg-tts-bar audio', audioPane2);
  const pane2Msgs = createFakeElement('pane-2-msgs');
  pane2Msgs.setChild('.msg[data-idx="1"]', createFakeElement('p2-m1'));
  pane2.setChild('.pane-messages', pane2Msgs);

  // Put pane1 (session B) first in DOM order to ensure global query would have hit the wrong pane
  h.getEl('concurrent-grid').setChild('.concurrent-pane', [pane1, pane0, pane2]);

  await h.api.toggleMessageTts(sessionA, 1);

  assert.equal(h.state.ttsRuntime.get('aa1').open, false);
  assert.equal(audioPane1.pausedCount, 0, 'Unrelated session B pane audio must NOT be paused');
  assert.equal(audioPane0.pausedCount, 1, 'First matching session A pane audio must be paused');
  assert.equal(audioPane2.pausedCount, 1, 'Second matching session A pane audio must also be paused');
  assert.equal(h.syncCalls.length, 2, 'Only matching session A panes should sync DOM');
}

(async () => {
  await testRevokesTtsOnSingleEditTruncation();
  await testRevokesTtsOnRegenerateTruncation();
  await testRevokesTtsOnPaneEditTruncation();
  await testInFlightTtsAbortedOnDeleteClearAndLateBlob();
  await testInactiveSessionTtsCompletionSkipsSingleViewRerender();
  await testGridModeHidePausesOnlyMatchingSessionPanes();
  console.log('webui_tts_lifecycle_test.js: all 6 tests passed');
})();
