#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const appPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');
const appSource = fs.readFileSync(appPath, 'utf8');

function extractFunctionSource(source, fnName) {
  const asyncMarker = `async function ${fnName}(`;
  const syncMarker = `function ${fnName}(`;
  let start = source.indexOf(asyncMarker);
  if (start === -1) start = source.indexOf(syncMarker);
  assert.notEqual(start, -1, `Could not find ${fnName} in app.js`);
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

function extractSessionListClickBody(source) {
  const marker = "$('session-list').addEventListener('click', (e) => {";
  const start = source.indexOf(marker);
  assert.notEqual(start, -1, 'Could not find session-list click handler in app.js');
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
      if (depth === 0) return 'function handleSessionListClick(e) ' + source.slice(braceStart, i + 1);
    }
  }
  throw new Error('Unbalanced braces for session-list click handler');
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

function createElement(tag = 'div', id = '') {
  const el = {
    tagName: tag.toUpperCase(),
    id,
    _className: '',
    classList: createClassList(),
    dataset: {},
    children: [],
    parentNode: null,
    _innerHTML: '',
    innerHtmlClears: 0,
    textContent: '',
    scrollHeight: 200,
    scrollTop: 0,
    clientHeight: 200,
    disabled: false,
    pausedCount: 0,
    pause() { this.pausedCount++; },
    get className() { return this._className; },
    set className(val) {
      this._className = String(val || '');
      this.classList = createClassList(this._className.split(/\s+/).filter(Boolean));
    },
    get innerHTML() { return this._innerHTML; },
    set innerHTML(val) {
      const next = String(val || '');
      if (next === '') this.innerHtmlClears++;
      this._innerHTML = next;
      if (next === '') {
        this.children = [];
      } else if (next.includes('<audio')) {
        const audio = createElement('audio');
        audio.src = (next.match(/src="([^"]*)"/) || [])[1] || '';
        audio.parentNode = this;
        this.children = [audio];
      }
    },
    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
      return child;
    },
    insertBefore(child, ref) {
      child.parentNode = this;
      const idx = this.children.indexOf(ref);
      if (idx >= 0) this.children.splice(idx, 0, child);
      else this.children.push(child);
      return child;
    },
    remove() {
      if (this.parentNode) {
        const idx = this.parentNode.children.indexOf(this);
        if (idx >= 0) this.parentNode.children.splice(idx, 1);
        this.parentNode = null;
      }
    },
    contains(node) {
      if (node === this) return true;
      return this.children.some((c) => c.contains(node));
    },
    matchesSimple(sel) {
      let s = sel.trim();
      if (s.startsWith(':scope > ')) s = s.slice(9).trim();
      const attrMatch = s.match(/\[data-([a-z-]+)="([^"]+)"\]/);
      let attrKey = null;
      let attrVal = null;
      if (attrMatch) {
        attrKey = attrMatch[1].replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        attrVal = attrMatch[2];
        s = s.replace(attrMatch[0], '');
      }
      if (s.startsWith('.')) {
        if (!this.classList.contains(s.slice(1))) return false;
      } else if (s && /^[a-z]+$/i.test(s)) {
        if (this.tagName !== s.toUpperCase()) return false;
      }
      if (attrKey !== null && String(this.dataset[attrKey]) !== attrVal) return false;
      return true;
    },
    querySelectorAll(selector) {
      const trimmed = selector.trim();
      const directOnly = trimmed.startsWith(':scope >');
      const parts = trimmed.replace(/^:scope\s*>\s*/, '').split(/\s+/).filter((p) => p !== '>');
      const results = [];
      function walk(node, depth, isDirect) {
        for (const child of node.children) {
          if (child.matchesSimple(parts[depth])) {
            if (depth === parts.length - 1) {
              results.push(child);
            } else {
              walk(child, depth + 1, false);
            }
          }
          if (!isDirect) {
            walk(child, depth, false);
          }
        }
      }
      walk(this, 0, directOnly);
      return results;
    },
    querySelector(selector) {
      return this.querySelectorAll(selector)[0] || null;
    },
    setAttribute() {},
    getAttribute() { return ''; },
  };
  return el;
}

function createAssistantDom(idx, contentHtml = '<div class="md-body"><p>hello</p></div>') {
  const el = createElement('div');
  el.className = 'msg msg-assistant';
  el.dataset.idx = String(idx);
  const bubble = createElement('div');
  bubble.className = 'msg-bubble';
  const roleBadge = createElement('span');
  roleBadge.className = 'msg-role-badge';
  const modelEl = createElement('span');
  modelEl.className = 'msg-model-name';
  const livePill = createElement('span');
  livePill.className = 'msg-live-pill hidden';
  const liveText = createElement('span');
  liveText.className = 'msg-live-text';
  livePill.appendChild(liveText);
  const headerRight = createElement('span');
  headerRight.className = 'msg-header-right';
  const contentEl = createElement('div');
  contentEl.className = 'msg-content';
  contentEl.innerHTML = contentHtml;
  const errEl = createElement('div');
  errEl.className = 'msg-error hidden';
  bubble.appendChild(roleBadge);
  bubble.appendChild(modelEl);
  bubble.appendChild(livePill);
  bubble.appendChild(headerRight);
  bubble.appendChild(contentEl);
  bubble.appendChild(errEl);
  const footerEl = createElement('div');
  footerEl.className = 'msg-footer';
  el.appendChild(bubble);
  el.appendChild(footerEl);
  return el;
}

function buildHarness(apiFetchImpl) {
  const elements = new Map();
  const ids = [
    'app', 'monitor-view', 'single-view', 'concurrent-view',
    'view-mode-btn', 'view-mode-label', 'nav-chat-btn', 'nav-monitor-btn',
    'session-title', 'empty-state', 'chat-messages', 'chat-scroll',
    'concurrent-grid', 'session-list', 'send-btn', 'stop-btn',
    'edit-banner', 'clear-sessions-btn', 'broadcast-stop-btn',
  ];
  for (const id of ids) elements.set(id, createElement('div', id));

  const counts = {
    renderSessions: 0,
    renderConcurrentGrid: 0,
    refreshPaneSelectOptions: 0,
    updateModelUi: 0,
    renderComposerState: 0,
    saveSessions: 0,
    saveUiState: 0,
    createSession: 0,
    toasts: [],
    promptValue: null,
    confirmValue: true,
    monitorActiveCalls: [],
  };

  const s1 = {
    id: 's1',
    title: 'First Chat',
    messages: [
      { id: 'u0', role: 'user', content: 'Hi' },
      { id: 'a1', role: 'assistant', content: 'First answer' },
      { id: 'u2', role: 'user', content: 'More' },
      { id: 'a3', role: 'assistant', content: 'Second answer' },
    ],
  };
  const s2 = {
    id: 's2',
    title: 'Second Chat',
    messages: [
      { id: 'u4', role: 'user', content: 'Other' },
      { id: 'a5', role: 'assistant', content: 'Other answer' },
    ],
  };

  const state = {
    sessions: [s1, s2],
    activeId: 's1',
    workspace: 'chat',
    viewMode: 'single',
    hasRenderedSingle: false,
    renderedSingleSessionId: null,
    gridCount: 2,
    paneSessionIds: ['s1', 's2'],
    activeStreams: new Map(),
    ttsRuntime: new Map(),
    server: { modelId: 'test-model' },
    modalities: { llm: true, tts: true },
    lastHealth: { status: 'ok' },
    editIndex: null,
  };

  const fnNames = [
    'updateSingleSessionHeader',
    'renderSingleMessages',
    'renderSessionMessagesInto',
    'syncAssistantElement',
    'updateAssistantDomForSession',
    'renderViewToggle',
    'setWorkspace',
    'renderAll',
    'toggleMessageTts',
    'deleteSessionById',
  ];

  const extracted = fnNames.map((n) => extractFunctionSource(appSource, n)).join('\n\n') +
    '\n\n' + extractSessionListClickBody(appSource);

  let blobSeq = 0;
  const sandbox = {
    state,
    counts,
    $: (id) => elements.get(id) || null,
    document: {
      activeElement: null,
      createElement: (tag) => createElement(tag),
    },
    Node: { TEXT_NODE: 3 },
    URL: {
      createObjectURL: () => `blob:mock-${++blobSeq}`,
    },
    window: {
      AilaI18n: { getLang: () => 'en' },
      AilaMarkdown: { render: (txt) => `<div class="md-body"><p>${txt}</p></div>` },
      AilaMonitor: { setActive: (v) => counts.monitorActiveCalls.push(v) },
      prompt: () => counts.promptValue,
      confirm: () => counts.confirmValue,
    },
    t: (k, params) => (params && params.err ? `${k}:${params.err}` : k),
    esc: (s) => String(s || ''),
    getActiveSession: () => state.sessions.find((s) => s.id === state.activeId) || null,
    getSessionById: (id) => state.sessions.find((s) => s.id === id) || null,
    isDefaultTitle: (title) => !title || title === 'New Chat',
    isMediaOnlyMode: () => false,
    isSessionStreaming: (id) => state.activeStreams.has(id),
    anyStreaming: () => state.activeStreams.size > 0,
    isThinkingBodyFocused: () => false,
    ensureAssistantShell: (el, idx) => {
      let bubble = el.querySelector(':scope > .msg-bubble');
      if (!bubble) {
        const built = createAssistantDom(idx, '');
        for (const ch of built.children) el.appendChild(ch);
        bubble = el.querySelector(':scope > .msg-bubble');
      }
      return bubble;
    },
    getMessageParts: (msg) => ({ reasoning: '', content: msg.content || '', thinkingActive: false }),
    formatHeaderMetrics: () => '',
    formatDurationSec: () => '0s',
    formatStreamPhaseText: () => '',
    formatThinkHeader: () => '',
    formatUsageLine: () => '',
    renderMd: (txt) => `<div class="md-body"><p>${txt}</p></div>`,
    cleanTextForTts: (txt) => String(txt || '').trim(),
    apiFetch: apiFetchImpl,
    updateBackdrop: () => {},
    cancelChatMicRecording: () => {},
    updateHealthPillDisplay: () => {},
    scheduleHealthPoll: () => {},
    shouldPollHealth: () => false,
    refreshHealth: () => {},
    renderSessions: () => { counts.renderSessions++; },
    renderConcurrentGrid: () => { counts.renderConcurrentGrid++; },
    refreshPaneSelectOptions: () => { counts.refreshPaneSelectOptions++; },
    updateModelUi: () => { counts.updateModelUi++; },
    renderComposerState: () => { counts.renderComposerState++; },
    saveSessions: () => { counts.saveSessions++; },
    saveUiState: () => { counts.saveUiState++; },
    resetSingleEditState: () => { state.editIndex = null; },
    clearAllPaneEdits: () => {},
    clearPaneEditState: () => {},
    ensurePaneSessions: () => {},
    syncConcurrentPane: () => {},
    createSession: () => { counts.createSession++; },
    revokeTtsForSession: () => {},
    restoreFocusAfterDelete: () => {},
    showToast: (msg, type) => { counts.toasts.push({ msg, type }); },
    forkSession: () => {},
  };

  vm.runInNewContext(extracted, sandbox, { filename: 'app-targeted-updates-harness.js' });
  return { sandbox, state, elements, counts };
}

async function testTargetedTtsSingleMode() {
  let resolveFetch;
  let fetchMode = 'ok';
  const apiFetch = () => new Promise((resolve) => {
    resolveFetch = () => {
      if (fetchMode === 'ok') {
        resolve({ ok: true, blob: async () => ({ size: 16 }) });
      } else {
        resolve({ ok: false, status: 500, json: async () => ({ error: { message: 'tts boom' } }) });
      }
    };
  });

  const { sandbox, state, elements } = buildHarness(apiFetch);
  sandbox.renderSingleMessages();

  const chatMessages = elements.get('chat-messages');
  const clearsBefore = chatMessages.innerHtmlClears;
  const msg1El = chatMessages.querySelector('.msg[data-idx="1"]');
  const msg3El = chatMessages.querySelector('.msg[data-idx="3"]');
  assert.ok(msg1El && msg3El, 'Both assistant messages must be mounted');

  // 1. Loading -> Success on non-last assistant message idx=1
  const pending = sandbox.toggleMessageTts(state.sessions[0], 1);
  assert.equal(chatMessages.innerHtmlClears, clearsBefore, 'TTS loading state must not rebuild chat-messages');
  assert.ok(msg1El.querySelector(':scope > .msg-footer').innerHTML.includes('ttsSynthesizing'));
  assert.ok(msg1El.querySelector(':scope > .msg-footer').innerHTML.includes(' disabled'));

  resolveFetch();
  await pending;
  assert.equal(chatMessages.innerHtmlClears, clearsBefore, 'TTS success state must not rebuild chat-messages');
  const ttsBar = msg1El.querySelector(':scope > .msg-bubble > .msg-tts-bar');
  assert.ok(ttsBar && ttsBar.innerHTML.includes('blob:mock-1'), 'TTS audio bar should mount in place');
  assert.ok(msg1El.querySelector(':scope > .msg-footer').innerHTML.includes('ttsHideAudio'));
  assert.equal(msg3El.querySelector(':scope > .msg-bubble > .msg-tts-bar'), null, 'Other message must stay untouched');

  // 2. Cached toggle (hide -> pause audio + remove bar in place)
  const audioEl = ttsBar.querySelector('audio');
  await sandbox.toggleMessageTts(state.sessions[0], 1);
  assert.equal(chatMessages.innerHtmlClears, clearsBefore, 'Cached TTS hide must not rebuild chat-messages');
  assert.equal(audioEl.pausedCount, 1, 'Hiding cached TTS should pause playing audio');
  assert.equal(msg1El.querySelector(':scope > .msg-bubble > .msg-tts-bar'), null);
  assert.ok(msg1El.querySelector(':scope > .msg-footer').innerHTML.includes('ttsReadAloud'));

  // 3. Cached toggle (re-open without re-fetching)
  await sandbox.toggleMessageTts(state.sessions[0], 1);
  assert.equal(chatMessages.innerHtmlClears, clearsBefore, 'Cached TTS re-open must not rebuild chat-messages');
  assert.ok(msg1El.querySelector(':scope > .msg-bubble > .msg-tts-bar').innerHTML.includes('blob:mock-1'));

  // 4. Error state on msg idx=3
  fetchMode = 'err';
  const errPending = sandbox.toggleMessageTts(state.sessions[0], 3);
  resolveFetch();
  await errPending;
  assert.equal(chatMessages.innerHtmlClears, clearsBefore, 'TTS error state must not rebuild chat-messages');
  const errBar = msg3El.querySelector(':scope > .msg-bubble > .msg-tts-bar');
  assert.ok(errBar && errBar.innerHTML.includes('tts boom'), 'Error bar must render in place');
  assert.ok(msg1El.querySelector(':scope > .msg-bubble > .msg-tts-bar'), 'Existing open TTS bar on idx=1 must remain mounted');
}

async function testTargetedTtsGridMode() {
  const apiFetch = async () => ({ ok: true, blob: async () => ({ size: 16 }) });
  const { sandbox, state, elements } = buildHarness(apiFetch);
  state.viewMode = 'grid';

  const grid = elements.get('concurrent-grid');
  const pane0 = createElement('div');
  pane0.className = 'concurrent-pane';
  pane0.dataset.paneIdx = '0';
  pane0.dataset.sessionId = 's1';
  const pane0Msgs = createElement('div');
  pane0Msgs.className = 'pane-messages';
  pane0.appendChild(pane0Msgs);
  grid.appendChild(pane0);

  sandbox.renderSessionMessagesInto(pane0Msgs, state.sessions[0]);
  const clearsBefore = pane0Msgs.innerHtmlClears;

  await sandbox.toggleMessageTts(state.sessions[0], 1);
  assert.equal(pane0Msgs.innerHtmlClears, clearsBefore, 'Grid TTS toggle must not clear pane-messages');
  const bar = pane0Msgs.querySelector('.msg[data-idx="1"] .msg-tts-bar');
  assert.ok(bar && bar.innerHTML.includes('blob:mock-1'), 'Grid pane message should receive TTS audio bar in place');
}

function testWorkspaceTabSwitchSkipsRebuild() {
  const { sandbox, state, elements, counts } = buildHarness();
  const chatMessages = elements.get('chat-messages');

  // Initial render of single view
  sandbox.renderSingleMessages();
  const clearsAfterInit = chatMessages.innerHtmlClears;

  // Switch to monitor and back to chat -> zero rebuilds
  sandbox.setWorkspace('monitor');
  assert.equal(state.workspace, 'monitor');
  assert.ok(elements.get('single-view').classList.contains('hidden'));
  assert.ok(!elements.get('monitor-view').classList.contains('hidden'));

  sandbox.setWorkspace('chat');
  assert.equal(state.workspace, 'chat');
  assert.ok(!elements.get('single-view').classList.contains('hidden'));
  assert.ok(elements.get('monitor-view').classList.contains('hidden'));
  assert.equal(chatMessages.innerHtmlClears, clearsAfterInit, 'Returning from Monitor must not rebuild already-rendered chat');

  // If activeId changed without rendering, setWorkspace('chat') should render it.
  state.activeId = 's2';
  sandbox.setWorkspace('chat');
  assert.equal(chatMessages.innerHtmlClears, clearsAfterInit + 1, 'Unrendered active session should rebuild on setWorkspace(chat)');

  // Grid mode: when panes already exist, returning from Monitor skips renderConcurrentGrid.
  state.viewMode = 'grid';
  const grid = elements.get('concurrent-grid');
  const pane = createElement('div');
  pane.className = 'concurrent-pane';
  grid.appendChild(pane);
  const gridCallsBefore = counts.renderConcurrentGrid;
  sandbox.setWorkspace('monitor');
  sandbox.setWorkspace('chat');
  assert.equal(counts.renderConcurrentGrid, gridCallsBefore, 'Returning from Monitor in grid mode must skip rebuild when panes exist');
}

function testSidebarRenameAndUnrelatedDeleteSkipRebuild() {
  const { sandbox, state, elements, counts } = buildHarness();
  const chatMessages = elements.get('chat-messages');
  sandbox.renderSingleMessages();
  const clearsAfterInit = chatMessages.innerHtmlClears;

  // 1. Rename active session via sidebar click handler -> updates sidebar & header, zero chat rebuilds
  counts.promptValue = 'Renamed Active Chat';
  const renameTarget = {
    closest(sel) {
      if (sel === '.session-item') return { dataset: { id: 's1' } };
      if (sel === '.rename-session-btn') return {};
      return null;
    },
  };
  sandbox.handleSessionListClick({ target: renameTarget });
  assert.equal(state.sessions[0].title, 'Renamed Active Chat');
  assert.equal(elements.get('session-title').textContent, 'Renamed Active Chat');
  assert.equal(counts.renderSessions, 1);
  assert.equal(chatMessages.innerHtmlClears, clearsAfterInit, 'Sidebar rename must not rebuild chat-messages');

  // 2. Delete unrelated (inactive) session s2 -> updates sidebar/composer, zero chat rebuilds
  counts.confirmValue = true;
  sandbox.deleteSessionById('s2', { source: 'sidebar' });
  assert.equal(state.sessions.length, 1);
  assert.equal(state.activeId, 's1');
  assert.equal(counts.renderSessions, 2);
  assert.equal(counts.renderComposerState, 1);
  assert.equal(counts.updateModelUi, 1);
  assert.equal(chatMessages.innerHtmlClears, clearsAfterInit, 'Deleting unrelated session must not rebuild chat-messages');

  // 3. Add another session and delete the ACTIVE session -> must rebuild chat-messages for new active session
  state.sessions.push({ id: 's3', title: 'Third Chat', messages: [{ id: 'u6', role: 'user', content: 'Hi 3' }] });
  sandbox.deleteSessionById('s1', { source: 'sidebar' });
  assert.equal(state.activeId, 's3');
  assert.equal(chatMessages.innerHtmlClears, clearsAfterInit + 1, 'Deleting active session must rebuild chat-messages for the new active session');
  assert.equal(elements.get('session-title').textContent, 'Third Chat');
}

(async () => {
  await testTargetedTtsSingleMode();
  await testTargetedTtsGridMode();
  testWorkspaceTabSwitchSkipsRebuild();
  testSidebarRenameAndUnrelatedDeleteSkipRebuild();
  console.log('All webui targeted update tests passed.');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
