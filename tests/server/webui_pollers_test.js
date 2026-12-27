#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const appPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');
const monitorPath = path.join(repoRoot, 'src', 'server', 'webui', 'monitor.js');
const extrasPath = path.join(repoRoot, 'src', 'server', 'webui', 'extras.js');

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
    toArray() { return Array.from(set).sort(); },
  };
}

function createFakeElement(id = '', initialClasses = []) {
  const listeners = new Map();
  return {
    id,
    classList: createClassList(initialClasses),
    textContent: '',
    innerHTML: '',
    value: '',
    checked: true,
    disabled: false,
    scrollTop: 0,
    scrollHeight: 0,
    clientHeight: 0,
    dataset: {},
    style: {},
    isConnected: true,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      for (const fn of (listeners.get(ev.type) || [])) fn(ev);
    },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    closest() { return null; },
    getAttribute() { return ''; },
    setAttribute() {},
  };
}

function createFakeTimers() {
  let nextId = 1;
  const timers = new Map();
  return {
    setTimeout(fn, delay) {
      const id = nextId++;
      timers.set(id, { id, fn, delay, type: 'timeout' });
      return id;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    setInterval(fn, delay) {
      const id = nextId++;
      timers.set(id, { id, fn, delay, type: 'interval' });
      return id;
    },
    clearInterval(id) {
      timers.delete(id);
    },
    pending() {
      return Array.from(timers.values());
    },
    fireNext() {
      const first = timers.values().next().value;
      assert.ok(first, 'Expected a pending timer to fire');
      if (first.type === 'timeout') timers.delete(first.id);
      first.fn();
      return first;
    },
  };
}

function extractFunctionSource(source, fnName) {
  const asyncMarker = `async function ${fnName}(`;
  const syncMarker = `function ${fnName}(`;
  let start = source.indexOf(asyncMarker);
  if (start === -1) start = source.indexOf(syncMarker);
  assert.notEqual(start, -1, `Could not find ${fnName}`);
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

async function flushMicrotasks(n = 6) {
  for (let i = 0; i < n; i++) await Promise.resolve();
}

async function testMonitorPollerGating() {
  const code = fs.readFileSync(monitorPath, 'utf8');
  const timers = createFakeTimers();
  const docListeners = new Map();
  let hidden = false;
  const fetches = [];
  const deferreds = [];

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) elements.set(id, createFakeElement(id));
    return elements.get(id);
  };

  const sandbox = {
    window: {
      AilaI18n: { t: (k) => k },
      AilaAuth: {
        apiFetch(url) {
          fetches.push(url);
          return new Promise((resolve) => deferreds.push(resolve));
        },
      },
      addEventListener() {},
      devicePixelRatio: 1,
    },
    document: {
      get hidden() { return hidden; },
      getElementById: getEl,
      documentElement: { getAttribute: () => 'dark' },
      addEventListener(type, fn) {
        if (!docListeners.has(type)) docListeners.set(type, []);
        docListeners.get(type).push(fn);
      },
    },
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
    setInterval: timers.setInterval,
    clearInterval: timers.clearInterval,
    fetch: () => { throw new Error('unexpected global fetch'); },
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
  };

  vm.runInNewContext(code, sandbox, { filename: monitorPath });
  const monApi = sandbox.window.AilaMonitor;
  assert.ok(monApi, 'window.AilaMonitor must be defined');

  // 1. Init with Monitor inactive: 0 /api/telemetry fetches and 0 timers
  monApi.init({
    onTelemetryUpdate() {},
    getLastHealth: () => ({ status: 'ok' }),
    isStreaming: () => true,
  });
  assert.equal(fetches.length, 0, 'init with Monitor closed must send 0 /api/telemetry requests');
  assert.equal(timers.pending().length, 0, 'init with Monitor closed must not schedule timers');

  // 2. Streaming/auth/visibility events while Monitor is inactive send 0 requests
  monApi.onStreamingChange();
  monApi.onAuthUpdated();
  for (const fn of (docListeners.get('visibilitychange') || [])) fn();
  assert.equal(fetches.length, 0, 'inactive Monitor must ignore streaming/auth/visibility events');
  assert.equal(timers.pending().length, 0, 'inactive Monitor must keep 0 timers');

  // 3. Activating Monitor immediately triggers /api/telemetry, with in-flight guard + post-completion 1000ms timer
  monApi.setActive(true);
  assert.equal(fetches.length, 1, 'setActive(true) must immediately fetch /api/telemetry');
  assert.equal(fetches[0], '/api/telemetry');
  assert.equal(timers.pending().length, 0, 'no timer scheduled while telemetry request is in-flight');

  // Overlapping call while in-flight is ignored
  monApi.pollNow();
  assert.equal(fetches.length, 1, 'in-flight guard must block overlapping /api/telemetry requests');

  // Resolve in-flight request -> schedules 1000ms timeout post-completion
  deferreds.shift()({ ok: true, json: async () => ({ state: { model_state: 'idle' }, speed: {}, hardware: {}, engine: {}, history: {}, slots: [], workers: [], recent_requests: [] }) });
  await flushMicrotasks();
  assert.equal(timers.pending().length, 1, 'post-completion timer must be scheduled');
  assert.equal(timers.pending()[0].delay, 1000, 'Monitor poll interval must be 1000ms');

  // 4. Hiding tab clears timer immediately and suppresses polling
  hidden = true;
  for (const fn of (docListeners.get('visibilitychange') || [])) fn();
  assert.equal(timers.pending().length, 0, 'hiding tab must clear Monitor timer');
  monApi.pollNow();
  assert.equal(fetches.length, 1, 'hidden tab must not send /api/telemetry');

  // 5. Returning to visible tab resumes immediately
  hidden = false;
  for (const fn of (docListeners.get('visibilitychange') || [])) fn();
  assert.equal(fetches.length, 2, 'visible resume must trigger immediate /api/telemetry fetch');
  deferreds.shift()({ ok: true, json: async () => ({ state: { model_state: 'idle' }, speed: {}, hardware: {}, engine: {}, history: {}, slots: [], workers: [], recent_requests: [] }) });
  await flushMicrotasks();
  assert.equal(timers.pending().length, 1);

  // 6. Switching back to Chat stops polling immediately
  monApi.setActive(false);
  assert.equal(timers.pending().length, 0, 'setActive(false) must clear Monitor timer immediately');
}

async function testExtrasLogPoller() {
  const code = fs.readFileSync(extrasPath, 'utf8');
  const timers = createFakeTimers();
  const docListeners = new Map();
  let hidden = false;
  const fetches = [];
  const deferreds = [];

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) {
      const classes = id.endsWith('-modal') ? ['hidden'] : [];
      elements.set(id, createFakeElement(id, classes));
    }
    return elements.get(id);
  };
  getEl('logs-modal');
  getEl('logs-auto-checkbox').checked = true;

  const sandbox = {
    window: {
      AilaI18n: { t: (k) => k },
      addEventListener() {},
    },
    document: {
      get hidden() { return hidden; },
      getElementById: getEl,
      addEventListener(type, fn) {
        if (!docListeners.has(type)) docListeners.set(type, []);
        docListeners.get(type).push(fn);
      },
    },
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
    setInterval: timers.setInterval,
    clearInterval: timers.clearInterval,
    fetch: () => { throw new Error('unexpected global fetch'); },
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
    encodeURIComponent,
  };

  vm.runInNewContext(code, sandbox, { filename: extrasPath });
  const extras = sandbox.window.AilaExtras;
  assert.ok(extras, 'window.AilaExtras must be defined');
  extras.init({
    apiFetch(url) {
      fetches.push(url);
      return new Promise((resolve) => deferreds.push(resolve));
    },
  });

  // 1. Opening Logs modal starts 1 fetch, no timer until completion
  extras.openLogsModal(true);
  assert.equal(fetches.length, 1);
  assert.ok(fetches[0].startsWith('/api/logs?'));
  assert.equal(timers.pending().length, 0, 'log poll must not schedule next timer while in-flight');

  // Re-opening while in-flight must not overlap
  extras.openLogsModal(true);
  assert.equal(fetches.length, 1, 'in-flight guard must prevent overlapping /api/logs requests');

  // Complete fetch -> schedules 1000ms post-completion timer
  deferreds.shift()({ ok: true, json: async () => ({ level: 'info', latest_seq: 1, entries: [] }) });
  await flushMicrotasks();
  assert.equal(timers.pending().length, 1);
  assert.equal(timers.pending()[0].delay, 1000);

  // 2. Hiding tab pauses log polling
  hidden = true;
  for (const fn of (docListeners.get('visibilitychange') || [])) fn();
  assert.equal(timers.pending().length, 0, 'visibilitychange(hidden) must pause log polling');

  // 3. Returning to visible tab resumes immediately
  hidden = false;
  for (const fn of (docListeners.get('visibilitychange') || [])) fn();
  assert.equal(fetches.length, 2, 'visibilitychange(visible) must resume log polling');
  deferreds.shift()({ ok: true, json: async () => ({ level: 'info', latest_seq: 2, entries: [] }) });
  await flushMicrotasks();
  assert.equal(timers.pending().length, 1);

  // 4. Closing modal clears timer
  extras.openLogsModal(false);
  assert.equal(timers.pending().length, 0, 'closing Logs modal must stop log polling');
}

async function testAppHealthPollerAndPill() {
  const code = fs.readFileSync(appPath, 'utf8');
  const fns = [
    'updateHealthPillDisplay',
    'applyHealthSnapshot',
    'clearHealthPollTimer',
    'shouldPollHealth',
    'getHealthPollIntervalMs',
    'refreshHealth',
    'scheduleHealthPoll',
  ];
  const timers = createFakeTimers();
  let hidden = false;
  let streaming = false;
  const fetches = [];
  const deferreds = [];

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) {
      const classes = id.endsWith('-modal') ? ['hidden'] : [];
      elements.set(id, createFakeElement(id, classes));
    }
    return elements.get(id);
  };
  ['health-pill', 'health-pill-text', 'health-restart-tag', 'config-restart-dot', 'health-modal', 'auth-modal', 'health-updated-at'].forEach(getEl);

  const state = {
    workspace: 'chat',
    viewMode: 'single',
    apiKey: '',
    authPromptDismissed: false,
    healthTimer: null,
    healthInFlight: false,
    lastHealth: null,
    lastTelemetry: null,
    healthReachable: false,
    modalities: { llm: true, vision: false, asr: false, align: false, tts: false, yolo: false },
    autoOpenedMediaOnly: false,
    initUi: { active: false, restarting: false },
    server: {
      status: 'connecting',
      maxSessions: 4,
      restartPending: false,
      authRequired: false,
      dflash2Enabled: false,
      dflash2BlockSize: 0,
      modelState: '',
      queuedRequests: 0,
      decodeTokPerS: 0,
    },
  };

  const sandbox = {
    state,
    $: getEl,
    document: { get hidden() { return hidden; } },
    window: {},
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
    t(key, vars = {}) {
      if (key === 'monPillGeneratingFmt') return `Generating ${vars.tps} tok/s`;
      if (key === 'monPillQueuedFmt') return `Queued (${vars.n})`;
      return key;
    },
    translateStatus: (s) => `status:${s}`,
    anyStreaming: () => streaming,
    apiFetch(url) {
      fetches.push(url);
      return new Promise((resolve) => deferreds.push(resolve));
    },
    fetch: () => { throw new Error('unexpected global fetch'); },
    syncReasoningEffortControl() {},
    syncDflash2TemperatureHint() {},
    updateAuthUi() {},
    updateModelUi() { sandbox.updateHealthPillDisplay(); },
    renderHealthModal() {},
    showInitOverlay() {},
    renderInitOverlay() {},
    loadModelInfo() {},
    loadServerConfig() {},
    openAuthModal() {},
    renderSingleMessages() {},
    renderConcurrentGrid() {},
    isMediaOnlyMode: () => false,
    Number,
    String,
    Boolean,
    Array,
    Date,
    Promise,
  };

  const bundle = "'use strict';\n" + fns.map((n) => extractFunctionSource(code, n)).join('\n\n') +
    '\nObject.assign(this, { ' + fns.join(', ') + ' });';
  vm.runInNewContext(bundle, sandbox, { filename: appPath });

  // 1. Topbar pill uses /health when Monitor is inactive, even if stale lastTelemetry exists
  state.workspace = 'chat';
  state.lastTelemetry = {
    state: { model_state: 'idle', queued_requests: 0 },
    speed: { decode_tok_per_s: 0 },
  };
  sandbox.applyHealthSnapshot({
    status: 'ok',
    model_state: 'generating',
    queued_requests: 0,
    decode_tok_per_s: 42.34,
    active_requests: 1,
  }, true);
  sandbox.updateHealthPillDisplay();
  assert.equal(getEl('health-pill-text').textContent, 'Generating 42.3 tok/s');
  assert.ok(getEl('health-pill').classList.contains('is-generating'));
  assert.equal(state.server.modelState, 'generating');
  assert.equal(state.server.decodeTokPerS, 42.34);

  // Reading / queued / error / idle states from /health
  sandbox.applyHealthSnapshot({ status: 'ok', model_state: 'reading', queued_requests: 0, decode_tok_per_s: 0 }, true);
  sandbox.updateHealthPillDisplay();
  assert.equal(getEl('health-pill-text').textContent, 'monPillReading');
  assert.ok(getEl('health-pill').classList.contains('is-reading'));

  sandbox.applyHealthSnapshot({ status: 'ok', model_state: 'queued', queued_requests: 3, decode_tok_per_s: 0 }, true);
  sandbox.updateHealthPillDisplay();
  assert.equal(getEl('health-pill-text').textContent, 'Queued (3)');
  assert.ok(getEl('health-pill').classList.contains('is-queued'));

  // When Monitor IS active, lastTelemetry takes precedence
  state.workspace = 'monitor';
  state.lastTelemetry = {
    state: { model_state: 'generating', queued_requests: 0 },
    speed: { decode_tok_per_s: 55.5 },
  };
  sandbox.updateHealthPillDisplay();
  assert.equal(getEl('health-pill-text').textContent, 'Generating 55.5 tok/s');

  // 2. refreshHealth in-flight guard and post-completion scheduling (idle=4000ms, streaming=1000ms)
  state.workspace = 'chat';
  streaming = false;
  const p1 = sandbox.refreshHealth();
  assert.equal(fetches.length, 1);
  assert.equal(fetches[0], '/health');
  assert.equal(timers.pending().length, 0, 'no health timer while in-flight');
  sandbox.refreshHealth(); // overlapping call must be ignored
  assert.equal(fetches.length, 1, 'healthInFlight guard must block overlapping /health');

  deferreds.shift()({ ok: true, status: 200, json: async () => ({ status: 'ok', model_state: 'idle', queued_requests: 0, decode_tok_per_s: 0 }) });
  await p1;
  assert.equal(timers.pending().length, 1);
  assert.equal(timers.pending()[0].delay, 4000, 'idle health poll interval must be 4000ms');

  // Streaming -> 1000ms
  streaming = true;
  sandbox.scheduleHealthPoll();
  assert.equal(timers.pending().length, 1);
  assert.equal(timers.pending()[0].delay, 1000, 'streaming health poll interval must be 1000ms');

  // Hidden while streaming -> paused completely (0 timers)
  hidden = true;
  sandbox.scheduleHealthPoll();
  assert.equal(timers.pending().length, 0, 'hidden streaming tab must have 0 health timers');

  // Hidden while health modal open -> paused completely (0 timers)
  getEl('health-modal').classList.remove('hidden');
  sandbox.scheduleHealthPoll();
  assert.equal(timers.pending().length, 0, 'hidden tab with health modal open must have 0 health timers');
}

(async () => {
  await testMonitorPollerGating();
  await testExtrasLogPoller();
  await testAppHealthPollerAndPill();
  console.log('All webui poller regression tests passed.');
})();
