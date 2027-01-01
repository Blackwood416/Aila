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
  const paramStart = source.indexOf('(', start);
  assert.notEqual(paramStart, -1, `Could not find opening paren for ${fnName}`);
  let parenDepth = 0;
  let paramEnd = -1;
  for (let i = paramStart; i < source.length; i++) {
    if (source[i] === '(') parenDepth++;
    else if (source[i] === ')') {
      parenDepth--;
      if (parenDepth === 0) { paramEnd = i; break; }
    }
  }
  assert.notEqual(paramEnd, -1, `Could not find closing paren for ${fnName}`);
  const braceStart = source.indexOf('{', paramEnd);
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
  let activeSelection = null;
  const fetches = [];
  const deferreds = [];

  function createDomNode(tagName, id = '', initialClasses = []) {
    const base = createFakeElement(id, initialClasses);
    const children = [];
    let html = '';
    let innerHTMLWrites = 0;
    let text = '';
    let className = initialClasses.join(' ');

    const node = Object.assign(base, {
      tagName: tagName.toUpperCase(),
      parentNode: null,
      children,
      appendChild(child) {
        if (child && child.isFragment) {
          for (const c of child.children.slice()) {
            c.parentNode = node;
            children.push(c);
          }
          child.children.length = 0;
          return child;
        }
        child.parentNode = node;
        children.push(child);
        return child;
      },
      removeChild(child) {
        const idx = children.indexOf(child);
        if (idx >= 0) {
          children.splice(idx, 1);
          child.parentNode = null;
        }
        return child;
      },
      contains(target) {
        let cur = target;
        while (cur) {
          if (cur === node) return true;
          cur = cur.parentNode;
        }
        return false;
      },
      querySelectorAll(sel) {
        if (sel === '.log-line') {
          return children.filter((c) => c.classList && c.classList.contains('log-line'));
        }
        return [];
      },
    });
    Object.defineProperties(node, {
      firstElementChild: {
        get() { return children[0] || null; },
      },
      className: {
        get() { return className; },
        set(val) {
          className = String(val || '');
          node.classList = createClassList(className.split(/\s+/).filter(Boolean));
        },
      },
      textContent: {
        get() {
          if (children.length) return children.map((c) => c.textContent).join('');
          return text;
        },
        set(val) {
          text = String(val == null ? '' : val);
          children.length = 0;
        },
      },
      innerHTML: {
        get() { return html; },
        set(val) {
          innerHTMLWrites++;
          html = String(val == null ? '' : val);
          children.length = 0;
          const lineMatches = html.match(/<div class="log-line\b[^"]*">[\s\S]*?<\/div>/g);
          if (lineMatches) {
            for (const raw of lineMatches) {
              const lineEl = createDomNode('div', '', ['log-line']);
              const plain = raw.replace(/<[^>]+>/g, '');
              lineEl.textContent = plain;
              lineEl.parentNode = node;
              children.push(lineEl);
            }
          }
        },
      },
      innerHTMLWrites: {
        get() { return innerHTMLWrites; },
      },
    });
    return node;
  }

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) {
      const classes = id.endsWith('-modal') ? ['hidden'] : [];
      elements.set(id, createDomNode('div', id, classes));
    }
    return elements.get(id);
  };
  getEl('logs-modal');
  getEl('logs-auto-checkbox').checked = true;
  getEl('logs-level-filter').value = 'info';
  getEl('logs-source-filter').value = '';
  getEl('logs-search-input').value = '';
  const logsBody = getEl('logs-body');
  logsBody.clientHeight = 300;
  logsBody.scrollHeight = 1200;
  logsBody.scrollTop = 0;
  const logsMeta = getEl('logs-meta-line');

  const sandbox = {
    window: {
      AilaI18n: {
        t: (k, params) => (params ? `${k}:${JSON.stringify(params)}` : k),
      },
      getSelection: () => activeSelection,
      addEventListener() {},
    },
    document: {
      get hidden() { return hidden; },
      getElementById: getEl,
      createElement: (tag) => createDomNode(tag),
      createDocumentFragment: () => ({
        isFragment: true,
        children: [],
        appendChild(child) {
          this.children.push(child);
          return child;
        },
      }),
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

  // Complete initial empty fetch -> renders empty placeholder once and schedules 1000ms timer
  deferreds.shift()({ ok: true, json: async () => ({ level: 'info', latest_seq: 1, entries: [] }) });
  await flushMicrotasks();
  assert.equal(timers.pending().length, 1);
  assert.equal(timers.pending()[0].delay, 1000);
  assert.equal(logsBody.innerHTMLWrites, 1, 'initial empty poll should render placeholder once');
  assert.ok(logsBody.innerHTML.includes('logsEmpty'), 'initial empty poll should display empty placeholder');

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
  assert.equal(logsBody.innerHTMLWrites, 1, 'subsequent empty poll with seq bump must not rewrite empty placeholder');

  // 4. First visible entries replace empty placeholder and scroll to bottom
  timers.fireNext();
  assert.equal(fetches.length, 3);
  deferreds.shift()({
    ok: true,
    json: async () => ({
      level: 'info',
      latest_seq: 4,
      entries: [
        { seq: 3, timestamp: '10:00:01', level: 'info', source: 'server', message: 'boot ok' },
        { seq: 4, timestamp: '10:00:02', level: 'warning', source: 'worker', message: 'warm cache' },
      ],
    }),
  });
  await flushMicrotasks();
  assert.equal(logsBody.querySelectorAll('.log-line').length, 2, 'first visible entries must be appended');
  assert.ok(!logsBody.innerHTML.includes('logsEmpty'), 'empty placeholder must be cleared before appending');
  assert.equal(logsBody.scrollTop, logsBody.scrollHeight, 'autoScroll=true must scroll to bottom on new entries');
  const writesAfterFirstEntries = logsBody.innerHTMLWrites;

  // 5. Idle empty poll with unchanged latest_seq & serverLevel must not rewrite innerHTML or snap scrollTop
  logsBody.scrollTop = 100;
  timers.fireNext();
  deferreds.shift()({ ok: true, json: async () => ({ level: 'info', latest_seq: 4, entries: [] }) });
  await flushMicrotasks();
  assert.equal(logsBody.innerHTMLWrites, writesAfterFirstEntries, 'idle empty poll must not rewrite innerHTML');
  assert.equal(logsBody.scrollTop, 100, 'idle empty poll must not reset scrollTop');

  // 6. Manual upward scroll disables autoScroll; new matching entries append incrementally without snapping scrollTop
  logsBody.scrollTop = 120;
  logsBody.dispatchEvent({ type: 'scroll' });
  timers.fireNext();
  deferreds.shift()({
    ok: true,
    json: async () => ({
      level: 'info',
      latest_seq: 6,
      entries: [
        { seq: 5, timestamp: '10:00:03', level: 'debug', source: 'server', message: 'filtered out' },
        { seq: 6, timestamp: '10:00:04', level: 'error', source: 'worker', message: 'disk slow' },
      ],
    }),
  });
  await flushMicrotasks();
  assert.equal(logsBody.innerHTMLWrites, writesAfterFirstEntries, 'incremental append must not rewrite innerHTML');
  assert.equal(logsBody.querySelectorAll('.log-line').length, 3, 'only matching new entry should be appended');
  assert.equal(logsBody.scrollTop, 120, 'manual upward scroll must preserve scrollTop on incremental append');
  assert.ok(logsMeta.textContent.includes('"shown":3') && logsMeta.textContent.includes('"seq":6'), 'meta line must reflect updated count and seq');

  // 7. Clicking #logs-bottom-btn restores autoScroll and jumps to bottom
  getEl('logs-bottom-btn').dispatchEvent({ type: 'click' });
  assert.equal(logsBody.scrollTop, logsBody.scrollHeight, '#logs-bottom-btn must scroll to bottom');

  // Subsequent incremental append auto-scrolls again
  logsBody.scrollHeight = 1400;
  timers.fireNext();
  deferreds.shift()({
    ok: true,
    json: async () => ({
      level: 'info',
      latest_seq: 7,
      entries: [
        { seq: 7, timestamp: '10:00:05', level: 'info', source: 'server', message: 'ready' },
      ],
    }),
  });
  await flushMicrotasks();
  assert.equal(logsBody.innerHTMLWrites, writesAfterFirstEntries, 'incremental append after bottom-btn must not rewrite innerHTML');
  assert.equal(logsBody.querySelectorAll('.log-line').length, 4);
  assert.equal(logsBody.scrollTop, 1400, 'autoScroll restored by #logs-bottom-btn must follow new entries');

  // 8. Active text selection inside #logs-body prevents scrollTop reset and defers full render on seq reset
  const selectedLine = logsBody.querySelectorAll('.log-line')[1];
  activeSelection = {
    isCollapsed: false,
    rangeCount: 1,
    anchorNode: selectedLine,
    focusNode: selectedLine,
  };
  logsBody.scrollTop = 450;
  logsBody.scrollHeight = 1600;
  timers.fireNext();
  deferreds.shift()({
    ok: true,
    json: async () => ({
      level: 'info',
      latest_seq: 8,
      entries: [
        { seq: 8, timestamp: '10:00:06', level: 'info', source: 'server', message: 'while selected' },
      ],
    }),
  });
  await flushMicrotasks();
  assert.equal(logsBody.innerHTMLWrites, writesAfterFirstEntries, 'active selection must prevent innerHTML rewrite');
  assert.equal(logsBody.scrollTop, 450, 'active selection must prevent scrollTop reset even when autoScroll=true');
  assert.equal(logsBody.querySelectorAll('.log-line').length, 5);

  // Sequence reset while selection is active defers full render until selection clears
  timers.fireNext();
  deferreds.shift()({
    ok: true,
    json: async () => ({
      level: 'info',
      latest_seq: 1,
      entries: [
        { seq: 1, timestamp: '10:01:00', level: 'info', source: 'server', message: 'restarted' },
      ],
    }),
  });
  await flushMicrotasks();
  assert.equal(logsBody.innerHTMLWrites, writesAfterFirstEntries, 'seq reset during active selection must defer innerHTML replacement');

  // Clearing selection flushes deferred full render on next poll
  activeSelection = { isCollapsed: true, rangeCount: 0 };
  timers.fireNext();
  deferreds.shift()({ ok: true, json: async () => ({ level: 'info', latest_seq: 1, entries: [] }) });
  await flushMicrotasks();
  assert.equal(logsBody.innerHTMLWrites, writesAfterFirstEntries + 1, 'deferred full render must flush once selection clears');
  assert.equal(logsBody.querySelectorAll('.log-line').length, 1);
  assert.ok(logsBody.querySelectorAll('.log-line')[0].textContent.includes('restarted'));

  // 9. Filter change, search input, clear button, and onLangChange trigger full re-renders
  const writesBeforeFilters = logsBody.innerHTMLWrites;
  getEl('logs-search-input').value = 'nope';
  getEl('logs-search-input').dispatchEvent({ type: 'input' });
  assert.equal(logsBody.innerHTMLWrites, writesBeforeFilters + 1, 'search input must trigger full re-render');
  assert.ok(logsBody.innerHTML.includes('logsEmpty'));

  getEl('logs-search-input').value = '';
  getEl('logs-search-input').dispatchEvent({ type: 'input' });
  assert.equal(logsBody.innerHTMLWrites, writesBeforeFilters + 2, 'clearing search must trigger full re-render');
  assert.equal(logsBody.querySelectorAll('.log-line').length, 1);

  extras.onLangChange();
  assert.equal(logsBody.innerHTMLWrites, writesBeforeFilters + 3, 'onLangChange must trigger full re-render when modal open');

  // 10. Trimming past 500 entries removes leading DOM nodes incrementally without rewriting innerHTML
  const batch500 = [];
  for (let i = 2; i <= 500; i++) {
    batch500.push({ seq: i, timestamp: '10:02:00', level: 'info', source: 'server', message: 'line ' + i });
  }
  timers.fireNext();
  deferreds.shift()({ ok: true, json: async () => ({ level: 'info', latest_seq: 500, entries: batch500 }) });
  await flushMicrotasks();
  assert.equal(logsBody.querySelectorAll('.log-line').length, 500);
  const writesAt500 = logsBody.innerHTMLWrites;

  timers.fireNext();
  deferreds.shift()({
    ok: true,
    json: async () => ({
      level: 'info',
      latest_seq: 502,
      entries: [
        { seq: 501, timestamp: '10:02:01', level: 'info', source: 'server', message: 'line 501' },
        { seq: 502, timestamp: '10:02:02', level: 'info', source: 'server', message: 'line 502' },
      ],
    }),
  });
  await flushMicrotasks();
  assert.equal(logsBody.innerHTMLWrites, writesAt500, 'trimming past 500 entries must remove leading nodes without innerHTML rewrite');
  assert.equal(logsBody.querySelectorAll('.log-line').length, 500, 'DOM line count must stay capped at 500');
  assert.ok(logsBody.querySelectorAll('.log-line')[0].textContent.includes('line 3'), 'oldest 2 lines must be trimmed');
  assert.ok(logsBody.querySelectorAll('.log-line')[499].textContent.includes('line 502'), 'newest line must be appended');

  // 11. Clear button performs full render and hides prior entries
  getEl('logs-clear-btn').dispatchEvent({ type: 'click' });
  assert.equal(logsBody.innerHTMLWrites, writesAt500 + 1, '#logs-clear-btn must trigger full re-render');
  assert.ok(logsBody.innerHTML.includes('logsEmpty'));

  // 12. Closing modal clears timer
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

async function testRenderPendingImagesDirtyCheck() {
  const code = fs.readFileSync(appPath, 'utf8');
  const fns = ['renderPendingImages', 'updateComposerVisionUi'];
  let mediaOnly = false;

  const elements = new Map();
  let stripInnerHtml = '';
  let stripInnerHtmlWrites = 0;
  const strip = createFakeElement('composer-images', ['hidden']);
  Object.defineProperty(strip, 'innerHTML', {
    get() { return stripInnerHtml; },
    set(val) {
      stripInnerHtmlWrites++;
      stripInnerHtml = String(val == null ? '' : val);
    },
  });
  elements.set('composer-images', strip);
  elements.set('vision-badge', createFakeElement('vision-badge', ['hidden']));
  elements.set('attach-img-btn', createFakeElement('attach-img-btn', ['hidden']));

  const state = {
    modalities: { llm: true, vision: true, asr: false, align: false, tts: false, yolo: false },
    pendingImages: [
      { dataUrl: 'data:image/png;base64,AAA111', name: 'first.png' },
      { dataUrl: 'data:image/png;base64,BBB222', name: 'second.png' },
    ],
    pendingImagesRender: null,
    editIndex: null,
  };

  const sandbox = {
    state,
    $: (id) => elements.get(id) || null,
    isMediaOnlyMode: () => mediaOnly,
    esc: (s) => String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'),
    Boolean,
    Array,
    String,
  };

  const bundle = "'use strict';\n" + fns.map((n) => extractFunctionSource(code, n)).join('\n\n') +
    '\nObject.assign(this, { ' + fns.join(', ') + ' });';
  vm.runInNewContext(bundle, sandbox, { filename: appPath });

  // 1. 20 unchanged health ticks perform 1 initial write and 0 subsequent writes
  for (let i = 0; i < 20; i++) {
    sandbox.updateComposerVisionUi();
  }
  assert.equal(stripInnerHtmlWrites, 1, '20 unchanged health ticks must write #composer-images.innerHTML only once');
  assert.equal(strip.classList.contains('hidden'), false);
  assert.ok(strip.innerHTML.includes('AAA111') && strip.innerHTML.includes('BBB222'));

  // 2. Adding a pending image updates immediately
  state.pendingImages.push({ dataUrl: 'data:image/png;base64,CCC333', name: 'third.png' });
  sandbox.renderPendingImages();
  assert.equal(stripInnerHtmlWrites, 2, 'adding a pending image must rebuild #composer-images');
  assert.ok(strip.innerHTML.includes('CCC333'));

  // 3. Removing a pending image updates immediately
  state.pendingImages.splice(0, 1);
  sandbox.renderPendingImages();
  assert.equal(stripInnerHtmlWrites, 3, 'removing a pending image must rebuild #composer-images');
  assert.ok(!strip.innerHTML.includes('AAA111') && strip.innerHTML.includes('BBB222'));

  // 4. Disabling vision hides and clears strip; subsequent unchanged ticks do 0 writes
  state.modalities.vision = false;
  sandbox.updateComposerVisionUi();
  assert.equal(stripInnerHtmlWrites, 4, 'disabling vision must clear #composer-images');
  assert.equal(strip.classList.contains('hidden'), true);
  assert.equal(strip.innerHTML, '');
  for (let i = 0; i < 5; i++) {
    sandbox.updateComposerVisionUi();
  }
  assert.equal(stripInnerHtmlWrites, 4, 'unchanged hidden ticks must not rewrite #composer-images');

  // 5. Re-enabling vision restores thumbnails immediately
  state.modalities.vision = true;
  sandbox.updateComposerVisionUi();
  assert.equal(stripInnerHtmlWrites, 5, 're-enabling vision must restore #composer-images');
  assert.equal(strip.classList.contains('hidden'), false);

  // 6. Toggling media-only mode hides then restores thumbnails
  mediaOnly = true;
  sandbox.updateComposerVisionUi();
  assert.equal(stripInnerHtmlWrites, 6, 'entering media-only mode must clear #composer-images');
  assert.equal(strip.classList.contains('hidden'), true);

  mediaOnly = false;
  sandbox.updateComposerVisionUi();
  assert.equal(stripInnerHtmlWrites, 7, 'leaving media-only mode must restore #composer-images');
  assert.equal(strip.classList.contains('hidden'), false);

  // 7. Clearing pending images hides and clears strip
  state.pendingImages = [];
  sandbox.renderPendingImages();
  assert.equal(stripInnerHtmlWrites, 8, 'clearing pending images must clear #composer-images');
  assert.equal(strip.classList.contains('hidden'), true);
  assert.equal(strip.innerHTML, '');
}

async function testExtrasOnHealthUpdateSinglePillUpdate() {
  const code = fs.readFileSync(extrasPath, 'utf8');
  const elements = new Map();

  function createTrackedEl(id, initialClasses = []) {
    const el = createFakeElement(id, initialClasses);
    let html = '';
    let writes = 0;
    Object.defineProperties(el, {
      innerHTML: {
        get() { return html; },
        set(val) {
          writes++;
          html = String(val == null ? '' : val);
        },
      },
      innerHTMLWrites: {
        get() { return writes; },
      },
    });
    return el;
  }

  const getEl = (id) => {
    if (!elements.has(id)) {
      const classes = id.endsWith('-modal') ? ['hidden'] : [];
      elements.set(id, createTrackedEl(id, classes));
    }
    return elements.get(id);
  };

  // Open #media-modal
  getEl('media-modal').classList.remove('hidden');
  const pillsEl = getEl('media-status-pills');
  const bodyEl = getEl('media-lab-body');

  const sandbox = {
    window: {
      AilaI18n: { t: (k) => k },
      addEventListener() {},
    },
    document: {
      hidden: false,
      activeElement: null,
      getElementById: getEl,
      querySelectorAll: () => [],
      addEventListener() {},
    },
    setTimeout,
    clearTimeout,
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

  // 1. Initial health tick with Media Lab open writes pills exactly once
  extras.onHealthUpdate({
    modalities: { asr: true, align: false, tts: true, yolo: false },
    tts_backend: 'qwen3_tts',
  });
  assert.equal(pillsEl.innerHTMLWrites, 1, 'onHealthUpdate with Media Lab open must update status pills exactly once');

  // 2. Repeated unchanged health ticks each update status pills exactly once
  for (let i = 0; i < 5; i++) {
    extras.onHealthUpdate({
      modalities: { asr: true, align: false, tts: true, yolo: false },
      tts_backend: 'qwen3_tts',
    });
  }
  assert.equal(pillsEl.innerHTMLWrites, 6, '5 subsequent health ticks must trigger exactly 5 pill updates');

  // 3. Engine change triggers renderMediaLab(true) while still updating status pills only once
  const bodyWritesBefore = bodyEl.innerHTMLWrites;
  extras.onHealthUpdate({
    modalities: { asr: true, align: false, tts: true, yolo: false },
    tts_backend: 'voxcpm2',
  });
  assert.equal(pillsEl.innerHTMLWrites, 7, 'ttsEngine change must still update status pills exactly once');
  assert.equal(bodyEl.innerHTMLWrites, bodyWritesBefore + 1, 'ttsEngine change must preserve renderMediaLab(true)');
}

async function testInitLogSequentialPoller() {
  const code = fs.readFileSync(appPath, 'utf8');
  const fns = [
    'clearInitLogPollTimer',
    'abortInitLogPoll',
    'resetInitLogState',
    'shouldPollInitLogs',
    'scheduleInitLogPoll',
    'pollInitLogs',
    'handleInitLogVisibilityChange',
    'showInitOverlay',
  ];
  const timers = createFakeTimers();
  let hidden = false;
  const requests = [];
  const controllers = [];
  let inFlight = 0;
  let maxInFlight = 0;

  class FakeAbortController {
    constructor() {
      this.signal = {
        aborted: false,
        listeners: [],
        addEventListener(type, fn) {
          if (type === 'abort') this.listeners.push(fn);
        },
      };
      controllers.push(this);
    }
    abort() {
      if (this.signal.aborted) return;
      this.signal.aborted = true;
      for (const fn of this.signal.listeners) fn();
    }
  }

  let boxHtml = '';
  let boxWrites = 0;
  const box = createFakeElement('init-logs-box');
  box.scrollHeight = 500;
  Object.defineProperty(box, 'innerHTML', {
    get() { return boxHtml; },
    set(val) {
      boxWrites++;
      boxHtml = String(val == null ? '' : val);
    },
  });
  const overlay = createFakeElement('init-overlay', ['hidden']);
  const elements = new Map([
    ['init-overlay', overlay],
    ['init-logs-box', box],
  ]);

  const state = {
    lastHealth: null,
    initUi: {
      active: false,
      restarting: false,
      targetUrl: '',
      logTimer: null,
      logInFlight: false,
      logAbortController: null,
      logRequestSeq: 0,
      logLatestSeq: 0,
      logEntries: [],
      logHasRendered: false,
      pollTimer: null,
    },
  };

  const sandbox = {
    state,
    $: (id) => elements.get(id) || null,
    document: { get hidden() { return hidden; } },
    window: {
      AilaExtras: {
        renderLogLinesHtml: (entries) => entries.map((e) => `<div class="log-line">${e.seq}:${e.message}</div>`).join(''),
      },
    },
    AbortController: FakeAbortController,
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
    setInterval: () => { throw new Error('pollInitLogs must not use setInterval'); },
    clearInterval: () => { throw new Error('pollInitLogs must not use clearInterval'); },
    t: (k) => k,
    esc: (s) => String(s == null ? '' : s),
    renderInitOverlay() {},
    apiFetch(url, init = {}) {
      inFlight++;
      if (inFlight > maxInFlight) maxInFlight = inFlight;
      return new Promise((resolve, reject) => {
        const req = { url, init, settled: false };
        const settle = (fn, val) => {
          if (req.settled) return;
          req.settled = true;
          inFlight--;
          fn(val);
        };
        req.resolve = (resp) => settle(resolve, resp);
        req.reject = (err) => settle(reject, err);
        if (init && init.signal) {
          if (init.signal.aborted) {
            req.reject(new Error('AbortError'));
          } else {
            init.signal.addEventListener('abort', () => req.reject(new Error('AbortError')));
          }
        }
        requests.push(req);
      });
    },
    encodeURIComponent,
    Number,
    String,
    Boolean,
    Array,
    Promise,
  };

  const bundle = "'use strict';\n" + fns.map((n) => extractFunctionSource(code, n)).join('\n\n') +
    '\nObject.assign(this, { ' + fns.join(', ') + ' });';
  vm.runInNewContext(bundle, sandbox, { filename: appPath });

  // 1. Opening init overlay starts 1 request with since=0, skipAuthPrompt, and AbortController signal
  sandbox.showInitOverlay(true);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, '/api/logs?since=0&limit=25');
  assert.equal(requests[0].init.skipAuthPrompt, true);
  assert.equal(requests[0].init.signal, controllers[0].signal);
  assert.equal(timers.pending().length, 0, 'no timer scheduled while init log fetch is in-flight');

  // Overlapping calls while slow response is in-flight must not start another request
  sandbox.pollInitLogs();
  sandbox.showInitOverlay(true);
  assert.equal(requests.length, 1, 'in-flight guard must keep at most 1 /api/logs request active');

  // Complete request #1 -> renders 2 lines and schedules 800ms sequential timeout
  requests[0].resolve({
    ok: true,
    json: async () => ({
      latest_seq: 5,
      entries: [
        { seq: 4, message: 'boot' },
        { seq: 5, message: 'load' },
      ],
    }),
  });
  await flushMicrotasks();
  assert.equal(boxWrites, 1);
  assert.ok(box.innerHTML.includes('4:boot') && box.innerHTML.includes('5:load'));
  assert.equal(box.scrollTop, box.scrollHeight);
  assert.equal(timers.pending().length, 1);
  assert.equal(timers.pending()[0].type, 'timeout');
  assert.equal(timers.pending()[0].delay, 800);

  // 2. Next sequential poll advances since=5; empty response does not rewrite #init-logs-box
  timers.fireNext();
  assert.equal(requests.length, 2);
  assert.equal(requests[1].url, '/api/logs?since=5&limit=25');
  requests[1].resolve({ ok: true, json: async () => ({ latest_seq: 5, entries: [] }) });
  await flushMicrotasks();
  assert.equal(boxWrites, 1, 'empty init log poll must not rewrite #init-logs-box.innerHTML');

  // 3. Buffer stays bounded to 25 entries
  timers.fireNext();
  assert.equal(requests.length, 3);
  const batch30 = [];
  for (let s = 6; s <= 35; s++) batch30.push({ seq: s, message: 'line-' + s });
  requests[2].resolve({ ok: true, json: async () => ({ latest_seq: 35, entries: batch30 }) });
  await flushMicrotasks();
  assert.equal(state.initUi.logEntries.length, 25, 'init log buffer must be capped at 25 entries');
  assert.equal(state.initUi.logEntries[0].seq, 11);
  assert.equal(state.initUi.logEntries[24].seq, 35);
  assert.equal(boxWrites, 2);

  // 4. Smaller latest_seq after server restart resets buffer and cursor
  timers.fireNext();
  assert.equal(requests.length, 4);
  assert.equal(requests[3].url, '/api/logs?since=35&limit=25');
  requests[3].resolve({
    ok: true,
    json: async () => ({
      latest_seq: 2,
      entries: [
        { seq: 1, message: 'restarted-1' },
        { seq: 2, message: 'restarted-2' },
      ],
    }),
  });
  await flushMicrotasks();
  assert.equal(state.initUi.logLatestSeq, 2);
  assert.equal(state.initUi.logEntries.length, 2);
  assert.ok(!box.innerHTML.includes('line-35') && box.innerHTML.includes('restarted-2'));

  // 5. Hiding tab aborts in-flight request and pauses polling; returning to visible resumes immediately
  timers.fireNext();
  assert.equal(requests.length, 5);
  assert.equal(requests[4].url, '/api/logs?since=2&limit=25');
  const ctrlBeforeHide = controllers[controllers.length - 1];
  hidden = true;
  sandbox.handleInitLogVisibilityChange();
  assert.equal(ctrlBeforeHide.signal.aborted, true, 'hiding tab must abort in-flight init log fetch');
  await flushMicrotasks();
  assert.equal(timers.pending().length, 0, 'hidden tab must not schedule init log timers');

  hidden = false;
  sandbox.handleInitLogVisibilityChange();
  assert.equal(requests.length, 6, 'visible tab must resume init log polling immediately');
  assert.equal(requests[5].url, '/api/logs?since=2&limit=25');

  // 6. Entering restarting mode aborts in-flight fetch and resets buffer/cursor
  const ctrlBeforeRestart = controllers[controllers.length - 1];
  sandbox.showInitOverlay(true, { restarting: true });
  assert.equal(ctrlBeforeRestart.signal.aborted, true, 'restarting mode must abort in-flight init log fetch');
  await flushMicrotasks();
  assert.equal(timers.pending().length, 0);
  assert.equal(state.initUi.logLatestSeq, 0);
  assert.equal(state.initUi.logEntries.length, 0);

  // 7. Re-entering fresh init session starts from since=0, and closing overlay aborts active AbortController
  sandbox.showInitOverlay(true);
  assert.equal(requests.length, 7);
  assert.equal(requests[6].url, '/api/logs?since=0&limit=25');
  const ctrlBeforeClose = controllers[controllers.length - 1];
  sandbox.showInitOverlay(false);
  assert.equal(ctrlBeforeClose.signal.aborted, true, 'showInitOverlay(false) must abort active AbortController');
  await flushMicrotasks();
  assert.equal(timers.pending().length, 0, 'closing init overlay must leave 0 pending timers');
  assert.equal(maxInFlight, 1, 'at most 1 /api/logs request may be in-flight at any time');
}

async function testWorkspaceAwareHealthPolling() {
  const code = fs.readFileSync(appPath, 'utf8');
  const fns = [
    'setWorkspace',
    'updateHealthPillDisplay',
    'applyHealthSnapshot',
    'clearHealthPollTimer',
    'shouldPollHealth',
    'getHealthPollIntervalMs',
    'refreshHealth',
    'scheduleHealthPoll',
    'openHealthModal',
  ];
  const timers = createFakeTimers();
  let hidden = false;
  let streaming = false;
  let monitorActive = false;
  let monitorFallback = false;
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
      status: 'ok',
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
    window: {
      AilaMonitor: {
        setActive(v) { monitorActive = Boolean(v); },
        isFallback() { return monitorFallback; },
      },
    },
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
    t: (k) => k,
    translateStatus: (s) => `status:${s}`,
    anyStreaming: () => streaming,
    apiFetch(url) {
      fetches.push(url);
      return new Promise((resolve) => deferreds.push(resolve));
    },
    fetch: () => { throw new Error('unexpected global fetch'); },
    renderViewToggle() {},
    updateBackdrop() {},
    cancelChatMicRecording() {},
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

  // Start in Chat with an active health poll timer
  sandbox.scheduleHealthPoll();
  assert.equal(timers.pending().length, 1, 'Chat workspace should schedule /health polling');
  assert.notEqual(state.healthTimer, null);

  // 1. Switch to Monitor while healthy & modal closed -> clears healthTimer and emits 0 /health polls
  sandbox.setWorkspace('monitor');
  assert.equal(monitorActive, true, 'Monitor should be activated');
  assert.equal(state.healthTimer, null, 'setWorkspace(monitor) must clear state.healthTimer');
  assert.equal(timers.pending().length, 0, 'Monitor workspace must have 0 pending /health timers');
  assert.equal(sandbox.shouldPollHealth(), false, 'shouldPollHealth must be false in healthy Monitor');
  assert.equal(fetches.length, 0, 'switching to Monitor must emit 0 /health polls');

  // 2. Opening #health-modal while in Monitor immediately fetches /health and resumes polling
  sandbox.openHealthModal(true);
  assert.equal(fetches.length, 1, 'opening #health-modal must immediately fetch /health');
  assert.equal(fetches[0], '/health');
  deferreds.shift()({ ok: true, status: 200, json: async () => ({ status: 'ok', model_state: 'idle' }) });
  await flushMicrotasks();
  assert.equal(timers.pending().length, 1, 'open #health-modal in Monitor must schedule /health polling');
  assert.equal(timers.pending()[0].delay, 1000);

  // 3. Closing #health-modal pauses /health polling again
  sandbox.openHealthModal(false);
  assert.equal(state.healthTimer, null, 'closing #health-modal in Monitor must clear state.healthTimer');
  assert.equal(timers.pending().length, 0, 'closing #health-modal in Monitor must pause /health polling');

  // 4. Telemetry fallback mode enables /health polling in Monitor
  monitorFallback = true;
  assert.equal(sandbox.shouldPollHealth(), true, 'fallback mode must allow /health polling in Monitor');
  sandbox.scheduleHealthPoll();
  assert.equal(timers.pending().length, 1, 'fallback mode must schedule /health timer');
  monitorFallback = false;
  sandbox.scheduleHealthPoll();
  assert.equal(timers.pending().length, 0, 'exiting fallback mode must pause /health timer');

  // 5. initUi.active enables /health polling in Monitor
  state.initUi.active = true;
  assert.equal(sandbox.shouldPollHealth(), true, 'initUi.active must allow /health polling in Monitor');
  state.initUi.active = false;
  assert.equal(sandbox.shouldPollHealth(), false);

  // 6. Switching from Monitor back to Chat triggers immediate refreshHealth and resumes polling
  sandbox.setWorkspace('chat');
  assert.equal(monitorActive, false, 'Monitor should be deactivated');
  assert.equal(fetches.length, 2, 'switching from Monitor back to Chat must immediately call refreshHealth');
  assert.equal(fetches[1], '/health');
  deferreds.shift()({ ok: true, status: 200, json: async () => ({ status: 'ok', model_state: 'idle' }) });
  await flushMicrotasks();
  assert.equal(timers.pending().length, 1, 'Chat workspace must resume /health polling after refreshHealth');
  assert.equal(timers.pending()[0].delay, 4000);
}

async function testMonitorTelemetryFallbackAndErrorStates() {
  const code = fs.readFileSync(monitorPath, 'utf8');
  const timers = createFakeTimers();
  const requests = [];
  const telemetryUpdates = [];
  let healthSnapshot = { status: 'ok', model: 'fallback-model', active_requests: 0, max_sessions: 2 };

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) {
      const initialClasses = (id === 'mon-fallback-banner' || id === 'mon-state-error-msg') ? ['hidden'] : [];
      elements.set(id, createFakeElement(id, initialClasses));
    }
    return elements.get(id);
  };

  const statePills = ['idle', 'reading', 'generating', 'queued', 'error'].map((st) => {
    const el = createFakeElement(`pill-${st}`);
    el.dataset.state = st;
    return el;
  });
  const pillsWrap = getEl('mon-state-pills');
  pillsWrap.querySelectorAll = (sel) => (sel === '.mon-state-pill' ? statePills : []);

  const activePillState = () => {
    const active = statePills.filter((p) => p.classList.contains('is-active')).map((p) => p.dataset.state);
    return active.length === 1 ? active[0] : active.join(',');
  };

  const sandbox = {
    window: {
      AilaI18n: { t: (k, vars) => (vars ? `${k}:${JSON.stringify(vars)}` : k) },
      AilaAuth: {
        apiFetch(url, init = {}) {
          return new Promise((resolve, reject) => {
            requests.push({ url, init, resolve, reject });
          });
        },
      },
      addEventListener() {},
      devicePixelRatio: 1,
    },
    document: {
      hidden: false,
      getElementById: getEl,
      documentElement: { getAttribute: () => 'dark' },
      addEventListener() {},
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
  monApi.init({
    onTelemetryUpdate(data) { telemetryUpdates.push(data); },
    getLastHealth: () => healthSnapshot,
    isStreaming: () => false,
  });

  // 1. First-load network outage (mon.lastData === null) shows error state without throwing or synthesizing fallback
  monApi.setActive(true);
  assert.equal(requests.length, 1);
  requests.shift().reject(new Error('network down'));
  await flushMicrotasks();
  assert.equal(monApi.isFallback(), false, 'network outage must not enter fallback mode');
  assert.equal(monApi.getLastTelemetry(), null, 'first-load outage must not synthesize lastData from health');
  assert.equal(telemetryUpdates.length, 0, 'network outage must not emit synthesized telemetry updates');
  assert.equal(getEl('mon-fallback-banner').classList.contains('hidden'), true, '#mon-fallback-banner must stay hidden on outage');
  assert.equal(activePillState(), 'error', 'error pill must be active on first-load outage');
  assert.equal(getEl('mon-state-error-msg').classList.contains('hidden'), false, '#mon-state-error-msg must be visible on outage');
  assert.equal(getEl('mon-state-error-msg').textContent, 'monErrTelemetryOffline');

  // 2. Recovery on next successful /api/telemetry clears error and populates history
  timers.fireNext();
  const healthyPayload = {
    uptime_s: 120,
    model: { id: 'qwen3-test', max_sessions: 2 },
    state: { model_state: 'idle', error_message: '' },
    speed: { decode_tok_per_s: 0, last_decode_tok_per_s: 45.2 },
    hardware: {},
    engine: { is_moe: false },
    history: { decode_tps: [42.1, 45.2], gpu_load_pct: [50, 60] },
    slots: [],
    workers: [],
    recent_requests: [],
  };
  requests.shift().resolve({ ok: true, status: 200, json: async () => healthyPayload });
  await flushMicrotasks();
  assert.equal(activePillState(), 'idle', 'successful poll must restore idle pill');
  assert.equal(getEl('mon-state-error-msg').classList.contains('hidden'), true, 'successful poll must hide error message');
  assert.deepEqual(monApi.getLastTelemetry().history.decode_tps, [42.1, 45.2]);
  assert.equal(telemetryUpdates.length, 1);

  // 3. Network outage after healthy poll preserves prior history and shows error state
  timers.fireNext();
  requests.shift().reject(new Error('ECONNREFUSED'));
  await flushMicrotasks();
  assert.equal(monApi.isFallback(), false);
  assert.equal(activePillState(), 'error');
  assert.equal(getEl('mon-fallback-banner').classList.contains('hidden'), true);
  assert.equal(getEl('mon-state-error-msg').textContent, 'monErrTelemetryOffline');
  assert.deepEqual(monApi.getLastTelemetry().history.decode_tps, [42.1, 45.2], 'outage must preserve prior decode_tps history');
  assert.equal(monApi.getLastTelemetry().uptime_s, 120, 'outage must preserve prior uptime');
  assert.equal(telemetryUpdates.length, 1, 'outage must not emit stale telemetry update');

  // 4. HTTP 503 preserves history and shows HTTP error (no fallback)
  timers.fireNext();
  requests.shift().resolve({ ok: false, status: 503 });
  await flushMicrotasks();
  assert.equal(monApi.isFallback(), false, 'HTTP 503 must not trigger /health fallback');
  assert.equal(activePillState(), 'error');
  assert.equal(getEl('mon-fallback-banner').classList.contains('hidden'), true);
  assert.ok(getEl('mon-state-error-msg').textContent.includes('monErrTelemetryHttpFmt'));
  assert.ok(getEl('mon-state-error-msg').textContent.includes('503'));
  assert.deepEqual(monApi.getLastTelemetry().history.decode_tps, [42.1, 45.2]);

  // 5. HTTP 401 and 403 preserve history and show auth error (no fallback)
  for (const status of [401, 403]) {
    timers.fireNext();
    requests.shift().resolve({ ok: false, status });
    await flushMicrotasks();
    assert.equal(monApi.isFallback(), false, `HTTP ${status} must not trigger /health fallback`);
    assert.equal(activePillState(), 'error');
    assert.equal(getEl('mon-fallback-banner').classList.contains('hidden'), true);
    assert.ok(getEl('mon-state-error-msg').textContent.includes('monErrTelemetryAuthFmt'));
    assert.ok(getEl('mon-state-error-msg').textContent.includes(String(status)));
    assert.deepEqual(monApi.getLastTelemetry().history.decode_tps, [42.1, 45.2]);
  }

  // 6. HTTP 404 with null health does NOT synthesize fallback
  healthSnapshot = null;
  timers.fireNext();
  requests.shift().resolve({ ok: false, status: 404 });
  await flushMicrotasks();
  assert.equal(monApi.isFallback(), false, 'HTTP 404 with null getLastHealth() must not enter fallback');
  assert.equal(activePillState(), 'error');
  assert.equal(getEl('mon-fallback-banner').classList.contains('hidden'), true);
  assert.deepEqual(monApi.getLastTelemetry().history.decode_tps, [42.1, 45.2]);

  // 7. HTTP 404 with reachable health DOES trigger /health fallback
  healthSnapshot = { status: 'ok', model: 'fallback-model', active_requests: 0, max_sessions: 2 };
  timers.fireNext();
  requests.shift().resolve({ ok: false, status: 404 });
  await flushMicrotasks();
  assert.equal(monApi.isFallback(), true, 'HTTP 404 with reachable health must enter fallback mode');
  assert.equal(getEl('mon-fallback-banner').classList.contains('hidden'), false, '#mon-fallback-banner must be visible on 404 fallback');
  assert.equal(activePillState(), 'idle');
  assert.equal(getEl('mon-state-error-msg').classList.contains('hidden'), true);
  assert.equal(monApi.getLastTelemetry().model.id, 'fallback-model');
}

async function testMonitorAbortAndGenerationGuard() {
  const code = fs.readFileSync(monitorPath, 'utf8');
  const timers = createFakeTimers();
  const docListeners = new Map();
  let hidden = false;
  const requests = [];
  const controllers = [];
  const telemetryUpdates = [];

  class FakeAbortController {
    constructor() {
      this.signal = { aborted: false };
      controllers.push(this);
    }
    abort() {
      this.signal.aborted = true;
    }
  }

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) elements.set(id, createFakeElement(id));
    return elements.get(id);
  };

  const sandbox = {
    window: {
      AilaI18n: { t: (k) => k },
      AilaAuth: {
        apiFetch(url, init = {}) {
          return new Promise((resolve, reject) => {
            requests.push({ url, init, resolve, reject });
          });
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
    AbortController: FakeAbortController,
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
  monApi.init({
    onTelemetryUpdate(data) { telemetryUpdates.push(data); },
    getLastHealth: () => null,
    isStreaming: () => false,
  });

  // 1. setActive(false) aborts in-flight request and ignores late resolution
  monApi.setActive(true);
  assert.equal(requests.length, 1);
  assert.equal(controllers.length, 1);
  assert.equal(requests[0].init.signal, controllers[0].signal);

  monApi.setActive(false);
  assert.equal(controllers[0].signal.aborted, true, 'setActive(false) must abort in-flight telemetry fetch');

  // Even if the underlying fetch resolves late despite abort, state must not mutate
  requests.shift().resolve({
    ok: true,
    status: 200,
    json: async () => ({ uptime_s: 999, state: { model_state: 'idle' }, speed: {}, hardware: {}, engine: {}, history: {}, slots: [], workers: [], recent_requests: [] }),
  });
  await flushMicrotasks();
  assert.equal(monApi.getLastTelemetry(), null, 'late response after setActive(false) must not update lastData');
  assert.equal(telemetryUpdates.length, 0, 'late response after setActive(false) must not invoke onTelemetryUpdate');
  assert.equal(timers.pending().length, 0, 'late response after setActive(false) must not schedule a timer');

  // 2. Hidden tab aborts in-flight request and blocks late resolution
  monApi.setActive(true);
  assert.equal(requests.length, 1);
  assert.equal(controllers.length, 2);
  hidden = true;
  for (const fn of (docListeners.get('visibilitychange') || [])) fn();
  assert.equal(controllers[1].signal.aborted, true, 'hiding tab must abort in-flight telemetry fetch');
  requests.shift().resolve({
    ok: true,
    status: 200,
    json: async () => ({ uptime_s: 888, state: { model_state: 'idle' }, speed: {}, hardware: {}, engine: {}, history: {}, slots: [], workers: [], recent_requests: [] }),
  });
  await flushMicrotasks();
  assert.equal(monApi.getLastTelemetry(), null, 'late response after tab hide must not update lastData');
  assert.equal(telemetryUpdates.length, 0, 'late response after tab hide must not invoke onTelemetryUpdate');
  assert.equal(timers.pending().length, 0, 'hidden tab must not schedule a timer');
}

async function testMonitorSlotLockErrorAndPendingRefresh() {
  const code = fs.readFileSync(monitorPath, 'utf8');
  const timers = createFakeTimers();
  const requests = [];
  const toasts = [];

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) {
      const initialClasses = id === 'mon-state-error-msg' ? ['hidden'] : [];
      elements.set(id, createFakeElement(id, initialClasses));
    }
    return elements.get(id);
  };

  const sandbox = {
    window: {
      AilaI18n: { t: (k, vars) => (vars ? `${k}:${JSON.stringify(vars)}` : k) },
      AilaAuth: {
        apiFetch(url, init = {}) {
          return new Promise((resolve, reject) => {
            requests.push({ url, init, resolve, reject });
          });
        },
      },
      addEventListener() {},
      devicePixelRatio: 1,
    },
    document: {
      hidden: false,
      getElementById: getEl,
      documentElement: { getAttribute: () => 'dark' },
      addEventListener() {},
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
  monApi.init({
    onTelemetryUpdate() {},
    getLastHealth: () => null,
    isStreaming: () => false,
    showToast(msg, kind, ms) { toasts.push({ msg, kind, ms }); },
  });

  // Start an in-flight telemetry poll
  monApi.setActive(true);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, '/api/telemetry');

  // Click a slot lock button while telemetry poll #1 is still in flight
  const fakeBtn = createFakeElement('lock-btn');
  fakeBtn.getAttribute = (attr) => (attr === 'data-session-id' ? '42' : (attr === 'data-locked' ? '0' : ''));
  fakeBtn.closest = (sel) => (sel === '.mon-slot-lock-btn' ? fakeBtn : null);

  getEl('mon-slots-grid').dispatchEvent({ type: 'click', target: fakeBtn });
  assert.equal(requests.length, 2, 'clicking slot lock button must POST /api/cache/lock');
  assert.equal(requests[1].url, '/api/cache/lock');

  // Fail /api/cache/lock with HTTP 500
  requests[1].resolve({
    ok: false,
    status: 500,
    json: async () => ({ error: 'session busy' }),
  });
  await flushMicrotasks(12);

  assert.equal(toasts.length, 1, 'failed /api/cache/lock must call host.showToast');
  assert.equal(toasts[0].kind, 'err');
  assert.ok(toasts[0].msg.includes('monErrSlotLockFmt'));
  assert.ok(toasts[0].msg.includes('session busy'));
  assert.equal(fakeBtn.disabled, false, 'lock button must be re-enabled after request settles');
  assert.equal(requests.length, 2, 'in-flight telemetry poll must not be overlapped immediately');

  // Now complete in-flight telemetry poll #1 -> pendingRefresh must trigger an immediate follow-up poll
  requests[0].resolve({
    ok: true,
    status: 200,
    json: async () => ({ state: { model_state: 'idle' }, speed: {}, hardware: {}, engine: {}, history: {}, slots: [], workers: [], recent_requests: [] }),
  });
  await flushMicrotasks(12);
  assert.equal(requests.length, 3, 'completing in-flight poll with pendingRefresh must immediately trigger follow-up /api/telemetry');
  assert.equal(requests[2].url, '/api/telemetry');
  assert.equal(timers.pending().length, 0, 'immediate pendingRefresh must not wait for 1000ms timer');

  // Complete follow-up poll #2
  requests[2].resolve({
    ok: true,
    status: 200,
    json: async () => ({ state: { model_state: 'idle' }, speed: {}, hardware: {}, engine: {}, history: {}, slots: [], workers: [], recent_requests: [] }),
  });
  await flushMicrotasks(12);
  assert.equal(timers.pending().length, 1, 'normal 1000ms timer must resume after pendingRefresh finishes');

  // Fallback to #mon-state-error-msg when host.showToast is unavailable
  monApi.init({
    onTelemetryUpdate() {},
    getLastHealth: () => null,
    isStreaming: () => false,
  });
  const fakeBtn2 = createFakeElement('lock-btn-2');
  fakeBtn2.getAttribute = (attr) => (attr === 'data-session-id' ? '43' : (attr === 'data-locked' ? '1' : ''));
  fakeBtn2.closest = (sel) => (sel === '.mon-slot-lock-btn' ? fakeBtn2 : null);
  getEl('mon-slots-grid').dispatchEvent({ type: 'click', target: fakeBtn2 });
  // Because init() re-bound a click listener, take the latest /api/cache/lock request
  const lockReqs = requests.filter((r) => r.url === '/api/cache/lock');
  lockReqs[lockReqs.length - 1].reject(new Error('network error'));
  await flushMicrotasks(12);
  assert.equal(getEl('mon-state-error-msg').classList.contains('hidden'), false, 'lock error must fall back to #mon-state-error-msg without showToast');
  assert.ok(getEl('mon-state-error-msg').textContent.includes('monErrSlotLockFmt'));
}

async function testAppStaleHealthGating() {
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
    lastHealth: { status: 'ok', model: 'cached-model' },
    lastTelemetry: null,
    healthReachable: true,
    modalities: { llm: true, vision: false, asr: false, align: false, tts: false, yolo: false },
    autoOpenedMediaOnly: false,
    initUi: { active: false, restarting: false },
    server: {
      status: 'ok',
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
    document: { hidden: false },
    window: {},
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
    t: (k) => k,
    translateStatus: (s) => `status:${s}`,
    anyStreaming: () => false,
    apiFetch() {
      return new Promise((resolve, reject) => deferreds.push({ resolve, reject }));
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

  // 1. Offline catch in refreshHealth clears state.lastHealth and keeps topbar pill in offline state (not connecting)
  const pOffline = sandbox.refreshHealth();
  deferreds.shift().reject(new Error('offline'));
  await pOffline;
  assert.equal(state.healthReachable, false);
  assert.equal(state.lastHealth, null, 'refreshHealth offline catch must clear stale state.lastHealth');
  assert.equal(state.server.status, 'offline');
  assert.equal(getEl('health-pill-text').textContent, 'healthOffline', 'topbar pill must still show offline (not connecting) after clearing lastHealth');

  // 2. Verify AilaMonitor.init host wiring in app.js gates getLastHealth and exposes showToast
  assert.match(
    code,
    /getLastHealth:\s*\(\)\s*=>\s*\(state\.healthReachable\s*&&\s*state\.server\.status\s*!==\s*'auth_required'\s*\?\s*state\.lastHealth\s*:\s*null\)/,
    'AilaMonitor.init must gate getLastHealth by state.healthReachable and auth_required'
  );
  assert.match(
    code,
    /openHealthModal,\s*\n\s*showToast,/,
    'AilaMonitor.init must expose showToast on the Monitor host object'
  );
}

async function testSaveAndRestartTimeoutRecovery() {
  const code = fs.readFileSync(appPath, 'utf8');
  const fns = [
    'showConfigBanner',
    'loadServerConfig',
    'openConfigModal',
    'clearInitLogPollTimer',
    'abortInitLogPoll',
    'resetInitLogState',
    'showInitOverlay',
    'clearHealthPollTimer',
    'shouldPollHealth',
    'getHealthPollIntervalMs',
    'scheduleHealthPoll',
    'saveAndRestartServer',
  ];
  const timers = createFakeTimers();
  let nowMs = 1_000_000;
  let nowImpl = () => nowMs;
  let hidden = false;
  const apiRequests = [];
  const healthzRequests = [];
  let configFetchImpl = async () => { throw new Error('Failed to fetch'); };
  let healthzFetchImpl = async () => { throw new Error('Failed to fetch'); };

  const elements = new Map();
  const getEl = (id) => {
    if (!elements.has(id)) {
      const classes = (id.endsWith('-modal') || id === 'init-overlay') ? ['hidden'] : [];
      elements.set(id, createFakeElement(id, classes));
    }
    return elements.get(id);
  };
  ['config-modal', 'config-banner', 'config-save-btn', 'config-save-restart-btn', 'init-overlay', 'health-modal'].forEach(getEl);

  const state = {
    workspace: 'chat',
    healthTimer: null,
    healthInFlight: false,
    lastHealth: null,
    initUi: {
      active: false,
      restarting: false,
      targetUrl: '',
      logTimer: null,
      logInFlight: false,
      logAbortController: null,
      logLatestSeq: 0,
      logEntries: [],
      logHasRendered: false,
    },
    server: {
      port: 8080,
    },
  };

  const sandbox = {
    state,
    $: getEl,
    document: { get hidden() { return hidden; } },
    window: {
      confirm: () => true,
      location: {
        protocol: 'http:',
        hostname: '127.0.0.1',
        port: '8080',
        href: 'http://127.0.0.1:8080/',
        reload() {},
      },
    },
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
    Date: { now: () => nowImpl() },
    t(key, vars = {}) {
      if (key === 'restartTimeoutErr') return `restartTimeoutErr:${vars.url}`;
      if (key === 'configLoadFailed') return `configLoadFailed:${vars.err}`;
      if (key === 'configSaveFailed') return `configSaveFailed:${vars.err}`;
      return key;
    },
    anyStreaming: () => false,
    collectConfigPayload: () => ({ immediate: {}, restart_required: { port: 8080 } }),
    applyConfigSnapshot() {},
    renderConfigModal() {},
    renderInitOverlay() {},
    pollInitLogs() {},
    refreshHealth() {},
    async apiFetch(url, init = {}) {
      apiRequests.push({ url, init });
      if (url === '/api/restart') {
        return {
          ok: true,
          status: 200,
          json: async () => ({ restarting: true, port: 8080 }),
        };
      }
      if (url === '/api/config') {
        return configFetchImpl(url, init);
      }
      throw new Error(`Unexpected apiFetch: ${url}`);
    },
    async fetch(url, init = {}) {
      healthzRequests.push({ url, init });
      return healthzFetchImpl(url, init);
    },
    Number,
    String,
    Boolean,
    Array,
    Object,
    Error,
    Promise,
  };

  const bundle = "'use strict';\n" + fns.map((n) => extractFunctionSource(code, n)).join('\n\n') +
    '\nObject.assign(this, { ' + fns.join(', ') + ' });';
  vm.runInNewContext(bundle, sandbox, { filename: appPath });

  // 1. Normal openConfigModal(true) clears #config-banner and calls loadServerConfig(true)
  getEl('config-banner').className = 'config-banner err';
  getEl('config-banner').textContent = 'stale error';
  sandbox.openConfigModal(true);
  assert.equal(getEl('config-modal').classList.contains('hidden'), false, 'openConfigModal(true) must show modal');
  assert.equal(getEl('config-banner').className, 'config-banner hidden', 'openConfigModal(true) must clear #config-banner immediately');
  assert.equal(apiRequests.filter((r) => r.url === '/api/config').length, 1, 'openConfigModal(true) must call loadServerConfig(true)');
  await flushMicrotasks(12);
  assert.equal(getEl('config-banner').className, 'config-banner err');
  assert.equal(getEl('config-banner').textContent, 'configLoadFailed:Failed to fetch');

  // 2. Restart timeout keeps restartTimeoutErr with targetUrl and resumes health polling
  apiRequests.length = 0;
  healthzRequests.length = 0;
  sandbox.scheduleHealthPoll();
  assert.notEqual(state.healthTimer, null, 'precondition: health timer active before restart');

  const timeoutPromise = sandbox.saveAndRestartServer();
  await flushMicrotasks(8);
  assert.equal(state.initUi.restarting, true, 'saveAndRestartServer must enter restarting state');
  assert.equal(state.healthTimer, null, 'saveAndRestartServer must clear health timer while restarting');
  assert.equal(timers.pending().length, 1, 'initial 900ms delay timer must be pending');
  assert.equal(timers.pending()[0].delay, 900);

  // Fire initial 900ms wait -> enters /healthz poll loop -> fails -> schedules 500ms retry sleep
  nowMs += 900;
  timers.fireNext();
  await flushMicrotasks(12);
  assert.equal(healthzRequests.length, 1, 'must poll /healthz after initial delay');
  assert.equal(timers.pending().length, 1);
  assert.equal(timers.pending()[0].delay, 500);

  // Advance clock past the 60s deadline and fire retry sleep -> triggers timeout recovery
  nowMs += 60000;
  timers.fireNext();
  await timeoutPromise;
  await flushMicrotasks(12);

  assert.equal(state.initUi.active, false, 'timeout recovery must hide init overlay state');
  assert.equal(state.initUi.restarting, false, 'timeout recovery must clear restarting flag');
  assert.equal(getEl('init-overlay').classList.contains('hidden'), true, '#init-overlay must be hidden on timeout');
  assert.equal(getEl('config-modal').classList.contains('hidden'), false, '#config-modal must reopen on timeout');
  assert.equal(apiRequests.filter((r) => r.url === '/api/config').length, 0, 'timeout recovery must skip loadServerConfig(true)');
  assert.equal(getEl('config-banner').className, 'config-banner err');
  assert.equal(
    getEl('config-banner').textContent,
    'restartTimeoutErr:http://127.0.0.1:8080',
    '#config-banner must retain restartTimeoutErr with targetUrl'
  );
  assert.notEqual(state.healthTimer, null, 'timeout recovery must resume health polling');
  assert.equal(timers.pending().length, 1, 'exactly one health poll timer should be scheduled');
  assert.equal(timers.pending()[0].delay, 4000, 'resumed health poll timer must use idle 4000ms interval');
  assert.equal(getEl('config-save-btn').disabled, false);
  assert.equal(getEl('config-save-restart-btn').disabled, false);

  // 3. Hidden tab on timeout respects shouldPollHealth() without overwriting banner
  sandbox.clearHealthPollTimer();
  apiRequests.length = 0;
  healthzRequests.length = 0;
  hidden = true;
  const hiddenTimeoutPromise = sandbox.saveAndRestartServer();
  await flushMicrotasks(8);
  nowMs += 900;
  timers.fireNext();
  await flushMicrotasks(12);
  nowMs += 60000;
  timers.fireNext();
  await hiddenTimeoutPromise;
  await flushMicrotasks(12);

  assert.equal(state.healthTimer, null, 'hidden tab must not schedule an immediate health poll timer on timeout');
  assert.equal(timers.pending().length, 0);
  assert.equal(apiRequests.filter((r) => r.url === '/api/config').length, 0);
  assert.equal(getEl('config-banner').textContent, 'restartTimeoutErr:http://127.0.0.1:8080');

  // 4. Error thrown while state.initUi.restarting is true dismisses overlay, reopens modal, and resumes health polling
  hidden = false;
  apiRequests.length = 0;
  nowImpl = () => { throw new Error('clock failure'); };
  const errPromise = sandbox.saveAndRestartServer();
  await flushMicrotasks(8);
  assert.equal(state.initUi.restarting, true);
  timers.fireNext();
  await errPromise;
  await flushMicrotasks(12);
  nowImpl = () => nowMs;

  assert.equal(state.initUi.active, false, 'catch recovery must hide init overlay');
  assert.equal(state.initUi.restarting, false, 'catch recovery must clear restarting flag');
  assert.equal(getEl('config-modal').classList.contains('hidden'), false, 'catch recovery must reopen #config-modal');
  assert.equal(apiRequests.filter((r) => r.url === '/api/config').length, 0, 'catch recovery must not overwrite banner with config reload');
  assert.equal(getEl('config-banner').textContent, 'configSaveFailed:clock failure');
  assert.notEqual(state.healthTimer, null, 'catch recovery must resume health polling');
  assert.equal(timers.pending().length, 1);
}

(async () => {
  await testMonitorPollerGating();
  await testExtrasLogPoller();
  await testAppHealthPollerAndPill();
  await testRenderPendingImagesDirtyCheck();
  await testExtrasOnHealthUpdateSinglePillUpdate();
  await testInitLogSequentialPoller();
  await testWorkspaceAwareHealthPolling();
  await testMonitorTelemetryFallbackAndErrorStates();
  await testMonitorAbortAndGenerationGuard();
  await testMonitorSlotLockErrorAndPendingRefresh();
  await testAppStaleHealthGating();
  await testSaveAndRestartTimeoutRecovery();
  console.log('All webui poller regression tests passed.');
})();
