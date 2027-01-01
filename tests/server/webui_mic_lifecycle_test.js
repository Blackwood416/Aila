#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const appPath = path.join(repoRoot, 'src', 'server', 'webui', 'app.js');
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
    title: '',
    disabled: false,
    focused: false,
    focus() { this.focused = true; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    click() {
      for (const fn of (listeners.get('click') || [])) fn({ target: this });
    },
    querySelector() { return null; },
    querySelectorAll() { return []; },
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

function extractViewModeClickRegistration(source) {
  const marker = "$('view-mode-btn').addEventListener('click', () => {";
  const start = source.indexOf(marker);
  assert.notEqual(start, -1, 'Could not find view-mode-btn click listener');
  const end = source.indexOf('});', start);
  assert.notEqual(end, -1, 'Could not find end of view-mode-btn click listener');
  return source.slice(start, end + 3);
}

function createFakeStream(id) {
  const track = {
    id: `track-${id}`,
    readyState: 'live',
    stopCalls: 0,
    stop() {
      this.stopCalls++;
      this.readyState = 'ended';
    },
  };
  return {
    id: `stream-${id}`,
    track,
    getTracks() { return [track]; },
  };
}

function createRecorderHarness(opts = {}) {
  const extrasSource = fs.readFileSync(extrasPath, 'utf8');
  const createAudioRecorderSrc = extractFunctionSource(extrasSource, 'createAudioRecorder');
  const timers = createFakeTimers();
  let streamCounter = 0;
  let nowMs = 1000;
  const streams = [];
  const recorders = [];
  const getUserMediaCalls = [];

  class FakeMediaRecorder {
    constructor(stream) {
      if (opts.throwOnConstruct) {
        throw new Error(opts.throwOnConstruct);
      }
      this.stream = stream;
      this.state = 'inactive';
      this.mimeType = 'audio/webm';
      this.ondataavailable = null;
      this.onstop = null;
      this.onerror = null;
      this.startCalls = 0;
      this.stopCalls = 0;
      recorders.push(this);
    }
    start() {
      this.startCalls++;
      if (opts.throwOnStart) {
        throw new Error(opts.throwOnStart);
      }
      this.state = 'recording';
    }
    stop() {
      this.stopCalls++;
      this.state = 'inactive';
      if (typeof this.onstop === 'function') {
        this.onstop();
      }
    }
  }

  const sandbox = {
    t: (k) => k,
    formatClockSec: (ms) => `00:${String(Math.floor(ms / 1000)).padStart(2, '0')}`,
    decodeAndResampleTo16kWav: async (blob) => blob,
    navigator: {
      mediaDevices: {
        getUserMedia(constraints) {
          streamCounter++;
          const stream = createFakeStream(streamCounter);
          streams.push(stream);
          if (opts.deferGetUserMedia) {
            return new Promise((resolve, reject) => {
              getUserMediaCalls.push({ constraints, stream, resolve, reject });
            });
          }
          getUserMediaCalls.push({ constraints, stream });
          return Promise.resolve(stream);
        },
      },
    },
    MediaRecorder: FakeMediaRecorder,
    Blob: class FakeBlob {
      constructor(parts, init = {}) {
        this.parts = parts;
        this.type = init.type || '';
      }
    },
    File: class FakeFile {
      constructor(parts, name, init = {}) {
        this.parts = parts;
        this.name = name;
        this.type = init.type || '';
      }
    },
    performance: { now: () => nowMs },
    setInterval: timers.setInterval,
    clearInterval: timers.clearInterval,
    Promise,
    Error,
    Math,
    String,
  };

  vm.runInNewContext(`${createAudioRecorderSrc}\nthis.createAudioRecorder = createAudioRecorder;`, sandbox, {
    filename: extrasPath,
  });

  return {
    createAudioRecorder: sandbox.createAudioRecorder,
    timers,
    streams,
    recorders,
    getUserMediaCalls,
    setNow(v) { nowMs = v; },
    liveStreams() { return streams.filter((s) => s.track.readyState === 'live'); },
  };
}

function createChatMicHarness(recorderOpts = {}) {
  const appSource = fs.readFileSync(appPath, 'utf8');
  const recHarness = createRecorderHarness(recorderOpts);

  const elements = new Map();
  const $ = (id) => {
    if (!elements.has(id)) elements.set(id, createFakeElement(id));
    return elements.get(id);
  };
  $('mic-btn');
  $('mic-btn-label');
  $('prompt-input');
  $('view-mode-btn');

  const alerts = [];
  const toasts = [];
  const apiFetches = [];

  const state = {
    workspace: 'chat',
    viewMode: 'single',
    hasRenderedSingle: true,
    renderedSingleSessionId: 's1',
    activeId: 's1',
    modalities: { llm: true, vision: false, asr: true, align: false, tts: false, yolo: false },
    micRecorder: null,
    micRecording: false,
    micStarting: false,
    micBusy: false,
  };

  const sandbox = {
    state,
    $,
    t: (k, vars) => (vars && vars.err ? `${k}:${vars.err}` : k),
    isMediaOnlyMode: () => !state.modalities.llm && Boolean(state.modalities.asr || state.modalities.tts || state.modalities.align || state.modalities.yolo),
    window: {
      AilaExtras: {
        createAudioRecorder: recHarness.createAudioRecorder,
      },
      AilaMonitor: { setActive() {} },
      alert(msg) { alerts.push(msg); },
    },
    FormData: class FakeFormData {
      constructor() { this.entries = []; }
      append(k, v, name) { this.entries.push([k, v, name]); }
    },
    apiFetch(url, init) {
      return new Promise((resolve, reject) => {
        apiFetches.push({ url, init, resolve, reject });
      });
    },
    autoResizeInput() {},
    showToast(msg, kind) { toasts.push({ msg, kind }); },
    renderViewToggle() {},
    renderConcurrentGrid() {},
    renderSingleMessages() {},
    updateBackdrop() {},
    scheduleHealthPoll() {},
    shouldPollHealth: () => false,
    refreshHealth() {},
    updateHealthPillDisplay() {},
    ensurePaneSessions() {},
    saveUiState() {},
    renderAll() {},
    Boolean,
    String,
    Error,
    Promise,
  };

  const script = [
    extractFunctionSource(appSource, 'cancelChatMicRecording'),
    extractFunctionSource(appSource, 'updateComposerMicUi'),
    extractFunctionSource(appSource, 'toggleChatMic'),
    extractFunctionSource(appSource, 'setWorkspace'),
    extractViewModeClickRegistration(appSource),
    'this.exports = { cancelChatMicRecording, updateComposerMicUi, toggleChatMic, setWorkspace };',
  ].join('\n\n');

  vm.runInNewContext(script, sandbox, { filename: appPath });

  return {
    ...sandbox.exports,
    state,
    $,
    alerts,
    toasts,
    apiFetches,
    recHarness,
  };
}

async function testMediaRecorderConstructorFailureCleansUpStream() {
  const h = createRecorderHarness({ throwOnConstruct: 'unsupported codec' });
  const rec = h.createAudioRecorder({ onTick() {} });

  await assert.rejects(() => rec.start(), /unsupported codec/);
  assert.equal(h.streams.length, 1, 'getUserMedia should have acquired 1 stream');
  assert.equal(h.streams[0].track.readyState, 'ended', 'audio track must be stopped when MediaRecorder constructor throws');
  assert.equal(h.streams[0].track.stopCalls, 1, 'track.stop() must be invoked');
  assert.equal(rec.isRecording(), false, 'recorder must not be active after constructor failure');
  assert.equal(h.timers.pending().length, 0, 'no tick timer may be scheduled on failure');
}

async function testMediaRecorderStartFailureCleansUpStream() {
  const h = createRecorderHarness({ throwOnStart: 'start failed' });
  const rec = h.createAudioRecorder({ onTick() {} });

  await assert.rejects(() => rec.start(), /start failed/);
  assert.equal(h.streams.length, 1);
  assert.equal(h.streams[0].track.readyState, 'ended', 'audio track must be stopped when recorder.start() throws');
  assert.equal(rec.isRecording(), false, 'active must remain false when recorder.start() throws');
  assert.equal(h.timers.pending().length, 0, 'no tick timer may leak when recorder.start() throws');
}

async function testCancelDuringPendingGetUserMedia() {
  const h = createRecorderHarness({ deferGetUserMedia: true });
  const rec = h.createAudioRecorder({ onTick() {} });

  const startPromise = rec.start();
  assert.equal(h.getUserMediaCalls.length, 1);
  assert.equal(rec.isRecording(), false);

  rec.cancel();
  h.getUserMediaCalls[0].resolve(h.getUserMediaCalls[0].stream);
  const started = await startPromise;

  assert.equal(started, false, 'cancelled start must resolve to false without throwing');
  assert.equal(h.streams[0].track.readyState, 'ended', 'resolved tracks must stop immediately after mid-prompt cancel');
  assert.equal(h.recorders.length, 0, 'MediaRecorder must not be constructed after mid-prompt cancel');
  assert.equal(rec.isRecording(), false);
  assert.equal(h.timers.pending().length, 0);

  // Rejection after cancel must also resolve cleanly without throwing a stale error
  const startPromise2 = rec.start();
  assert.equal(h.getUserMediaCalls.length, 2);
  rec.cancel();
  h.getUserMediaCalls[1].reject(new Error('Permission dismissed'));
  const started2 = await startPromise2;
  assert.equal(started2, false, 'post-cancel getUserMedia rejection must not throw');
  assert.equal(rec.isRecording(), false);
}

async function testChatMicDoubleClickStartupLock() {
  const h = createChatMicHarness({ deferGetUserMedia: true });

  const firstClick = h.toggleChatMic();
  assert.equal(h.state.micStarting, true, 'micStarting must lock while awaiting getUserMedia');
  assert.equal(h.$('mic-btn').disabled, true, '#mic-btn must be disabled while micStarting is true');
  assert.equal(h.recHarness.getUserMediaCalls.length, 1);

  const firstRecorder = h.state.micRecorder;
  const secondClick = h.toggleChatMic();
  await secondClick;
  assert.equal(h.recHarness.getUserMediaCalls.length, 1, 'second click during startup must not call getUserMedia again');
  assert.equal(h.state.micRecorder, firstRecorder, 'second click must not overwrite state.micRecorder');

  h.recHarness.getUserMediaCalls[0].resolve(h.recHarness.getUserMediaCalls[0].stream);
  await firstClick;

  assert.equal(h.state.micStarting, false, 'micStarting must clear in finally');
  assert.equal(h.state.micRecording, true, 'micRecording must be true after startup succeeds');
  assert.equal(h.$('mic-btn').disabled, false, '#mic-btn must re-enable after startup completes');
  assert.equal(h.$('mic-btn').classList.contains('is-recording'), true);
  assert.equal(h.recHarness.liveStreams().length, 1);
  assert.equal(h.recHarness.timers.pending().length, 1);
  assert.equal(h.alerts.length, 0);
}

async function testChatMicStartupFailureResetsUiAndStopsTracks() {
  const h = createChatMicHarness({ throwOnConstruct: 'boom' });

  await h.toggleChatMic();

  assert.equal(h.recHarness.liveStreams().length, 0, 'failed startup must not leave live tracks');
  assert.equal(h.recHarness.timers.pending().length, 0, 'failed startup must not leave tick timers');
  assert.equal(h.state.micStarting, false);
  assert.equal(h.state.micRecording, false);
  assert.equal(h.state.micRecorder, null);
  assert.equal(h.$('mic-btn').disabled, false);
  assert.equal(h.$('mic-btn').classList.contains('is-recording'), false);
  assert.equal(h.alerts.length, 1, 'startup error should notify user once');
}

async function testChatMicCancelsOnMonitorGridAndModeChanges() {
  const h = createChatMicHarness();

  // 1. Switch to Monitor workspace
  await h.toggleChatMic();
  assert.equal(h.state.micRecording, true);
  assert.equal(h.recHarness.liveStreams().length, 1);
  assert.equal(h.recHarness.timers.pending().length, 1);

  h.setWorkspace('monitor');
  assert.equal(h.state.micRecording, false);
  assert.equal(h.state.micRecorder, null);
  assert.equal(h.recHarness.liveStreams().length, 0, 'Monitor switch must stop live tracks');
  assert.equal(h.recHarness.timers.pending().length, 0, 'Monitor switch must clear tick timer');
  assert.equal(h.$('mic-btn').classList.contains('is-recording'), false);

  // 2. Switch to Concurrent Arena grid mode via view-mode-btn
  h.setWorkspace('chat');
  await h.toggleChatMic();
  assert.equal(h.state.micRecording, true);
  assert.equal(h.recHarness.liveStreams().length, 1);

  h.$('view-mode-btn').click();
  assert.equal(h.state.viewMode, 'grid');
  assert.equal(h.state.micRecording, false);
  assert.equal(h.state.micRecorder, null);
  assert.equal(h.recHarness.liveStreams().length, 0, 'Concurrent Arena switch must stop live tracks');
  assert.equal(h.recHarness.timers.pending().length, 0, 'Concurrent Arena switch must clear tick timer');

  // 3. Enter media-only mode via updateComposerMicUi
  h.$('view-mode-btn').click(); // back to single
  await h.toggleChatMic();
  assert.equal(h.state.micRecording, true);
  assert.equal(h.recHarness.liveStreams().length, 1);

  h.state.modalities.llm = false;
  h.updateComposerMicUi();
  assert.equal(h.state.micRecording, false);
  assert.equal(h.recHarness.liveStreams().length, 0, 'media-only mode must cancel active recording');
  assert.equal(h.recHarness.timers.pending().length, 0);
  assert.equal(h.$('mic-btn').disabled, true);

  // 4. Hide mic when ASR modality disappears
  h.state.modalities.llm = true;
  h.updateComposerMicUi();
  await h.toggleChatMic();
  assert.equal(h.state.micRecording, true);
  assert.equal(h.recHarness.liveStreams().length, 1);

  h.state.modalities.asr = false;
  h.updateComposerMicUi();
  assert.equal(h.state.micRecording, false);
  assert.equal(h.recHarness.liveStreams().length, 0, 'hiding #mic-btn must cancel active recording');
  assert.equal(h.recHarness.timers.pending().length, 0);
  assert.equal(h.$('mic-btn').classList.contains('hidden'), true);
}

async function testViewSwitchDuringPendingPermissionPromptSilentCancel() {
  const h = createChatMicHarness({ deferGetUserMedia: true });

  const pendingStart = h.toggleChatMic();
  assert.equal(h.state.micStarting, true);
  assert.equal(h.$('mic-btn').disabled, true);

  // Switch to Monitor while browser permission prompt is still open
  h.setWorkspace('monitor');
  assert.equal(h.state.micStarting, false);
  assert.equal(h.state.micRecorder, null);
  assert.equal(h.$('mic-btn').disabled, false);

  // User later grants permission -> stream must stop immediately with no false alert
  h.recHarness.getUserMediaCalls[0].resolve(h.recHarness.getUserMediaCalls[0].stream);
  await pendingStart;

  assert.equal(h.recHarness.liveStreams().length, 0, 'late-resolved tracks must be stopped immediately');
  assert.equal(h.recHarness.timers.pending().length, 0);
  assert.equal(h.state.micRecording, false);
  assert.equal(h.state.micStarting, false);
  assert.equal(h.alerts.length, 0, 'cancelled permission prompt must not trigger a false error alert');
}

async function testViewSwitchPreservesMicBusyDuringTranscription() {
  const h = createChatMicHarness();

  await h.toggleChatMic();
  assert.equal(h.state.micRecording, true);

  // Click again to stop recording and begin transcription upload
  const stopAndUpload = h.toggleChatMic();
  // Drain promise microtasks through stop() + decodeAndResampleTo16kWav() to reach apiFetch
  await new Promise((resolve) => setImmediate(resolve));

  assert.equal(h.state.micRecording, false);
  assert.equal(h.state.micBusy, true, 'micBusy must be true while transcription upload is in flight');
  assert.equal(h.apiFetches.length, 1);

  // Switching views must preserve micBusy until upload completes
  h.setWorkspace('monitor');
  h.$('view-mode-btn').click();
  assert.equal(h.state.micBusy, true, 'view switches must keep micBusy intact while upload runs');
  assert.equal(h.$('mic-btn').disabled, true);

  h.apiFetches[0].resolve({
    ok: true,
    json: async () => ({ text: 'hello world' }),
  });
  await stopAndUpload;

  assert.equal(h.state.micBusy, false, 'micBusy must clear after transcription upload finishes');
  assert.equal(h.$('prompt-input').value, 'hello world');
  assert.equal(h.$('mic-btn').disabled, false);
}

async function main() {
  await testMediaRecorderConstructorFailureCleansUpStream();
  await testMediaRecorderStartFailureCleansUpStream();
  await testCancelDuringPendingGetUserMedia();
  await testChatMicDoubleClickStartupLock();
  await testChatMicStartupFailureResetsUiAndStopsTracks();
  await testChatMicCancelsOnMonitorGridAndModeChanges();
  await testViewSwitchDuringPendingPermissionPromptSilentCancel();
  await testViewSwitchPreservesMicBusyDuringTranscription();
  console.log('webui_mic_lifecycle_test: ALL PASSED (8 cases)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
