#!/usr/bin/env node
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const repoRoot = path.resolve(__dirname, '..', '..');
const monitorPath = path.join(repoRoot, 'src', 'server', 'webui', 'monitor.js');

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

function createHarness({ withResizeObserver = false, initialCanvasWidth = 480 } = {}) {
  const code = fs.readFileSync(monitorPath, 'utf8');
  const timers = new Map();
  let nextTimerId = 1;
  const fetches = [];
  const fetchInits = [];
  const deferreds = [];
  const events = []; // chronological log of { type: 'style.width' | 'canvas.clientWidth', id }
  let lang = 'en';
  let canvasCssWidth = initialCanvasWidth;
  let canvasDrawCalls = 0;
  const resizeObservers = [];

  const elements = new Map();
  function createTrackedElement(id) {
    const listeners = new Map();
    const attrs = new Map();
    let html = '';
    let innerHTMLWrites = 0;
    let styleWidth = '';
    const styleObj = {
      height: '',
      get width() { return styleWidth; },
      set width(val) {
        styleWidth = String(val);
        events.push({ type: 'style.width', id });
      },
    };
    const el = {
      id,
      classList: createClassList(),
      className: '',
      textContent: '',
      dataset: {},
      style: styleObj,
      width: 0,
      height: 0,
      isConnected: true,
      disabled: false,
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
      getAttribute(name) { return attrs.has(name) ? attrs.get(name) : ''; },
      setAttribute(name, val) { attrs.set(name, String(val)); },
      getContext(kind) {
        if (kind !== '2d') return null;
        return {
          setTransform() {},
          clearRect() { canvasDrawCalls++; },
          beginPath() {},
          moveTo() {},
          lineTo() {},
          closePath() {},
          fill() {},
          stroke() {},
          fillStyle: '',
          strokeStyle: '',
          lineWidth: 1,
        };
      },
    };
    Object.defineProperties(el, {
      innerHTML: {
        get() { return html; },
        set(val) {
          innerHTMLWrites++;
          html = String(val == null ? '' : val);
        },
      },
      innerHTMLWrites: {
        get() { return innerHTMLWrites; },
      },
      clientWidth: {
        get() {
          if (id === 'mon-hex-canvas') {
            events.push({ type: 'canvas.clientWidth', id });
          }
          return id === 'mon-hex-canvas' ? canvasCssWidth : 300;
        },
      },
    });
    return el;
  }

  const getEl = (id) => {
    if (!elements.has(id)) elements.set(id, createTrackedElement(id));
    return elements.get(id);
  };

  let localeTimeCalls = 0;
  class TrackedDate extends Date {
    toLocaleTimeString(...args) {
      localeTimeCalls++;
      return super.toLocaleTimeString(...args);
    }
  }

  const ResizeObserverMock = withResizeObserver
    ? class FakeResizeObserver {
        constructor(cb) {
          this.cb = cb;
          this.observed = [];
          resizeObservers.push(this);
        }
        observe(target) { this.observed.push(target); }
        disconnect() {}
        trigger(width) {
          canvasCssWidth = width;
          this.cb([{ target: this.observed[0], contentRect: { width } }]);
        }
      }
    : undefined;

  const sandbox = {
    window: {
      AilaI18n: {
        t: (k, vars) => `${lang}:${k}${vars ? ':' + JSON.stringify(vars) : ''}`,
      },
      AilaMarkdown: {
        escapeHtml: (s) => String(s),
      },
      AilaAuth: {
        apiFetch(url, init) {
          fetches.push(url);
          fetchInits.push({ url, init: init || {} });
          return new Promise((resolve) => deferreds.push(resolve));
        },
      },
      addEventListener() {},
      devicePixelRatio: 1,
      ...(withResizeObserver ? { ResizeObserver: ResizeObserverMock } : {}),
    },
    document: {
      hidden: false,
      getElementById: getEl,
      documentElement: { getAttribute: () => 'dark' },
      addEventListener() {},
    },
    ...(withResizeObserver ? { ResizeObserver: ResizeObserverMock } : {}),
    setTimeout(fn, delay) {
      const id = nextTimerId++;
      timers.set(id, { id, fn, delay });
      return id;
    },
    clearTimeout(id) { timers.delete(id); },
    setInterval(fn, delay) {
      const id = nextTimerId++;
      timers.set(id, { id, fn, delay });
      return id;
    },
    clearInterval(id) { timers.delete(id); },
    fetch: () => { throw new Error('unexpected global fetch'); },
    console,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Float32Array,
    Object,
    Map,
    Set,
    Date: TrackedDate,
    Promise,
  };

  vm.runInNewContext(code, sandbox, { filename: monitorPath });
  const monApi = sandbox.window.AilaMonitor;
  assert.ok(monApi, 'window.AilaMonitor must be defined');

  return {
    monApi,
    getEl,
    fetches,
    fetchInits,
    deferreds,
    events,
    resizeObservers,
    setLang(next) { lang = next; },
    getLocaleTimeCalls: () => localeTimeCalls,
    getCanvasDrawCalls: () => canvasDrawCalls,
    fireTimer() {
      const first = timers.values().next().value;
      assert.ok(first, 'Expected pending timer');
      timers.delete(first.id);
      first.fn();
    },
  };
}

function makeSampleTelemetry(extraRequests = []) {
  const recent = [];
  for (let i = 0; i < 12; i++) {
    recent.push({
      id: `req-${i + 1}`,
      timestamp_ms: 1730000000000 + i * 1000,
      status: 'completed',
      prompt_tokens: 128 + i,
      cached_prompt_tokens: 64,
      generated_tokens: 48,
      prefill_tok_per_s: 420,
      ttft_ms: 32,
      decode_tok_per_s: 52.4,
      duration_ms: 950,
    });
  }
  for (const r of extraRequests) recent.push(r);

  return {
    uptime_s: 3600,
    model: {
      id: 'qwen4-35b-a3b',
      backend: 'qwen4exp_nf4',
      kv_type: 'q8_0',
      context_tokens: 32768,
      max_sessions: 4,
      dp_size: 2,
      pd_mode: false,
      pp_mode: false,
      host: '127.0.0.1',
      port: 8080,
    },
    state: {
      model_state: 'idle',
      phase: 'idle',
      active_requests: 0,
      queued_requests: 0,
      active_progress_pct: 0,
    },
    speed: {
      decode_tok_per_s: 0,
      last_decode_tok_per_s: 52.4,
      prefill_tok_per_s: 420,
      last_prompt_tokens: 128,
      last_cached_tokens: 64,
      total_requests_served: recent.length,
      total_tokens_generated: recent.length * 48,
    },
    hardware: {
      gpu_name: 'Intel Arc A770',
      gpu_load_pct: 4,
      gpus: [
        { index: 0, luid: 'gpu-0', load_pct: 4, vram_used_bytes: 8 * 1024 ** 3, vram_total_bytes: 16 * 1024 ** 3 },
        { index: 1, luid: 'gpu-1', load_pct: 2, vram_used_bytes: 7 * 1024 ** 3, vram_total_bytes: 16 * 1024 ** 3 },
      ],
      vram_used_bytes: 15 * 1024 ** 3,
      vram_total_bytes: 32 * 1024 ** 3,
      vram_budget_bytes: 28 * 1024 ** 3,
      usm_device_bytes: 14 * 1024 ** 3,
      cpu_pct: 8,
      cpu_physical_cores: 8,
      cpu_logical_cores: 16,
      ram_used_bytes: 24 * 1024 ** 3,
      ram_total_bytes: 64 * 1024 ** 3,
      ram_avail_bytes: 40 * 1024 ** 3,
      disk_read_mb_s: 0.2,
      disk_write_mb_s: 0.1,
    },
    engine: {
      is_moe: true,
      experts_vram: 192,
      experts_ram: 64,
      experts_total: 256,
      experts_ram_gib: 3.2,
      vram_hit_rate: 94.5,
      mtp_enabled: true,
      mtp_width: 2,
      mtp_draft_slots: 2,
      mtp_accept_rate: 78.2,
      prefix_cache_hits: 14,
      prefix_cache_reused_tokens: 16384,
      prefix_cache_idle_sessions: 1,
      context_used_tokens: 4096,
      context_capacity_tokens: 32768,
    },
    workers: [
      { index: 0, role: 'unified', status: 'ready', device_selector: 'gpu:0', device_luid: 'gpu-0', active_requests: 0, max_sessions: 2, usm_device_bytes: 7 * 1024 ** 3, total_served: 6, total_failed: 0, prefix_hits: 7 },
      { index: 1, role: 'unified', status: 'ready', device_selector: 'gpu:1', device_luid: 'gpu-1', active_requests: 0, max_sessions: 2, usm_device_bytes: 7 * 1024 ** 3, total_served: 6, total_failed: 0, prefix_hits: 7 },
    ],
    slots: [
      { slot: 1, state: 'idle', mode: 'cached', session_id: 101, locked: false, context_used: 2048, context_capacity: 32768, worker_index: 0 },
      { slot: 2, state: 'idle', mode: 'idle', session_id: 0, locked: false, context_used: 0, context_capacity: 32768, worker_index: 0 },
      { slot: 3, state: 'idle', mode: 'idle', session_id: 0, locked: false, context_used: 0, context_capacity: 32768, worker_index: 1 },
      { slot: 4, state: 'idle', mode: 'idle', session_id: 0, locked: false, context_used: 0, context_capacity: 32768, worker_index: 1 },
    ],
    history: {
      decode_tps: [50.1, 51.2, 52.4],
      gpu_load_pct: [4, 4, 4],
      vram_used_gb: [15.0, 15.0, 15.0],
      cpu_pct: [8, 8, 8],
      ram_used_gb: [24.0, 24.0, 24.0],
      disk_read_mbs: [0.2, 0.2, 0.2],
    },
    recent_requests: recent,
    latest_log: { timestamp: '12:00:00', source: 'server', message: 'ready' },
  };
}

async function flushMicrotasks(n = 6) {
  for (let i = 0; i < n; i++) await Promise.resolve();
}

async function deliverTelemetryTick(h, payload) {
  const resolve = h.deferreds.shift();
  assert.ok(resolve, 'Expected an in-flight /api/telemetry fetch');
  resolve({ ok: true, json: async () => payload });
  await flushMicrotasks();
}

async function testIdle60TicksNoForcedLayoutNoDomChurn() {
  const h = createHarness({ withResizeObserver: false, initialCanvasWidth: 480 });
  h.monApi.init({
    onTelemetryUpdate() {},
    getLastHealth: () => null,
    isStreaming: () => false,
  });

  const payload = makeSampleTelemetry();
  h.monApi.setActive(true);
  await deliverTelemetryTick(h, payload);

  // Verify initial render populated everything
  const trackedIds = [
    'mon-spark-speed',
    'mon-spark-gpu',
    'mon-spark-vram',
    'mon-spark-cpu',
    'mon-spark-ram',
    'mon-spark-disk',
    'mon-workers-grid',
    'mon-pd-stats',
    'mon-slots-grid',
    'mon-recent-tbody',
    'mon-gpu-per-device',
    'mon-vram-per-device',
  ];
  for (const id of trackedIds) {
    assert.equal(h.getEl(id).innerHTMLWrites, 1, `initial tick should write ${id}.innerHTML once`);
  }
  assert.equal(h.getLocaleTimeCalls(), 8, 'initial tick should format 8 default recent rows');
  assert.equal(h.getCanvasDrawCalls(), 1, 'initial tick should draw hex canvas once');
  assert.ok(h.getEl('mon-hex-canvas').getAttribute('aria-label').includes('monHexCanvasLabelFmt'), 'hex canvas aria-label must be populated');

  // Verify read-before-write order on tick 1: zero canvas.clientWidth reads after style.width writes
  let sawStyleWidthWrite = false;
  let readAfterWriteCount = 0;
  for (const ev of h.events) {
    if (ev.type === 'style.width') sawStyleWidthWrite = true;
    else if (ev.type === 'canvas.clientWidth' && sawStyleWidthWrite) readAfterWriteCount++;
  }
  assert.ok(sawStyleWidthWrite, 'expected style.width writes during renderTelemetry');
  assert.equal(readAfterWriteCount, 0, 'tick 1 must not read canvas.clientWidth after style.width writes');

  const eventsAfterTick1 = h.events.length;

  // Run 59 more identical idle ticks (60 total)
  for (let tick = 2; tick <= 60; tick++) {
    h.fireTimer();
    await deliverTelemetryTick(h, payload);
  }

  // Zero canvas.clientWidth reads on ticks 2..60
  const postTick1ClientWidthReads = h.events
    .slice(eventsAfterTick1)
    .filter((ev) => ev.type === 'canvas.clientWidth').length;
  assert.equal(postTick1ClientWidthReads, 0, 'idle ticks 2..60 must perform 0 canvas.clientWidth reads');

  // Zero innerHTML overwrites across all panels, charts, and tables on ticks 2..60
  for (const id of trackedIds) {
    assert.equal(h.getEl(id).innerHTMLWrites, 1, `idle ticks 2..60 must not overwrite ${id}.innerHTML`);
  }
  assert.equal(h.getLocaleTimeCalls(), 8, 'idle ticks 2..60 must perform 0 extra Date.toLocaleTimeString calls');
  assert.equal(h.getCanvasDrawCalls(), 1, 'idle ticks 2..60 must not redraw hex canvas');

  // Toggling mon-recent-toggle updates #mon-recent-tbody immediately
  h.getEl('mon-recent-toggle').dispatchEvent({ type: 'click' });
  assert.equal(h.getEl('mon-recent-tbody').innerHTMLWrites, 2, 'toggling mon-recent-toggle must update #mon-recent-tbody');
  assert.equal(h.getLocaleTimeCalls(), 8 + 12, 'expanded recent table should format all 12 rows');

  // Changing language invalidates caches and re-renders
  h.setLang('zh');
  h.monApi.onLangChange();
  assert.equal(h.getEl('mon-recent-tbody').innerHTMLWrites, 3, 'onLangChange must re-render #mon-recent-tbody');
  assert.equal(h.getEl('mon-slots-grid').innerHTMLWrites, 2, 'onLangChange must re-render #mon-slots-grid');
  assert.equal(h.getEl('mon-workers-grid').innerHTMLWrites, 2, 'onLangChange must re-render #mon-workers-grid');
  assert.equal(h.getEl('mon-spark-speed').innerHTMLWrites, 2, 'onLangChange must re-render sparklines');
  assert.ok(h.getEl('mon-hex-canvas').getAttribute('aria-label').startsWith('zh:'), 'onLangChange must update hex canvas aria-label');

  // Changing theme invalidates caches and re-renders
  const recentWritesBeforeTheme = h.getEl('mon-recent-tbody').innerHTMLWrites;
  const drawsBeforeTheme = h.getCanvasDrawCalls();
  h.monApi.onThemeChange();
  assert.equal(h.getEl('mon-recent-tbody').innerHTMLWrites, recentWritesBeforeTheme + 1, 'onThemeChange must invalidate render cache');
  assert.equal(h.getCanvasDrawCalls(), drawsBeforeTheme + 1, 'onThemeChange must redraw hex canvas');

  // Receiving a new request updates #mon-recent-tbody without rebuilding unchanged sparklines/slots/workers
  const sparkWritesBeforeNewReq = h.getEl('mon-spark-speed').innerHTMLWrites;
  const slotWritesBeforeNewReq = h.getEl('mon-slots-grid').innerHTMLWrites;
  const workerWritesBeforeNewReq = h.getEl('mon-workers-grid').innerHTMLWrites;
  const recentWritesBeforeNewReq = h.getEl('mon-recent-tbody').innerHTMLWrites;

  const updatedPayload = makeSampleTelemetry([{
    id: 'req-13',
    timestamp_ms: 1730000099000,
    status: 'completed',
    prompt_tokens: 256,
    cached_prompt_tokens: 128,
    generated_tokens: 64,
    prefill_tok_per_s: 500,
    ttft_ms: 25,
    decode_tok_per_s: 58.1,
    duration_ms: 1100,
  }]);
  h.fireTimer();
  await deliverTelemetryTick(h, updatedPayload);

  assert.equal(h.getEl('mon-recent-tbody').innerHTMLWrites, recentWritesBeforeNewReq + 1, 'new request must update #mon-recent-tbody');
  assert.equal(h.getEl('mon-spark-speed').innerHTMLWrites, sparkWritesBeforeNewReq, 'unchanged sparkline must not rebuild');
  assert.equal(h.getEl('mon-slots-grid').innerHTMLWrites, slotWritesBeforeNewReq, 'unchanged slots grid must not rebuild');
  assert.equal(h.getEl('mon-workers-grid').innerHTMLWrites, workerWritesBeforeNewReq, 'unchanged workers grid must not rebuild');
}

async function testResizeObserverCachesCanvasWidth() {
  const h = createHarness({ withResizeObserver: true, initialCanvasWidth: 480 });
  h.monApi.init({
    onTelemetryUpdate() {},
    getLastHealth: () => null,
    isStreaming: () => false,
  });

  assert.equal(h.resizeObservers.length, 1, 'ResizeObserver must observe #mon-hex-canvas');
  h.resizeObservers[0].trigger(512);

  const payload = makeSampleTelemetry();
  h.monApi.setActive(true);
  await deliverTelemetryTick(h, payload);

  for (let tick = 2; tick <= 10; tick++) {
    h.fireTimer();
    await deliverTelemetryTick(h, payload);
  }

  const clientWidthReads = h.events.filter((ev) => ev.type === 'canvas.clientWidth').length;
  assert.equal(clientWidthReads, 0, 'with ResizeObserver populated, renderTelemetry must perform 0 canvas.clientWidth reads');
  assert.equal(h.getCanvasDrawCalls(), 1, 'hex canvas should draw once for steady width');

  // Resizing via ResizeObserver updates width and redraws once
  h.resizeObservers[0].trigger(640);
  assert.equal(h.getCanvasDrawCalls(), 2, 'ResizeObserver width change must trigger hex canvas redraw');
  assert.equal(h.events.filter((ev) => ev.type === 'canvas.clientWidth').length, 0, 'ResizeObserver resize must not read canvas.clientWidth');
}

async function testRuntimeYieldAndStateCachePanel() {
  const h = createHarness({ withResizeObserver: true, initialCanvasWidth: 480 });
  h.monApi.init({
    onTelemetryUpdate() {},
    getLastHealth: () => null,
    isStreaming: () => false,
  });
  h.resizeObservers[0].trigger(512);

  const payload = makeSampleTelemetry();
  payload.runtime = {
    state: 'suspended',
    level: 'full_vram_yield',
    auto_resume: false,
    lease_id: 'lease-comfy-42',
    reason: 'comfyui',
    lease_remaining_ms: 95000,
    preserved_sessions: 2,
    last_restored_sessions: 1,
    exported_bytes: 256 * 1024 * 1024,
    vram_before_bytes: 14 * 1024 ** 3,
    vram_after_bytes: 64 * 1024 ** 2,
    vram_reclaimed_bytes: 13900 * 1024 ** 2,
    yield_count: 2,
    resume_count: 1,
  };
  payload.state_cache = {
    enabled: true,
    ram_enabled: true,
    disk_enabled: true,
    ram_max_bytes: 4 * 1024 ** 3,
    ram_used_bytes: 512 * 1024 ** 2,
    ram_entries: 1,
    disk_max_bytes: 16 * 1024 ** 3,
    disk_used_bytes: 1024 * 1024 ** 2,
    disk_entries: 1,
    restore_hits: 5,
    partial_restore_hits: 2,
    restore_misses: 1,
    spills_stored: 3,
    disk_writes: 2,
    disk_reads: 4,
    restore_failures: 0,
    checksum_failures: 0,
    entries: [
      { id: 77, tier: 'ram+disk', token_count: 4096, byte_size: 128 * 1024 ** 2, hit_count: 3, pinned: true, yield_preserved: true },
    ],
  };

  h.monApi.setActive(true);
  await deliverTelemetryTick(h, payload);

  assert.equal(h.getEl('mon-yield-card').classList.contains('hidden'), false, 'yield card should be visible');
  assert.equal(h.getEl('mon-sc-card').classList.contains('hidden'), false, 'state cache card should be visible');
  assert.equal(h.getEl('mon-yield-state-badge').getAttribute('data-yield-state'), 'suspended');
  assert.ok(h.getEl('mon-sc-entries-body').innerHTML.includes('#77'), 'cache table should render entry #77');
  assert.equal(h.getEl('mon-sc-entries-body').innerHTMLWrites, 1, 'initial tick writes state cache tbody once');

  // Steady ticks must produce 0 DOM churn on state cache table
  for (let i = 0; i < 10; i++) {
    h.fireTimer();
    await deliverTelemetryTick(h, payload);
  }
  assert.equal(h.getEl('mon-sc-entries-body').innerHTMLWrites, 1, 'steady ticks must not overwrite state cache tbody');

  // Click Resume button: must POST /api/runtime/resume with current lease_id and application/json
  const fetchCountBefore = h.fetchInits.length;
  h.getEl('mon-yield-resume-btn').dispatchEvent({ type: 'click' });
  assert.equal(h.fetchInits.length, fetchCountBefore + 1);
  const resumeCall = h.fetchInits[fetchCountBefore];
  assert.equal(resumeCall.url, '/api/runtime/resume');
  assert.equal(resumeCall.init.method, 'POST');
  assert.equal(resumeCall.init.headers['Content-Type'], 'application/json');
  assert.deepEqual(JSON.parse(resumeCall.init.body), { lease_id: 'lease-comfy-42' });
  const resolveResume = h.deferreds.shift();
  resolveResume({ ok: true, status: 200, async json() { return { ok: true }; } });
  await Promise.resolve();
  await Promise.resolve();

  // Click Flush button: must POST /api/cache/flush
  const flushIdx = h.fetchInits.length;
  h.getEl('mon-sc-flush-btn').dispatchEvent({ type: 'click' });
  assert.equal(h.fetchInits.length, flushIdx + 1);
  assert.equal(h.fetchInits[flushIdx].url, '/api/cache/flush');
  assert.equal(h.fetchInits[flushIdx].init.headers['Content-Type'], 'application/json');
}

(async () => {
  await testIdle60TicksNoForcedLayoutNoDomChurn();
  await testResizeObserverCachesCanvasWidth();
  await testRuntimeYieldAndStateCachePanel();
  console.log('All webui monitor render and layout-order tests passed.');
})();
