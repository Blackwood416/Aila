(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const esc = (s) => (window.AilaMarkdown ? window.AilaMarkdown.escapeHtml(String(s ?? '')) : String(s ?? ''));
  const t = (k, vars) => (window.AilaI18n ? window.AilaI18n.t(k, vars) : k);

  const RING_CIRCUMFERENCE = 2 * Math.PI * 54;
  const DEFAULT_RECENT_LIMIT = 8;

  const mon = {
    active: false,
    host: null,
    timer: null,
    inFlight: false,
    pollGeneration: 0,
    pollAbortController: null,
    pendingRefresh: false,
    telemetryError: null,
    lastData: null,
    isFallback: false,
    showAllRequests: false,
    resizeTimer: null,
    lastHexKey: '',
    hexCanvasWidth: 0,
    hexResizeObserver: null,
    sparkKeys: new Map(),
    lastWorkersKey: '',
    lastPdStatsKey: '',
    lastSlotsKey: '',
    lastRecentKey: '',
    lastGpuPerKey: '',
    lastVramPerKey: '',
    lastRuntimeKey: '',
    lastStateCacheKey: '',
    lastLeaseId: '',
    yieldBusy: false,
    cacheBusy: false,
  };

  function invalidateRenderCache() {
    mon.lastHexKey = '';
    mon.sparkKeys.clear();
    mon.lastWorkersKey = '';
    mon.lastPdStatsKey = '';
    mon.lastSlotsKey = '';
    mon.lastRecentKey = '';
    mon.lastGpuPerKey = '';
    mon.lastVramPerKey = '';
    mon.lastRuntimeKey = '';
    mon.lastStateCacheKey = '';
  }

  function apiFetch(url, init) {
    if (window.AilaAuth && typeof window.AilaAuth.apiFetch === 'function') {
      return window.AilaAuth.apiFetch(url, init);
    }
    return fetch(url, init);
  }

  function fmtInt(n) {
    const v = Number(n);
    if (!Number.isFinite(v)) return '0';
    return Math.round(v).toLocaleString('en-US');
  }

  function fmtCompact(n) {
    const v = Number(n);
    if (!Number.isFinite(v) || v < 0) return '0';
    if (v >= 1000000) return (v / 1000000).toFixed(v >= 10000000 ? 1 : 2) + 'M';
    if (v >= 10000) return (v / 1000).toFixed(0) + 'K';
    if (v >= 1000) return (v / 1000).toFixed(1) + 'K';
    return String(Math.round(v));
  }

  function fmtGb(bytes) {
    const v = Number(bytes);
    if (!Number.isFinite(v) || v <= 0) return '0.0';
    return (v / (1024 * 1024 * 1024)).toFixed(1);
  }

  function fmtBytesAuto(bytes) {
    const v = Number(bytes);
    if (!Number.isFinite(v) || v < 0) return '--';
    if (v >= 1024 ** 3) return (v / (1024 ** 3)).toFixed(2) + ' GiB';
    if (v >= 1024 ** 2) return (v / (1024 ** 2)).toFixed(1) + ' MiB';
    if (v >= 1024) return (v / 1024).toFixed(0) + ' KiB';
    return Math.round(v) + ' B';
  }

  function fmtUptime(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) return h + 'h ' + m + 'm';
    if (m > 0) return m + 'm ' + r + 's';
    return r + 's';
  }

  function fmtDurationMs(ms) {
    const v = Number(ms);
    if (!Number.isFinite(v) || v <= 0) return '—';
    if (v < 1000) return Math.round(v) + ' ms';
    return (v / 1000).toFixed(1) + ' s';
  }

  function fmtTimeMs(tsMs) {
    const n = Number(tsMs);
    if (!Number.isFinite(n) || n <= 0) return '—';
    try {
      const d = new Date(n);
      return d.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
    } catch {
      return '—';
    }
  }

  function metric(raw) {
    if (raw === null || raw === undefined || raw === '') return null;
    const n = Number(raw);
    return Number.isFinite(n) && n >= 0 ? n : null;
  }

  function setReadout(name, text, pct) {
    $('mon-res-' + name + '-val').textContent = text;
    $('mon-res-' + name + '-fill').style.width = clampPct(pct) + '%';
  }

  function clampPct(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return 0;
    return Math.max(0, Math.min(100, n));
  }

  function renderSparkline(svgEl, rawValues, opts = {}) {
    if (!svgEl) return;
    const W = 240;
    const H = 44;
    const baseline = H - 3;
    const samples = Array.isArray(rawValues) ? rawValues.map(metric) : [];
    const fixedMax = opts.fixedMax ? Number(opts.fixedMax) : 0;
    const sparkKey = fixedMax + '|' + samples.length + '|' + samples.map((x) => (x === null ? '' : x)).join(',');
    if (mon.sparkKeys.get(svgEl) === sparkKey) return;
    mon.sparkKeys.set(svgEl, sparkKey);
    const known = samples.filter(x => x !== null);
    const maxV = fixedMax || Math.max(1, ...known) * 1.12;
    const color = 'var(--text)';
    const parts = [];
    let run = [];
    function flush() {
      if (run.length > 1) {
        const first = run[0][0], last = run[run.length - 1][0];
        const points = run.map(pt => pt.join(',')).join(' ');
        parts.push('<polygon points="' + first + ',' + baseline + ' ' + points + ' ' + last + ',' + baseline +
          '" fill="' + color + '" fill-opacity="0.12"/>');
        parts.push('<polyline points="' + points + '" fill="none" stroke="' + color +
          '" stroke-width="1.4" stroke-linejoin="round" stroke-linecap="round"/>');
      } else if (run.length === 1) {
        parts.push(dot(run[0]));
      }
      run = [];
    }
    function dot(pt) {
      return '<circle cx="' + pt[0] + '" cy="' + pt[1] + '" r="2.2" fill="' + color + '"/>';
    }
    let lastPoint = null;
    samples.forEach((x, i) => {
      if (x === null) { flush(); lastPoint = null; return; }
      const px = 3 + i * (W - 6) / Math.max(1, samples.length - 1);
      const py = baseline - Math.min(1, x / maxV) * (baseline - 4);
      lastPoint = [px.toFixed(1), py.toFixed(1)];
      run.push(lastPoint);
    });
    const endsInLine = run.length > 1;
    flush();
    if (lastPoint && endsInLine) parts.push(dot(lastPoint));
    svgEl.innerHTML = parts.join('') ||
      '<line x1="0" y1="' + baseline + '" x2="' + W + '" y2="' + baseline +
      '" stroke="' + color + '" stroke-opacity="0.25" stroke-width="1"/>';
  }

  // Deterministic pseudo-random hash in [0, 1) for stable mosaic ordering
  function hash01(i) {
    let x = ((i + 1) * 2654435761) >>> 0;
    x = ((x ^ (x >>> 13)) * 1274126177) >>> 0;
    return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
  }

  function drawExpertHexGrid(engine, force, allowDirectMeasure = true) {
    const card = $('mon-hex-card');
    const canvas = $('mon-hex-canvas');
    if (!card || !canvas) return;

    const isMoe = Boolean(engine && engine.is_moe && Number(engine.experts_total) > 0);
    card.classList.toggle('hidden', !isMoe);
    if (!isMoe || !mon.active) return;

    const total = Math.max(1, Number(engine.experts_total) || 0);
    const vramCount = Math.max(0, Math.min(total, Number(engine.experts_vram) || 0));
    const ramCount = Math.max(0, total - vramCount);
    const vramRatio = vramCount / total;
    const ramRatio = ramCount / total;
    let cssW = mon.hexCanvasWidth;
    if (cssW < 8 && allowDirectMeasure) {
      const measured = Math.floor(canvas.clientWidth);
      if (measured >= 8) {
        mon.hexCanvasWidth = measured;
        cssW = measured;
      }
    }
    if (cssW < 8) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const hexKey = [cssW, dpr, vramCount, total].join('|');
    if (!force && mon.lastHexKey === hexKey) return;
    mon.lastHexKey = hexKey;

    const cols = Math.max(8, Math.floor(cssW / 16));
    // Inset alternate rows by half a pitch on both edges. Odd row count
    // keeps the top and bottom rows full-width and aligned.
    const rows = 7;
    const cellCount = cols * rows - Math.floor(rows / 2);
    // The API reports totals, not individual expert activity. Show the rounded
    // aggregate ratio with a stable, evenly distributed mosaic.
    const filledCount = Math.round(vramRatio * cellCount);
    const order = Array.from({ length: cellCount }, (_, i) => i).sort((a, b) => hash01(a) - hash01(b));
    const filled = new Set(order.slice(0, filledCount));

    // Pointy-top hexagon geometry
    const hexW = (cssW - 4) / cols;
    const r = (hexW / Math.sqrt(3)) * 0.92;
    const stepX = Math.sqrt(3) * (r / 0.92);
    const stepY = 1.5 * (r / 0.92);
    const padX = 2 + stepX * 0.5;
    const padY = r + 3;
    const cssH = Math.ceil(padY * 2 + (rows - 1) * stepY);

    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    canvas.style.height = cssH + 'px';

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    // Precompute unit pointy-top hexagon offsets
    const vx = new Float32Array(6);
    const vy = new Float32Array(6);
    for (let k = 0; k < 6; k++) {
      const ang = (Math.PI / 180) * (60 * k - 30);
      vx[k] = r * Math.cos(ang);
      vy[k] = r * Math.sin(ang);
    }

    let idx = 0;
    for (let row = 0; row < rows; row++) {
      const y = padY + row * stepY;
      const offsetX = (row & 1) ? (stepX * 0.5) : 0;
      for (let col = 0; col < cols - (row & 1); col++, idx++) {
        const x = padX + col * stepX + offsetX;
        const inVram = filled.has(idx);

        ctx.beginPath();
        ctx.moveTo(x + vx[0], y + vy[0]);
        for (let k = 1; k < 6; k++) {
          ctx.lineTo(x + vx[k], y + vy[k]);
        }
        ctx.closePath();

        if (inVram) {
          ctx.fillStyle = '#222';
          ctx.fill();
        } else {
          ctx.strokeStyle = '#858585';
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
    }

    const vramPctStr = (vramRatio * 100).toFixed(1);
    const ramPctStr = (ramRatio * 100).toFixed(1);
    const hexLabel = t('monHexCanvasLabelFmt', {
      vram: fmtInt(vramCount),
      vramPct: vramPctStr,
      ram: fmtInt(ramCount),
      ramPct: ramPctStr,
      total: fmtInt(total),
    });
    canvas.setAttribute('aria-label', hexLabel);
    canvas.textContent = hexLabel;
    if ($('mon-hex-vram-pct')) $('mon-hex-vram-pct').textContent = vramPctStr + '%';
    if ($('mon-hex-ram-pct')) $('mon-hex-ram-pct').textContent = ramPctStr + '%';
    if ($('mon-hex-caption')) {
      $('mon-hex-caption').textContent = t('monHexCaptionFmt', {
        total: fmtInt(total),
      });
    }
    if ($('mon-hex-hit-rate')) {
      const hr = metric(engine.vram_hit_rate);
      $('mon-hex-hit-rate').textContent = hr !== null
        ? t('monHexHitRateFmt', { hit: clampPct(hr).toFixed(1) })
        : '';
    }
  }

  function formatTopologyBadge(model) {
    if (!model) return '';
    if (model.pd_mode) {
      return 'PD ' + fmtInt(model.prefill_workers || 0) + 'P' + fmtInt(model.decode_workers || 0) + 'D';
    }
    if (model.pp_mode && Number(model.pp_stages) > 1) {
      return 'PP ×' + fmtInt(model.pp_stages);
    }
    if (Number(model.dp_size) > 1) {
      return 'DP ×' + fmtInt(model.dp_size);
    }
    return '';
  }

  function renderWorkersPanel(data) {
    const card = $('mon-workers-card');
    const summary = $('mon-workers-summary');
    const pdStats = $('mon-pd-stats');
    const grid = $('mon-workers-grid');
    if (!card || !grid) return;

    const model = data.model || {};
    const hwGpus = (data.hardware && Array.isArray(data.hardware.gpus)) ? data.hardware.gpus : [];
    const parseDevIdx = (sel) => {
      const m = String(sel || '').match(/(\d+)$/);
      return m ? Number(m[1]) : -1;
    };
    const gpuByLuidOrIndex = (luid, sel) => {
      const target = String(luid || '').trim().toLowerCase();
      if (target) {
        const hit = hwGpus.find((g) => String((g && g.luid) || '').trim().toLowerCase() === target);
        if (hit) return hit;
      }
      const idx = parseDevIdx(sel);
      return (idx >= 0 && hwGpus.length > 1) ? (hwGpus.find((g) => Number(g.index) === idx) || null) : null;
    };
    const workers = Array.isArray(data.workers) ? data.workers : [];
    const isPd = Boolean(model.pd_mode);
    const isPp = Boolean(model.pp_mode && Number(model.pp_stages) > 1);
    const isDp = !isPd && !isPp && (Number(model.dp_size) > 1 || workers.length > 1);

    if (!(isPd || isPp || isDp)) {
      card.classList.add('hidden');
      if (pdStats) {
        pdStats.classList.add('hidden');
        if (mon.lastPdStatsKey !== 'hidden') {
          pdStats.innerHTML = '';
          mon.lastPdStatsKey = 'hidden';
        }
      }
      if (mon.lastWorkersKey !== 'hidden') {
        grid.innerHTML = '';
        mon.lastWorkersKey = 'hidden';
      }
      return;
    }

    card.classList.remove('hidden');
    const topo = formatTopologyBadge(model);
    const isHealthyStatus = (st) => String(st || '').toLowerCase() === 'ready';

    if (summary) {
      if (isPp) {
        summary.textContent = topo;
        summary.className = 'badge mono';
      } else {
        const readyCount = workers.filter((w) => isHealthyStatus(w && w.status)).length;
        const totalWorkers = workers.length || Number(model.dp_size) || 0;
        const healthTxt = totalWorkers > 0 ? t('monWorkerHealthyFmt', { ready: readyCount, total: totalWorkers }) : '';
        summary.textContent = [topo, healthTxt].filter(Boolean).join(' · ');
        summary.className = 'badge mono' + (readyCount > 0 && readyCount < totalWorkers ? ' badge-warn' : (readyCount > 0 ? ' badge-ok' : ''));
      }
    }

    if (pdStats) {
      if (isPd) {
        const bytes = Number(model.pd_last_transfer_bytes) || 0;
        const ms = Number(model.pd_last_transfer_ms) || 0;
        const pdKey = [
          model.pd_routed_requests || 0,
          model.pd_bypassed_requests || 0,
          model.pd_fallback_requests || 0,
          bytes,
          ms,
        ].join('|');
        if (mon.lastPdStatsKey !== pdKey) {
          mon.lastPdStatsKey = pdKey;
          const shmText = (bytes > 0 || ms > 0)
            ? ((bytes > 0 ? (bytes / 1048576).toFixed(1) + ' MB' : '—') + ' / ' + ms.toFixed(1) + ' ms')
            : '—';
          pdStats.innerHTML =
            '<span class="mon-pd-stat"><span class="muted">' + esc(t('monPdRouted')) + '</span> <strong class="mono">' + fmtInt(model.pd_routed_requests || 0) + '</strong></span>' +
            '<span class="mon-pd-stat"><span class="muted">' + esc(t('monPdBypassed')) + '</span> <strong class="mono">' + fmtInt(model.pd_bypassed_requests || 0) + '</strong></span>' +
            '<span class="mon-pd-stat"><span class="muted">' + esc(t('monPdFallback')) + '</span> <strong class="mono' + (Number(model.pd_fallback_requests) > 0 ? ' is-warn' : '') + '">' + fmtInt(model.pd_fallback_requests || 0) + '</strong></span>' +
            '<span class="mon-pd-stat"><span class="muted">' + esc(t('monPdShm')) + '</span> <strong class="mono">' + esc(shmText) + '</strong></span>';
        }
        pdStats.classList.remove('hidden');
      } else {
        pdStats.classList.add('hidden');
        if (mon.lastPdStatsKey !== 'hidden') {
          pdStats.innerHTML = '';
          mon.lastPdStatsKey = 'hidden';
        }
      }
    }

    if (isPp) {
      const devices = Array.isArray(model.pp_devices) ? model.pp_devices : [];
      const deviceLuids = Array.isArray(model.pp_device_luids) ? model.pp_device_luids : [];
      const layerParts = String(model.pp_stage_layers || '').split(',').map((s) => s.trim()).filter(Boolean);
      const primaryStatus = workers.length > 0 ? String(workers[0].status || 'ready') : 'ready';
      const stOk = isHealthyStatus(primaryStatus);
      const ppKey = 'pp|' + primaryStatus + '|' + devices.map((dev, idx) => {
        const layers = layerParts.length === devices.length ? layerParts[idx] : '';
        const gpu = gpuByLuidOrIndex(deviceLuids[idx], dev);
        const load = (gpu && gpu.load_pct !== null && gpu.load_pct !== undefined && Number.isFinite(Number(gpu.load_pct)))
          ? Number(gpu.load_pct).toFixed(0) : '';
        const vram = (gpu && Number(gpu.vram_used_bytes) > 0) ? fmtGb(gpu.vram_used_bytes) : '';
        return [dev || '', layers, load, vram].join(',');
      }).join(';');
      if (mon.lastWorkersKey === ppKey) return;
      mon.lastWorkersKey = ppKey;
      grid.innerHTML = devices.map((dev, idx) => {
        const layers = layerParts.length === devices.length ? layerParts[idx] : '';
        const gpu = gpuByLuidOrIndex(deviceLuids[idx], dev);
        const gpuMetrics = [];
        if (layers) gpuMetrics.push('<span>' + esc(t('monWorkerLayers')) + ': <strong class="mono">' + esc(layers) + '</strong></span>');
        if (gpu && gpu.load_pct !== null && gpu.load_pct !== undefined && Number.isFinite(Number(gpu.load_pct))) {
          gpuMetrics.push('<span>GPU: <strong class="mono">' + Number(gpu.load_pct).toFixed(0) + '%</strong></span>');
        }
        if (gpu && Number(gpu.vram_used_bytes) > 0) {
          gpuMetrics.push('<span>VRAM: <strong class="mono">' + esc(fmtGb(gpu.vram_used_bytes) + ' GB') + '</strong></span>');
        }
        return '<div class="mon-worker-tile' + (stOk ? '' : ' is-degraded') + '">' +
          '<div class="mon-worker-head">' +
            '<div class="mon-worker-title">' +
              '<span class="mon-dot ' + (stOk ? 'is-generating' : 'is-idle') + '"></span>' +
              '<strong class="mono">S' + fmtInt(idx) + '</strong>' +
              '<span class="mon-role-pill is-stage mono">' + esc(t('monRoleStage')) + '</span>' +
            '</div>' +
            '<span class="mon-worker-status mono">' + esc(primaryStatus) + '</span>' +
          '</div>' +
          '<div class="mon-worker-dev mono">' + esc(dev || '--') + '</div>' +
          (gpuMetrics.length ? '<div class="mon-worker-metrics">' + gpuMetrics.join('') + '</div>' : '') +
        '</div>';
      }).join('');
      return;
    }

    const dpKey = 'dp|' + workers.map((w, idx) => {
      const g = gpuByLuidOrIndex(w && w.device_luid, w && w.device_selector);
      const gLoad = (g && g.load_pct !== null && g.load_pct !== undefined && Number.isFinite(Number(g.load_pct)))
        ? Number(g.load_pct).toFixed(0) : '';
      return [
        (w && typeof w.index === 'number') ? w.index : idx,
        String((w && w.role) || 'unified').toLowerCase(),
        String((w && w.status) || 'unknown'),
        (w && w.device_selector) || '',
        Number(w && w.active_requests) || 0,
        Number(w && w.max_sessions) || 0,
        (Number(w && w.live_decode_tok_per_s) || 0).toFixed(1),
        gLoad,
        Number(w && w.usm_device_bytes) || 0,
        Number(w && w.total_served) || 0,
        Number(w && w.total_failed) || 0,
        Number(w && w.prefix_hits) || 0,
      ].join(',');
    }).join(';');
    if (mon.lastWorkersKey === dpKey) return;
    mon.lastWorkersKey = dpKey;

    grid.innerHTML = workers.map((w, idx) => {
      const roleRaw = String((w && w.role) || 'unified').toLowerCase();
      let roleClass = 'is-unified';
      let roleKey = 'monRoleUnified';
      if (roleRaw === 'prefill') {
        roleClass = 'is-prefill';
        roleKey = 'monRolePrefill';
      } else if (roleRaw === 'decode') {
        roleClass = 'is-decode';
        roleKey = 'monRoleDecode';
      }
      const statusText = String((w && w.status) || 'unknown');
      const stOk = isHealthyStatus(statusText);
      const activeReq = Number(w && w.active_requests) || 0;
      const maxSess = Number(w && w.max_sessions) || 0;
      const liveTps = Number(w && w.live_decode_tok_per_s) || 0;
      const usmBytes = Number(w && w.usm_device_bytes) || 0;
      const served = Number(w && w.total_served) || 0;
      const failed = Number(w && w.total_failed) || 0;
      const hits = Number(w && w.prefix_hits) || 0;
      const wIdx = (w && typeof w.index === 'number') ? w.index : idx;

      return '<div class="mon-worker-tile' + (stOk ? '' : ' is-degraded') + '">' +
        '<div class="mon-worker-head">' +
          '<div class="mon-worker-title">' +
            '<span class="mon-dot ' + (stOk ? (activeReq > 0 ? 'is-generating' : 'is-cached') : 'is-idle') + '"></span>' +
            '<strong class="mono">W' + fmtInt(wIdx) + '</strong>' +
            '<span class="mon-role-pill ' + roleClass + ' mono">' + esc(t(roleKey)) + '</span>' +
          '</div>' +
          '<span class="mon-worker-status mono">' + esc(statusText) + '</span>' +
        '</div>' +
        '<div class="mon-worker-dev mono">' + esc((w && w.device_selector) || '--') + '</div>' +
        '<div class="mon-worker-metrics">' +
          '<span>' + esc(t('monWorkerSlots')) + ': <strong class="mono">' + fmtInt(activeReq) + (maxSess > 0 ? '/' + fmtInt(maxSess) : '') + '</strong></span>' +
          (liveTps > 0 ? '<span><strong class="mono">' + liveTps.toFixed(1) + ' t/s</strong></span>' : '') +
          (() => { const g = gpuByLuidOrIndex(w && w.device_luid, w && w.device_selector); return (g && g.load_pct !== null && g.load_pct !== undefined && Number.isFinite(Number(g.load_pct))) ? ('<span>GPU: <strong class="mono">' + Number(g.load_pct).toFixed(0) + '%</strong></span>') : ''; })() +
          '<span>' + esc(t('monWorkerVram')) + ': <strong class="mono">' + (usmBytes > 0 ? esc(fmtGb(usmBytes) + ' GB') : '—') + '</strong></span>' +
          '<span>' + esc(t('monWorkerServed')) + ': <strong class="mono">' + fmtInt(served) + (failed > 0 ? '/' + fmtInt(failed) + '!' : '') + '</strong></span>' +
          '<span>' + esc(t('monWorkerHits')) + ': <strong class="mono">' + fmtInt(hits) + '</strong></span>' +
        '</div>' +
      '</div>';
    }).join('');
  }

  function renderSlots(slots, maxSessions, mtpEnabled, dflash2Enabled, model) {
    const grid = $('mon-slots-grid');
    const summary = $('mon-slots-summary');
    if (!grid) return;

    const list = Array.isArray(slots) ? slots : [];
    const total = Math.max(list.length, Number(maxSessions) || 1);
    const busyCount = list.filter((s) => s && (s.state === 'generating' || s.state === 'reading')).length;
    const topo = formatTopologyBadge(model);

    if (summary) {
      const topoTag = topo ? (' · ' + topo) : '';
      summary.textContent = t('monSlotsBusyFmt', { busy: busyCount, total }) + topoTag;
      summary.className = 'badge mono' + (busyCount > 0 ? ' badge-ok' : '');
    }

    const normalized = [];
    for (let i = 0; i < total; i++) {
      const existing = list[i];
      if (existing) {
        normalized.push(existing);
      } else {
        normalized.push({
          slot: i + 1,
          state: 'idle',
          session_id: 0,
          locked: false,
          mode: 'idle',
          live_tok_per_s: 0,
          last_tok_per_s: 0,
          output_tokens: 0,
          max_new_tokens: 0,
          prompt_tokens: 0,
          cached_tokens: 0,
          context_used: 0,
          context_capacity: 0,
          cache_hit_pct: 0,
          prefill_tok_per_s: 0,
          ttft_ms: 0,
        });
      }
    }

    const multiWorker = Boolean(model && (model.pd_mode || Number(model.dp_size) > 1));
    const slotsKey = [total, mtpEnabled ? 1 : 0, dflash2Enabled ? 1 : 0, multiWorker ? 1 : 0].join('|') + '||' +
      normalized.map((s) => [
        s.slot || 1,
        String(s.state || 'idle').toLowerCase(),
        s.mode || '',
        Number(s.session_id) || 0,
        s.locked ? 1 : 0,
        s.live_tok_per_s ?? '',
        s.context_used ?? '',
        s.context_capacity ?? '',
        s.prompt_tokens ?? '',
        s.cached_tokens ?? '',
        s.cache_hit_pct ?? '',
        s.prefill_tok_per_s ?? '',
        s.output_tokens ?? '',
        s.max_new_tokens ?? '',
        typeof s.worker_index === 'number' ? s.worker_index : '',
      ].join(',')).join(';');
    if (mon.lastSlotsKey === slotsKey) return;
    mon.lastSlotsKey = slotsKey;

    grid.innerHTML = normalized.map((s) => {
      const st = String(s.state || 'idle').toLowerCase();
      const isGen = st === 'generating';
      const isRead = st === 'reading';
      const isActive = isGen || isRead;
      const isCached = !isActive && (s.mode === 'cached' || Number(s.context_used) > 0);
      const sessionId = Number(s.session_id) || 0;
      const isLocked = Boolean(s.locked) && sessionId > 0;

      let stLabel = t('monSlotIdle');
      let stClass = 'is-idle';
      if (isGen) {
        stLabel = t('monSlotGenerating');
        stClass = 'is-generating';
      } else if (isRead) {
        stLabel = t('monSlotReading');
        stClass = 'is-reading';
      } else if (isCached) {
        stLabel = t('monSlotIdleCached');
        stClass = 'is-cached';
      }

      // Idle cached slots expose context occupancy, not per-slot history.
      // Their legacy rate fields describe the server's last request, not this slot.
      const tpsVal = isGen ? metric(s.live_tok_per_s) : null;
      const tpsText = tpsVal > 0 ? tpsVal.toFixed(1) : '—';
      const ctxUsed = metric(s.context_used) ?? 0;
      const ctxCap = metric(s.context_capacity) ?? 0;
      const ctxPct = ctxCap > 0 ? clampPct((ctxUsed / ctxCap) * 100) : 0;
      const prompt = isActive ? metric(s.prompt_tokens) : null;
      const cached = isActive ? metric(s.cached_tokens) : null;
      const cacheHit = prompt > 0
        ? (cached === null ? metric(s.cache_hit_pct) : 100 * cached / prompt)
        : null;
      const cacheHitStr = cacheHit === null ? '—' : clampPct(cacheHit).toFixed(1) + '%';
      const prefillVal = isActive ? metric(s.prefill_tok_per_s) : null;
      const prefillStr = prefillVal > 0 ? fmtInt(prefillVal) + ' t/s' : '—';
      const output = isActive ? metric(s.output_tokens) : null;
      const outStr = output === null ? '—' : fmtInt(output) +
        (metric(s.max_new_tokens) > 0 ? ' / ' + fmtInt(s.max_new_tokens) : '');

      const multiWorker = Boolean(model && (model.pd_mode || Number(model.dp_size) > 1));
      const workerBadge = (typeof s.worker_index === 'number' && multiWorker)
        ? '<span class="mon-mini-badge mono">W' + fmtInt(s.worker_index) + '</span>'
        : '';
      const modeBadge = workerBadge + (dflash2Enabled
        ? '<span class="mon-mini-badge mon-badge-emerald mono">DFlash2</span>'
        : (mtpEnabled ? '<span class="mon-mini-badge mon-badge-emerald mono">MTP</span>' : ''));
      const lockBtn = sessionId > 0
        ? '<button type="button" class="mon-slot-lock-btn mono' + (isLocked ? ' is-locked' : '') + '"' +
            ' data-session-id="' + esc(String(sessionId)) + '"' +
            ' data-locked="' + (isLocked ? '1' : '0') + '"' +
            ' aria-pressed="' + (isLocked ? 'true' : 'false') + '"' +
            ' title="' + esc(t(isLocked ? 'monSlotUnlockTitle' : 'monSlotLockTitle')) + '">' +
            esc(t(isLocked ? 'monSlotLocked' : 'monSlotLock')) +
          '</button>'
        : '';

      return '<div class="mon-slot-card ' + stClass + (isLocked ? ' is-locked' : '') + '">' +
        '<div class="mon-slot-head">' +
          '<div class="mon-slot-title-row">' +
            '<span class="mon-dot ' + stClass + '"></span>' +
            '<strong class="mono">' + esc(t('monSlotLabelFmt', { n: s.slot || 1 })) + '</strong>' +
            '<span class="mon-slot-state ' + stClass + '">' + esc(stLabel) + '</span>' +
          '</div>' +
          '<div class="mon-slot-actions">' + lockBtn + modeBadge + '</div>' +
        '</div>' +
        '<div class="mon-slot-body">' +
          '<div class="mon-slot-col">' +
            '<div class="mon-slot-col-lbl">' + esc(t(isActive ? 'monSlotCurrentReq' : (isCached ? 'monSlotCachedSession' : 'monSlotNoActiveReq'))) + '</div>' +
            '<div class="mon-slot-metric mono">' + esc(tpsText) + (tpsVal > 0 ? '<span class="mon-slot-unit"> tok/s</span>' : '') + '</div>' +
            '<div class="mon-slot-kv"><span>' + esc(t('monSlotOutput')) + '</span><span class="mono">' + esc(outStr) + '</span></div>' +
            '<div class="mon-slot-kv"><span>' + esc(t('monSlotPrompt')) + '</span><span class="mono">' + esc(prompt === null ? '—' : fmtInt(prompt)) + '</span></div>' +
          '</div>' +
          '<div class="mon-slot-col">' +
            '<div class="mon-slot-col-lbl">' + esc(t('monSlotContext')) + '</div>' +
            '<div class="mon-slot-metric-sm mono">' + (ctxCap > 0 ? esc(fmtCompact(ctxUsed)) + ' <span class="muted">/ ' + esc(fmtCompact(ctxCap)) + ' · ' + Math.round(ctxPct) + '%</span>' : '—') + '</div>' +
            '<div class="mon-slot-bar-track"><div class="mon-slot-bar-fill ' + stClass + '" style="width:' + ctxPct.toFixed(1) + '%"></div></div>' +
            '<div class="mon-slot-kv"><span>' + esc(t('monSlotCacheHit')) + '</span><span class="mono">' + esc(cacheHitStr) + '</span></div>' +
            '<div class="mon-slot-kv"><span>' + esc(t('monSlotPrefill')) + '</span><span class="mono">' + esc(prefillStr) + '</span></div>' +
          '</div>' +
        '</div>' +
      '</div>';
    }).join('');
  }

  function renderRecentRequests(list) {
    const tbody = $('mon-recent-tbody');
    const toggleBtn = $('mon-recent-toggle');
    if (!tbody) return;

    const all = Array.isArray(list) ? list : [];
    const total = all.length;

    if (toggleBtn) {
      const needToggle = total > DEFAULT_RECENT_LIMIT;
      toggleBtn.classList.toggle('hidden', !needToggle);
      if (needToggle) {
        toggleBtn.textContent = mon.showAllRequests
          ? t('monShowLess')
          : t('monShowAllFmt', { n: total });
      }
    }

    if (!total) {
      const emptyKey = 'empty|' + (mon.showAllRequests ? '1' : '0');
      if (mon.lastRecentKey === emptyKey) return;
      mon.lastRecentKey = emptyKey;
      tbody.innerHTML = '<tr><td colspan="9" class="mon-empty-cell muted">' + esc(t('monNoRequests')) + '</td></tr>';
      return;
    }

    // Most recent first (backend may return chronological or reverse; sort descending by timestamp_ms if present)
    const sorted = all.slice().sort((a, b) => (Number(b.timestamp_ms) || 0) - (Number(a.timestamp_ms) || 0));
    const shown = mon.showAllRequests ? sorted.slice(0, 64) : sorted.slice(0, DEFAULT_RECENT_LIMIT);

    const recentKey = (mon.showAllRequests ? '1' : '0') + '|' + total + '|' + shown.map((r) => [
      r.id || '',
      Number(r.timestamp_ms) || 0,
      String(r.status || 'completed').toLowerCase(),
      Number(r.prompt_tokens) || 0,
      Number(r.cached_prompt_tokens) || 0,
      r.generated_tokens ?? '',
      r.prefill_tok_per_s ?? '',
      r.ttft_ms ?? '',
      r.decode_tok_per_s ?? '',
      r.duration_ms ?? '',
    ].join(',')).join(';');
    if (mon.lastRecentKey === recentKey) return;
    mon.lastRecentKey = recentKey;

    tbody.innerHTML = shown.map((r) => {
      const rawStatus = String(r.status || 'completed').toLowerCase();
      let stCls = 'is-done';
      let stText = t('monReqDone');
      if (rawStatus === 'failed' || rawStatus === 'error') {
        stCls = 'is-error';
        stText = t('monReqFailed');
      } else if (rawStatus === 'cancelled' || rawStatus === 'disconnect') {
        stCls = 'is-warn';
        stText = t('monReqCancelled');
      } else if (rawStatus === 'request_timeout' || rawStatus === 'slow_client' || rawStatus === 'timeout') {
        stCls = 'is-warn';
        stText = t('monReqTimeout');
      }

      const prefillVal = Number(r.prefill_tok_per_s);
      const decodeVal = Number(r.decode_tok_per_s);

      return '<tr>' +
        '<td class="mono muted">' + esc(fmtTimeMs(r.timestamp_ms)) + '</td>' +
        '<td><span class="mon-req-pill ' + stCls + '"><span class="mon-dot"></span>' + esc(stText) + '</span></td>' +
        '<td class="num mono">' + esc(fmtInt(r.prompt_tokens || 0)) + '</td>' +
        '<td class="num mono">' + esc(fmtInt(r.cached_prompt_tokens || 0)) + '</td>' +
        '<td class="num mono">' + esc(metric(r.generated_tokens) === null ? '—' : fmtInt(r.generated_tokens)) + '</td>' +
        '<td class="num mono">' + esc(Number.isFinite(prefillVal) && prefillVal > 0 ? fmtInt(prefillVal) : '—') + '</td>' +
        '<td class="num mono muted">' + esc(fmtDurationMs(r.ttft_ms)) + '</td>' +
        '<td class="num mono mon-tps-cell">' + esc(Number.isFinite(decodeVal) && decodeVal > 0 ? decodeVal.toFixed(1) : '—') + '</td>' +
        '<td class="num mono muted">' + esc(fmtDurationMs(r.duration_ms)) + '</td>' +
      '</tr>';
    }).join('');
  }

  function renderTelemetry(data, opts = {}) {
    if (!data) return;
    mon.lastData = data;
    const model = data.model || {};
    const st = data.state || {};
    const spd = data.speed || {};
    const hw = data.hardware || {};
    const eng = data.engine || {};
    const hist = data.history || {};
    const log = data.latest_log || null;

    // Notify app.js to update the Strata-style topbar status pill
    if (mon.host && typeof mon.host.onTelemetryUpdate === 'function') {
      mon.host.onTelemetryUpdate(data);
    }

    if (!mon.active) return;

    // Read-before-write fallback for #mon-hex-canvas width when ResizeObserver is unavailable or uninitialized
    const isMoe = Boolean(eng.is_moe && Number(eng.experts_total) > 0);
    if (isMoe && mon.hexCanvasWidth < 8) {
      const hexCanvas = $('mon-hex-canvas');
      if (hexCanvas) {
        const measured = Math.floor(hexCanvas.clientWidth);
        if (measured >= 8) mon.hexCanvasWidth = measured;
      }
    }

    // Fallback banner
    const fb = $('mon-fallback-banner');
    if (fb) fb.classList.toggle('hidden', !mon.isFallback);

    // Model identity and runtime metadata
    if ($('mon-model-id')) $('mon-model-id').textContent = model.id || '--';
    if ($('mon-model-backend')) $('mon-model-backend').textContent = model.backend || '--';
    if ($('mon-model-kv')) $('mon-model-kv').textContent = 'KV ' + (model.kv_type || '--');
    if ($('mon-model-addr')) {
      $('mon-model-addr').textContent = (model.host || '127.0.0.1') + ':' + (model.port || 8080);
    }
    if ($('mon-model-topology')) {
      const topoEl = $('mon-model-topology');
      const topoText = formatTopologyBadge(model);
      if (topoText) {
        topoEl.textContent = topoText;
        topoEl.classList.remove('hidden');
      } else {
        topoEl.textContent = '--';
        topoEl.classList.add('hidden');
      }
    }
    if ($('mon-uptime')) {
      $('mon-uptime').textContent = t('monUptimeFmt', { val: fmtUptime(data.uptime_s || 0) });
    }

    // A. Model State Strip
    const rawModelState = String(st.model_state || 'idle').toLowerCase();
    const activeStatePill = ['idle', 'reading', 'generating', 'queued', 'error'].includes(rawModelState)
      ? rawModelState
      : (rawModelState === 'initializing' ? 'reading' : 'idle');

    const pillsWrap = $('mon-state-pills');
    if (pillsWrap) {
      for (const pill of pillsWrap.querySelectorAll('.mon-state-pill')) {
        pill.classList.toggle('is-active', pill.dataset.state === activeStatePill);
      }
    }

    const errMsgEl = $('mon-state-error-msg');
    if (errMsgEl) {
      const hasErr = Boolean(st.error_message);
      errMsgEl.textContent = hasErr ? String(st.error_message) : '';
      errMsgEl.classList.toggle('hidden', !hasErr);
    }

    const phase = String(st.phase || 'idle').toLowerCase();
    const phaseMap = {
      idle: 'monPhaseIdle',
      prefilling: 'monPhasePrefilling',
      thinking: 'monPhaseThinking',
      generating: 'monPhaseGenerating',
    };
    const phaseLabelEl = $('mon-phase-label');
    if (phaseLabelEl) {
      phaseLabelEl.textContent = rawModelState === 'initializing'
        ? t('monStateInitializing')
        : t(phaseMap[phase] || 'monPhaseIdle');
    }

    const phaseMetricsEl = $('mon-phase-metrics');
    if (phaseMetricsEl) {
      if (rawModelState === 'generating') {
        const toks = metric(st.active_tokens_generated);
        const liveTps = Number(spd.decode_tok_per_s || 0);
        phaseMetricsEl.textContent = [toks === null ? '' : t('monPhaseGenTokFmt', { toks: fmtInt(toks) }), liveTps > 0 ? liveTps.toFixed(1) + ' tok/s' : ''].filter(Boolean).join(' · ') || '—';
      } else if (rawModelState === 'reading') {
        const pTok = fmtInt(st.active_prompt_tokens || 0);
        const cTok = Number(st.active_cached_tokens || 0);
        phaseMetricsEl.textContent = cTok > 0
          ? t('monPhaseReadingCachedFmt', { prompt: pTok, cached: fmtInt(cTok) })
          : t('monPhaseReadingFmt', { prompt: pTok });
      } else if (rawModelState === 'queued') {
        phaseMetricsEl.textContent = t('monPhaseQueuedFmt', {
          queued: st.queued_requests || 0,
          active: st.active_requests || 0,
        });
      } else {
        const lastTps = Number(spd.last_decode_tok_per_s || 0);
        phaseMetricsEl.textContent = lastTps > 0 ? (t('monLastDecode') + ': ' + lastTps.toFixed(1) + ' tok/s') : '—';
      }
    }

    const progBar = $('mon-progress-bar');
    if (progBar) {
      const pct = activeStatePill === 'idle' ? 0 : clampPct(st.active_progress_pct);
      progBar.style.width = pct.toFixed(1) + '%';
      progBar.className = 'mon-progress-bar is-' + activeStatePill;
    }

    // Throughput and hardware readouts
    // 1. Speed
    const isGeneratingNow = rawModelState === 'generating';
    const decodeDisp = isGeneratingNow ? Number(spd.decode_tok_per_s) : Number(spd.last_decode_tok_per_s || 0);
    const prefillDisp = Number(spd.prefill_tok_per_s || 0);
    if ($('mon-speed-decode')) $('mon-speed-decode').textContent = decodeDisp > 0 ? decodeDisp.toFixed(1) : '—';
    if ($('mon-speed-decode-sub')) $('mon-speed-decode-sub').textContent = t(isGeneratingNow ? 'monDecodeNow' : 'monLastDecode');
    if ($('mon-speed-prefill')) $('mon-speed-prefill').textContent = prefillDisp > 0 ? fmtInt(prefillDisp) : '—';
    renderSparkline($('mon-spark-speed'), hist.decode_tps);

    // 2. GPU Load
    const gpuLoad = hw.gpu_load_pct;
    const hasGpuLoad = gpuLoad !== null && gpuLoad !== undefined && Number.isFinite(Number(gpuLoad)) && Number(gpuLoad) >= 0;
    if ($('mon-gpu-load')) $('mon-gpu-load').textContent = hasGpuLoad ? Number(gpuLoad).toFixed(0) : '—';
    if ($('mon-gpu-name')) $('mon-gpu-name').textContent = hw.gpu_name || t('monUnavailable');
    const hwGpus = Array.isArray(hw.gpus) ? hw.gpus : [];
    const gpuPerEl = $('mon-gpu-per-device');
    if (gpuPerEl) {
      if (hwGpus.length > 1) {
        const gpuPerKey = hwGpus.map((g) => g.index + ':' + (g.load_pct ?? '')).join('|');
        if (mon.lastGpuPerKey !== gpuPerKey) {
          mon.lastGpuPerKey = gpuPerKey;
          gpuPerEl.innerHTML = hwGpus.map((g) => {
            const lp = (g.load_pct !== null && g.load_pct !== undefined && Number.isFinite(Number(g.load_pct)) && Number(g.load_pct) >= 0) ? clampPct(Number(g.load_pct)) : null;
            const loadStr = lp === null ? '—' : (lp.toFixed(0) + '%');
            return '<span class="mon-per-gpu-item mono"><span class="muted">G' + fmtInt(g.index) + '</span><strong>' + esc(loadStr) + '</strong><span class="mon-per-gpu-bar"><span style="width:' + (lp === null ? 0 : lp).toFixed(1) + '%"></span></span></span>';
          }).join('');
        }
        gpuPerEl.classList.remove('hidden');
      } else {
        if (mon.lastGpuPerKey !== 'hidden') {
          gpuPerEl.innerHTML = '';
          mon.lastGpuPerKey = 'hidden';
        }
        gpuPerEl.classList.add('hidden');
      }
    }
    renderSparkline($('mon-spark-gpu'), hist.gpu_load_pct, {
      fixedMax: 100,
    });

    // 3. VRAM
    const vramUsed = Number(hw.vram_used_bytes || 0);
    const vramTotal = Number(hw.vram_total_bytes || 0);
    const vramBudget = Number(hw.vram_budget_bytes || 0);
    const usmDev = Number(hw.usm_device_bytes || 0);
    const vramUsedGb = vramUsed / (1024 * 1024 * 1024);
    const vramTotalGb = vramTotal / (1024 * 1024 * 1024);
    if ($('mon-vram-used')) $('mon-vram-used').textContent = vramUsed > 0 ? vramUsedGb.toFixed(1) : '—';
    if ($('mon-vram-total')) $('mon-vram-total').textContent = vramTotal > 0 ? (' / ' + vramTotalGb.toFixed(1) + ' GB') : ' GB';
    if ($('mon-vram-sub')) {
      $('mon-vram-sub').textContent = t('monBudgetUsmFmt', {
        budget: vramBudget > 0 ? (fmtGb(vramBudget) + ' GB') : '—',
        usm: usmDev > 0 ? (fmtGb(usmDev) + ' GB') : '—',
      });
    }
    const vramPerEl = $('mon-vram-per-device');
    if (vramPerEl) {
      if (hwGpus.length > 1) {
        const vramPerKey = hwGpus.map((g) => g.index + ':' + (g.vram_used_bytes || 0) + '/' + (g.vram_total_bytes || g.vram_budget_bytes || 0)).join('|');
        if (mon.lastVramPerKey !== vramPerKey) {
          mon.lastVramPerKey = vramPerKey;
          vramPerEl.innerHTML = hwGpus.map((g) => {
            const u = Number(g.vram_used_bytes || 0);
            const tot = Number(g.vram_total_bytes || g.vram_budget_bytes || 0);
            const pct = tot > 0 ? clampPct((100 * u) / tot) : 0;
            const txt = fmtGb(u) + (tot > 0 ? '/' + fmtGb(tot) + 'G' : 'G');
            return '<span class="mon-per-gpu-item mono"><span class="muted">G' + fmtInt(g.index) + '</span><strong>' + esc(txt) + '</strong><span class="mon-per-gpu-bar"><span style="width:' + pct.toFixed(1) + '%"></span></span></span>';
          }).join('');
        }
        vramPerEl.classList.remove('hidden');
      } else {
        if (mon.lastVramPerKey !== 'hidden') {
          vramPerEl.innerHTML = '';
          mon.lastVramPerKey = 'hidden';
        }
        vramPerEl.classList.add('hidden');
      }
    }
    renderSparkline($('mon-spark-vram'), hist.vram_used_gb, {
      fixedMax: vramTotalGb > 0 ? vramTotalGb : 0,
    });

    // 4. CPU
    const cpuPct = hw.cpu_pct;
    const hasCpu = cpuPct !== null && cpuPct !== undefined && Number.isFinite(Number(cpuPct)) && Number(cpuPct) >= 0;
    if ($('mon-cpu-pct')) $('mon-cpu-pct').textContent = hasCpu ? Number(cpuPct).toFixed(0) : '—';
    if ($('mon-cpu-sub')) {
      const cores = Number(hw.cpu_physical_cores || hw.cpu_logical_cores || 0);
      const threads = Number(hw.cpu_configured_threads || hw.cpu_logical_cores || 0);
      $('mon-cpu-sub').textContent = cores > 0
        ? t('monCoresThreadsFmt', { cores, threads })
        : '—';
    }
    renderSparkline($('mon-spark-cpu'), hist.cpu_pct, {
      fixedMax: 100,
    });

    // 5. System RAM
    const ramUsed = Number(hw.ram_used_bytes || 0);
    const ramTotal = Number(hw.ram_total_bytes || 0);
    const ramAvail = Number(hw.ram_avail_bytes || 0);
    const ramTotalGb = ramTotal / (1024 * 1024 * 1024);
    if ($('mon-ram-used')) $('mon-ram-used').textContent = ramUsed > 0 ? fmtGb(ramUsed) : '—';
    if ($('mon-ram-total')) $('mon-ram-total').textContent = ramTotal > 0 ? (' / ' + fmtGb(ramTotal) + ' GB') : ' GB';
    const pleBadge = $('mon-ple-badge');
    if (pleBadge) {
      const hasPle = Boolean(eng.ple_host_ram);
      pleBadge.classList.toggle('hidden', !hasPle);
      if (hasPle) {
        const pleGib = Number(eng.ple_ram_gib || 0);
        pleBadge.textContent = pleGib > 0 ? t('monPleRamFmt', { gib: pleGib.toFixed(2) }) : 'PLE RAM';
      }
    }
    if ($('mon-ram-sub')) {
      $('mon-ram-sub').textContent = ramAvail > 0
        ? t('monRamAvailFmt', { avail: fmtGb(ramAvail) + ' GB' })
        : '—';
    }
    renderSparkline($('mon-spark-ram'), hist.ram_used_gb, {
      fixedMax: ramTotalGb > 0 ? ramTotalGb : 0,
    });

    // 6. Disk I/O
    const diskR = metric(hw.disk_read_mb_s);
    const diskW = metric(hw.disk_write_mb_s);
    if ($('mon-disk-read')) $('mon-disk-read').textContent = diskR === null ? '—' : diskR.toFixed(1);
    if ($('mon-disk-write')) $('mon-disk-write').textContent = t('monDiskWriteFmt', { val: diskW === null ? '—' : diskW.toFixed(1) });
    renderSparkline($('mon-spark-disk'), hist.disk_read_mbs);

    // 7. MoE Experts or Dense Model Runtime
    if ($('mon-experts-title')) {
      $('mon-experts-title').textContent = t(isMoe ? 'monKpiExperts' : 'monKpiRuntime');
    }
    if (isMoe) {
      const ev = Number(eng.experts_vram || 0);
      const et = Math.max(1, Number(eng.experts_total || 1));
      const pct = clampPct((ev / et) * 100);
      const ramGib = Number(eng.experts_ram_gib || 0);
      const hitRate = metric(eng.vram_hit_rate);
      if ($('mon-experts-val')) $('mon-experts-val').textContent = fmtInt(ev);
      if ($('mon-experts-pct')) $('mon-experts-pct').textContent = ' / ' + fmtInt(et) + ' · ' + pct.toFixed(1) + '%';
      if ($('mon-experts-sub')) {
        $('mon-experts-sub').textContent = hitRate !== null
          ? t('monExpertsRamHitFmt', { gib: ramGib.toFixed(2), hit: clampPct(hitRate).toFixed(1) + '%' })
          : t('monExpertsRamOnlyFmt', { gib: ramGib.toFixed(2) });
      }
      if ($('mon-experts-bar-vram')) $('mon-experts-bar-vram').style.width = pct.toFixed(1) + '%';
      if ($('mon-experts-bar-ram')) $('mon-experts-bar-ram').style.width = (100 - pct).toFixed(1) + '%';
    } else {
      const layers = Number(eng.layers || 0);
      const linear = Number(eng.linear_layers || 0);
      if ($('mon-experts-val')) $('mon-experts-val').textContent = model.backend || 'dense';
      if ($('mon-experts-pct')) $('mon-experts-pct').textContent = model.kv_type ? (' · ' + model.kv_type) : '';
      if ($('mon-experts-sub')) {
        $('mon-experts-sub').textContent = layers > 0
          ? (linear > 0 ? t('monLayersFmt', { layers, linear }) : t('monDenseLayersFmt', { layers }))
          : ('Batch B' + (model.max_decode_batch_size || 1) + ' · Chunk ' + (model.prefill_chunk_size || 0));
      }
      if ($('mon-experts-bar-vram')) $('mon-experts-bar-vram').style.width = '0%';
      if ($('mon-experts-bar-ram')) $('mon-experts-bar-ram').style.width = '0%';
    }

    // 8. Prefix Cache & MTP
    const reused = Number(eng.prefix_cache_reused_tokens || 0);
    const hits = Number(eng.prefix_cache_hits || 0);
    if ($('mon-prefix-reused')) $('mon-prefix-reused').textContent = fmtCompact(reused);
    if ($('mon-prefix-hits')) $('mon-prefix-hits').textContent = t('monHitsFmt', { hits: fmtInt(hits) });
    const dflash2Enabled = Boolean(eng.dflash2_enabled);
    const dfBlock = Number(eng.dflash2_block_size) || 0;
    const mtpBadge = $('mon-mtp-badge');
    if (mtpBadge) {
      if (dflash2Enabled) {
        mtpBadge.className = 'mon-mini-badge mon-badge-emerald mono';
        mtpBadge.textContent = dfBlock > 0 ? t('monDflash2OnFmt', { b: dfBlock }) : t('monDflash2On');
      } else if (eng.mtp_enabled) {
        mtpBadge.className = 'mon-mini-badge mon-badge-emerald mono';
        mtpBadge.textContent = t('monMtpOnFmt', {
          w: eng.mtp_width || 2,
          draft: eng.mtp_draft_slots || 0,
        });
      } else {
        mtpBadge.className = 'mon-mini-badge mono';
        mtpBadge.textContent = t('monMtpOff');
      }
    }
    if ($('mon-mtp-detail')) {
      const parts = [];
      if (dflash2Enabled) {
        if (eng.dflash2_quant) parts.push(String(eng.dflash2_quant));
        parts.push(t('monDflash2GreedyTag'));
      } else {
        if (eng.mtp_accept_rate !== null && eng.mtp_accept_rate !== undefined && Number.isFinite(Number(eng.mtp_accept_rate))) {
          parts.push(t('monMtpAcceptShortFmt', { pct: Number(eng.mtp_accept_rate).toFixed(1) }));
        }
        if (eng.mtp_avg_window !== null && eng.mtp_avg_window !== undefined && Number.isFinite(Number(eng.mtp_avg_window))) {
          parts.push(t('monMtpWinShortFmt', { win: Number(eng.mtp_avg_window).toFixed(2) }));
        }
      }
      if (eng.prefix_cache_idle_sessions !== undefined) {
        parts.push(t('lblIdleSessions') + ': ' + eng.prefix_cache_idle_sessions);
      }
      $('mon-mtp-detail').textContent = parts.join(' · ');
    }

    // Inference readouts — context and resources
    const ctxUsed = Math.max(0, Number(eng.context_used_tokens) || 0);
    const ctxCap = Math.max(1, Number(eng.context_capacity_tokens || model.context_tokens) || 1);
    const ctxPct = clampPct((ctxUsed / ctxCap) * 100);
    const ringEl = $('mon-ring-fill');
    if (ringEl) {
      const offset = RING_CIRCUMFERENCE * (1 - ctxPct / 100);
      ringEl.setAttribute('stroke-dashoffset', offset.toFixed(2));
    }
    if ($('mon-ring-pct')) $('mon-ring-pct').textContent = Math.round(ctxPct) + '%';
    if ($('mon-ring-sub')) $('mon-ring-sub').textContent = fmtCompact(ctxUsed) + ' / ' + fmtCompact(ctxCap);
    if ($('mon-ctx-ratio-badge')) $('mon-ctx-ratio-badge').textContent = fmtInt(ctxUsed) + ' tok';

    setReadout('vram', vramTotal > 0 ? fmtGb(vramUsed) + ' / ' + fmtGb(vramTotal) + ' GB' : '—',
      vramTotal > 0 ? 100 * vramUsed / vramTotal : 0);
    const active = rawModelState === 'generating' || rawModelState === 'reading';
    const prefixPrompt = metric(active ? st.active_prompt_tokens : spd.last_prompt_tokens);
    const prefixCached = metric(active ? st.active_cached_tokens : spd.last_cached_tokens);
    const prefixPct = prefixPrompt > 0 && prefixCached !== null ? clampPct(100 * prefixCached / prefixPrompt) : null;
    $('mon-res-prefix-label').textContent = t(active ? 'monBarPrefixReuse' : 'monBarLastPrefixReuse');
    setReadout('prefix', prefixPct === null ? '—' : prefixPct.toFixed(1) + '%', prefixPct);
    const mtpBarLbl = $('mon-res-mtp-label');
    if (dflash2Enabled) {
      if (mtpBarLbl) mtpBarLbl.textContent = t('monBarDflash2Mode');
      setReadout('mtp', dfBlock > 0 ? t('monDflash2BarValFmt', { b: dfBlock }) : t('monDflash2BarVal'), 100);
    } else {
      if (mtpBarLbl) mtpBarLbl.textContent = t('monBarMtpAccept');
      const acceptPct = eng.mtp_enabled ? metric(eng.mtp_accept_rate) : null;
      setReadout('mtp', acceptPct === null ? '—' : clampPct(acceptPct).toFixed(1) + '%', acceptPct);
    }
    const busySlots = metric(st.active_requests);
    const maxSlots = metric(model.max_sessions);
    setReadout('slots', busySlots !== null && maxSlots > 0 ? fmtInt(busySlots) + ' / ' + fmtInt(maxSlots) : '—',
      busySlots !== null && maxSlots > 0 ? 100 * busySlots / maxSlots : 0);

    // Expert residency and live worker slots
    drawExpertHexGrid(eng, Boolean(opts.forceHex), false);
    renderWorkersPanel(data);
    renderSlots(data.slots, model.max_sessions, Boolean(eng.mtp_enabled), dflash2Enabled, model);

    // D. Recent Requests Table
    renderRecentRequests(data.recent_requests);

    // D2. Runtime VRAM Yield & Tiered Session State Cache Panels
    renderRuntimeLifecycle(data.runtime);
    renderStateCachePanel(data.state_cache);

    // E. Bottom Live Log Ticker
    if (log && log.message) {
      if ($('mon-ticker-ts')) $('mon-ticker-ts').textContent = log.timestamp || '--:--:--';
      if ($('mon-ticker-src')) $('mon-ticker-src').textContent = log.source || 'server';
      if ($('mon-ticker-msg')) $('mon-ticker-msg').textContent = String(log.message);
    }
    if ($('mon-ticker-stats')) {
      $('mon-ticker-stats').textContent = t('monTickerStatsFmt', {
        reqs: fmtInt(spd.total_requests_served || 0),
        toks: fmtInt(spd.total_tokens_generated || 0),
      });
    }
  }

  function setInlineFeedback(elId, text, isError = false) {
    const el = $(elId);
    if (!el) return;
    if (!text) {
      el.textContent = '';
      el.classList.add('hidden');
      return;
    }
    el.textContent = text;
    el.classList.toggle('is-error', Boolean(isError));
    el.classList.remove('hidden');
  }

  async function extractApiError(res) {
    let detail = 'HTTP ' + res.status;
    if (typeof res.json === 'function') {
      try {
        const body = await res.json();
        const msg = body && ((body.error && body.error.message) || body.error || body.message);
        if (typeof msg === 'string' && msg.trim()) detail = msg.trim();
      } catch {}
    }
    return detail;
  }

  function renderRuntimeLifecycle(rt) {
    const card = $('mon-yield-card');
    if (!card) return;
    if (!rt || typeof rt !== 'object') {
      if (mon.lastRuntimeKey !== 'hidden') {
        mon.lastRuntimeKey = 'hidden';
        card.classList.add('hidden');
      }
      return;
    }
    const st = String(rt.state || 'active').toLowerCase();
    const lv = String(rt.level || 'none');
    const leaseId = String(rt.lease_id || '');
    const leaseRemMs = Number(rt.lease_remaining_ms) || 0;
    const reason = String(rt.reason || '');
    const reclaimed = Number(rt.vram_reclaimed_bytes) || 0;
    const before = Number(rt.vram_before_bytes) || 0;
    const after = Number(rt.vram_after_bytes) || 0;
    const saved = Number(rt.preserved_sessions) || 0;
    const restored = Number(rt.last_restored_sessions) || 0;
    const exported = Number(rt.exported_bytes) || 0;
    const yields = Number(rt.yield_count) || 0;
    const resumes = Number(rt.resume_count) || 0;
    const lastErr = String(rt.last_error || '');
    mon.lastLeaseId = leaseId;

    const sig = [
      st, lv, leaseId, Math.floor(leaseRemMs / 1000), reason,
      reclaimed, before, after, saved, restored, exported, yields, resumes, lastErr,
      mon.yieldBusy ? 1 : 0, t('monYieldTitle'),
    ].join('|');
    if (mon.lastRuntimeKey === sig) return;
    mon.lastRuntimeKey = sig;

    card.classList.remove('hidden');
    const badge = $('mon-yield-state-badge');
    if (badge) {
      const stateKeyMap = {
        active: 'monYieldStateActive',
        draining: 'monYieldStateDraining',
        suspending: 'monYieldStateSuspending',
        suspended: 'monYieldStateSuspended',
        resuming: 'monYieldStateResuming',
      };
      const label = t(stateKeyMap[st] || 'monYieldStateActive');
      badge.textContent = (st === 'suspended' && lv && lv !== 'none')
        ? (label + ' · ' + (lv === 'kv_only' ? 'L1' : 'L2'))
        : label;
      badge.setAttribute('data-yield-state', st);
    }

    const leaseBadge = $('mon-yield-lease-badge');
    if (leaseBadge) {
      if (leaseId || reason) {
        const displayId = leaseId || reason;
        leaseBadge.textContent = leaseRemMs > 0
          ? t('monYieldLeaseFmt', { id: displayId, sec: Math.ceil(leaseRemMs / 1000) })
          : t('monYieldLeaseNoTtlFmt', { id: displayId });
        leaseBadge.classList.remove('hidden');
      } else {
        leaseBadge.classList.add('hidden');
      }
    }

    const recEl = $('mon-yield-reclaimed');
    if (recEl) {
      recEl.textContent = t('monYieldReclaimedFmt', {
        reclaimed: fmtBytesAuto(reclaimed),
        before: fmtBytesAuto(before),
        after: fmtBytesAuto(after),
      });
    }
    const sesEl = $('mon-yield-sessions');
    if (sesEl) {
      sesEl.textContent = t('monYieldSessionsFmt', {
        saved: fmtInt(saved),
        restored: fmtInt(restored),
        exported: fmtBytesAuto(exported),
      });
    }
    const cycEl = $('mon-yield-cycles');
    if (cycEl) {
      cycEl.textContent = t('monYieldCyclesFmt', {
        yields: fmtInt(yields),
        resumes: fmtInt(resumes),
      });
    }

    const transitioning = st === 'draining' || st === 'suspending' || st === 'resuming' || mon.yieldBusy;
    const isSuspended = st === 'suspended';
    const pf = rt.prefetch && typeof rt.prefetch === 'object' ? rt.prefetch : null;
    const pfRunning = pf && pf.state === 'running';
    const l1Btn = $('mon-yield-l1-btn');
    const l2Btn = $('mon-yield-l2-btn');
    const pfBtn = $('mon-yield-prefetch-btn');
    const resBtn = $('mon-yield-resume-btn');
    if (l1Btn) l1Btn.disabled = transitioning || isSuspended;
    if (l2Btn) l2Btn.disabled = transitioning || (isSuspended && lv === 'full_vram_yield');
    if (pfBtn) pfBtn.disabled = transitioning || !isSuspended || Boolean(pfRunning);
    if (resBtn) resBtn.disabled = transitioning || !isSuspended;

    if (lastErr && !mon.yieldBusy) {
      setInlineFeedback('mon-yield-feedback', lastErr, true);
    }
  }

  function renderStateCachePanel(sc) {
    const card = $('mon-sc-card');
    if (!card) return;
    if (!sc || typeof sc !== 'object') {
      if (mon.lastStateCacheKey !== 'hidden') {
        mon.lastStateCacheKey = 'hidden';
        card.classList.add('hidden');
      }
      return;
    }
    const enabled = Boolean(sc.enabled);
    const ramUsed = Number(sc.ram_used_bytes) || 0;
    const ramMax = Number(sc.ram_max_bytes) || 0;
    const ramEntries = Number(sc.ram_entries) || 0;
    const diskUsed = Number(sc.disk_used_bytes) || 0;
    const diskMax = Number(sc.disk_max_bytes) || 0;
    const diskEntries = Number(sc.disk_entries) || 0;
    const hits = Number(sc.restore_hits) || 0;
    const partial = Number(sc.partial_restore_hits) || 0;
    const misses = Number(sc.restore_misses) || 0;
    const spills = Number(sc.spills_stored) || 0;
    const dw = Number(sc.disk_writes) || 0;
    const dr = Number(sc.disk_reads) || 0;
    const fail = (Number(sc.restore_failures) || 0) + (Number(sc.checksum_failures) || 0);
    const entries = Array.isArray(sc.entries) ? sc.entries : [];

    const entriesSig = entries.map((e) => [
      e.id, e.tier, e.token_count, e.byte_size, e.hit_count,
      e.pinned ? 1 : 0, e.yield_preserved ? 1 : 0, e.has_draft_state ? 1 : 0,
    ].join(':')).join(';');
    const sig = [
      enabled ? 1 : 0, ramUsed, ramMax, ramEntries, diskUsed, diskMax, diskEntries,
      hits, partial, misses, spills, dw, dr, fail, mon.cacheBusy ? 1 : 0, entriesSig,
      t('monScTitle'),
    ].join('|');
    if (mon.lastStateCacheKey === sig) return;
    mon.lastStateCacheKey = sig;

    card.classList.remove('hidden');
    const statusBadge = $('mon-sc-status-badge');
    if (statusBadge) {
      statusBadge.textContent = enabled ? t('monScEnabled') : t('monScDisabled');
    }

    const ramPct = ramMax > 0 ? clampPct(100 * ramUsed / ramMax) : 0;
    const diskPct = diskMax > 0 ? clampPct(100 * diskUsed / diskMax) : 0;
    if ($('mon-sc-ram-val')) {
      $('mon-sc-ram-val').textContent = t('monScTierUsageFmt', {
        used: fmtBytesAuto(ramUsed), max: fmtBytesAuto(ramMax), n: fmtInt(ramEntries),
      });
    }
    if ($('mon-sc-ram-fill')) $('mon-sc-ram-fill').style.width = ramPct.toFixed(1) + '%';
    if ($('mon-sc-disk-val')) {
      $('mon-sc-disk-val').textContent = t('monScTierUsageFmt', {
        used: fmtBytesAuto(diskUsed), max: fmtBytesAuto(diskMax), n: fmtInt(diskEntries),
      });
    }
    if ($('mon-sc-disk-fill')) $('mon-sc-disk-fill').style.width = diskPct.toFixed(1) + '%';

    const statsLine = $('mon-sc-stats-line');
    if (statsLine) {
      statsLine.textContent = t('monScStatsFmt', {
        hits: fmtInt(hits), partial: fmtInt(partial), misses: fmtInt(misses),
        spills: fmtInt(spills), dw: fmtInt(dw), dr: fmtInt(dr), fail: fmtInt(fail),
      });
    }

    const flushBtn = $('mon-sc-flush-btn');
    const clearBtn = $('mon-sc-clear-btn');
    if (flushBtn) flushBtn.disabled = mon.cacheBusy || !enabled || !sc.disk_enabled;
    if (clearBtn) clearBtn.disabled = mon.cacheBusy || !enabled || entries.length === 0;

    const tbody = $('mon-sc-entries-body');
    if (tbody) {
      if (entries.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6" class="muted">' + esc(t('monScEmpty')) + '</td></tr>';
      } else {
        tbody.innerHTML = entries.map((e) => {
          const idNum = Number(e.id) || 0;
          const pinned = Boolean(e.pinned);
          const tags = [
            pinned ? '<span class="mon-sc-tag">PIN</span>' : '',
            e.yield_preserved ? '<span class="mon-sc-tag">YLD</span>' : '',
            e.has_draft_state ? '<span class="mon-sc-tag">DFT</span>' : '',
          ].join('');
          return '<tr>'
            + '<td>#' + esc(idNum) + tags + '</td>'
            + '<td>' + esc(String(e.tier || 'ram').toUpperCase()) + '</td>'
            + '<td>' + esc(fmtCompact(e.token_count || 0)) + '</td>'
            + '<td>' + esc(fmtBytesAuto(e.byte_size || 0)) + '</td>'
            + '<td>' + esc(fmtInt(e.hit_count || 0)) + '</td>'
            + '<td><span class="mon-sc-row-actions">'
            + '<button type="button" class="mon-sc-mini-btn mon-sc-pin-btn' + (pinned ? ' is-pinned' : '') + '"'
            + ' data-entry-id="' + esc(idNum) + '" data-pinned="' + (pinned ? '1' : '0') + '">'
            + esc(pinned ? t('monScUnpin') : t('monScPin')) + '</button>'
            + '<button type="button" class="mon-sc-mini-btn mon-sc-evict-btn" data-entry-id="' + esc(idNum) + '">'
            + esc(t('monScEvict')) + '</button>'
            + '</span></td>'
            + '</tr>';
        }).join('');
      }
    }
  }

  function synthesizeFromHealth(h) {
    if (!h) return null;
    const pc = h.prefix_cache || {};
    const mem = h.memory || {};
    const rm = (h.runtime_memory && h.runtime_memory.memory) || {};
    const cnt = h.counters || {};
    const activeCount = Number(h.active_requests) || 0;
    const isInit = h.status === 'initializing' || h.initializing === true;
    const isErr = h.status === 'faulted' || h.status === 'closed';
    const modelState = isInit ? 'initializing' : (isErr ? 'error' : (activeCount > 0 ? 'generating' : 'idle'));

    const recent = Array.isArray(h.recent_requests) ? h.recent_requests.map((r) => ({
      id: r.id || '',
      timestamp_ms: Number(r.timestamp_ms) || 0,
      status: r.status || 'completed',
      prompt_tokens: Number(r.prompt_tokens) || 0,
      cached_prompt_tokens: Number(r.cached_prompt_tokens) || 0,
      generated_tokens: metric(r.generated_tokens),
      decode_tok_per_s: Number(r.decode_tok_per_s) || 0,
      prefill_tok_per_s: Number(r.prefill_tok_per_s) || 0,
      ttft_ms: metric(r.ttft_ms),
      duration_ms: Number(r.duration_ms) || 0,
    })) : [];

    const latest = recent.reduce((a, r) => !a || r.timestamp_ms > a.timestamp_ms ? r : a, null);
    const maxSessions = Number(h.max_sessions) || 1;
    const slots = [];
    for (let i = 0; i < maxSessions; i++) {
      slots.push({
        slot: i + 1,
        state: i < activeCount ? 'generating' : 'idle',
        session_id: 0,
        locked: false,
        mode: 'idle',
        live_tok_per_s: 0,
        last_tok_per_s: 0,
        output_tokens: 0,
        max_new_tokens: Number(h.max_new_tokens) || 0,
        prompt_tokens: 0,
        cached_tokens: 0,
        context_used: 0,
        context_capacity: Number(h.context_tokens) || 0,
        cache_hit_pct: 0,
        prefill_tok_per_s: 0,
      });
    }

    return {
      timestamp_ms: Date.now(),
      uptime_s: 0,
      model: {
        id: h.model || '--',
        backend: h.backend || '--',
        kv_type: h.kv_type || '--',
        context_tokens: Number(h.context_tokens) || 0,
        max_sessions: maxSessions,
        dp_size: Number(h.dp_size) || 1,
        pp_mode: Boolean(h.pp_mode),
        pp_stages: Number(h.pp_stages) || 0,
        pp_devices: Array.isArray(h.pp_devices) ? h.pp_devices : [],
        pp_device_luids: Array.isArray(h.pp_device_luids) ? h.pp_device_luids : [],
        pp_stage_layers: h.pp_stage_layers || '',
        pd_mode: Boolean(h.pd_mode),
        prefill_workers: Number(h.prefill_workers) || 0,
        decode_workers: Number(h.decode_workers) || 0,
        healthy_prefill_workers: Number(h.healthy_prefill_workers) || 0,
        healthy_decode_workers: Number(h.healthy_decode_workers) || 0,
        pd_min_prefill_tokens: Number(h.pd_min_prefill_tokens) || 0,
        pd_routed_requests: Number(h.pd_routed_requests) || 0,
        pd_bypassed_requests: Number(h.pd_bypassed_requests) || 0,
        pd_fallback_requests: Number(h.pd_fallback_requests) || 0,
        pd_last_transfer_bytes: Number(h.pd_last_transfer_bytes) || 0,
        pd_last_transfer_ms: Number(h.pd_last_transfer_ms) || 0,
        max_decode_batch_size: Number(h.max_decode_batch_size) || 1,
        prefill_chunk_size: Number(h.prefill_chunk_size) || 0,
        host: h.host || '127.0.0.1',
        port: Number(h.port) || 8080,
      },
      state: {
        model_state: modelState,
        phase: activeCount > 0 ? 'generating' : 'idle',
        active_requests: activeCount,
        queued_requests: 0,
        active_tokens_generated: null,
        active_prompt_tokens: null,
        active_cached_tokens: null,
        active_max_new_tokens: Number(h.max_new_tokens) || 0,
        active_progress_pct: 0,
        error_message: '',
      },
      speed: {
        decode_tok_per_s: 0,
        last_decode_tok_per_s: latest?.decode_tok_per_s ?? 0,
        prefill_tok_per_s: latest?.prefill_tok_per_s ?? 0,
        last_ttft_ms: latest?.ttft_ms ?? null,
        last_prompt_tokens: latest?.prompt_tokens ?? null,
        last_cached_tokens: latest?.cached_prompt_tokens ?? null,
        total_requests_served: Number(cnt.completed) || 0,
        total_tokens_generated: 0,
      },
      hardware: {
        gpu_name: 'GPU',
        gpu_load_pct: null,
        gpu_count: 0,
        gpus: [],
        vram_used_bytes: Number(rm.device_bytes || mem.model_resident_device_bytes_at_load) || 0,
        vram_budget_bytes: Number(mem.max_device_bytes) || 0,
        vram_total_bytes: 0,
        usm_device_bytes: Number(rm.device_bytes || mem.model_resident_device_bytes_at_load) || 0,
        cpu_pct: null,
        cpu_physical_cores: 0,
        cpu_logical_cores: 0,
        cpu_configured_threads: 0,
        ram_used_bytes: 0,
        ram_total_bytes: 0,
        ram_avail_bytes: 0,
        disk_read_mb_s: null,
        disk_write_mb_s: null,
      },
      engine: {
        is_moe: false,
        experts_vram: 0,
        experts_ram: 0,
        experts_total: 0,
        experts_ram_gib: 0,
        vram_hit_rate: 0,
        ple_host_ram: false,
        ple_ram_gib: 0,
        mtp_enabled: false,
        mtp_width: 0,
        mtp_draft_slots: 0,
        prefix_cache_enabled: Boolean(pc.enabled),
        prefix_cache_hits: Number(pc.hits) || 0,
        prefix_cache_reused_tokens: Number(pc.reused_tokens) || 0,
        prefix_cache_idle_sessions: Number(pc.idle_sessions) || 0,
        context_used_tokens: 0,
        context_capacity_tokens: Number(h.context_tokens) || 0,
      },
      slots,
      workers: Array.isArray(h.dp_workers) ? h.dp_workers.map((w) => ({
        index: Number(w.index) || 0,
        role: w.role || 'unified',
        device_selector: w.device_selector || '',
        status: w.status || 'unknown',
        active_requests: Number(w.active_requests) || 0,
        max_sessions: Number(w.max_sessions) || 0,
        cached_sessions: Number(w.cached_sessions) || 0,
        prefix_hits: Number(w.prefix_hits) || 0,
        reused_tokens: Number(w.reused_tokens) || 0,
        total_served: Number(w.total_served) || 0,
        total_failed: Number(w.total_failed) || 0,
        live_decode_tok_per_s: 0,
        usm_device_bytes: 0,
      })) : [],
      history: {
        interval_ms: 1000,
        decode_tps: [],
        prefill_tps: [],
        gpu_load_pct: [],
        vram_used_gb: [],
        cpu_pct: [],
        ram_used_gb: [],
        disk_read_mbs: [],
        disk_write_mbs: [],
      },
      recent_requests: recent,
      latest_log: null,
    };
  }

  function setFallbackState(nextFallback) {
    const next = Boolean(nextFallback);
    if (mon.isFallback === next) return;
    mon.isFallback = next;
    if (mon.host && typeof mon.host.onFallbackChange === 'function') {
      mon.host.onFallbackChange(mon.isFallback);
    }
  }

  function renderTelemetryError(errDesc) {
    mon.telemetryError = errDesc || null;
    if (!mon.active) return;

    const fb = $('mon-fallback-banner');
    if (fb) fb.classList.add('hidden');

    const pillsWrap = $('mon-state-pills');
    if (pillsWrap) {
      for (const pill of pillsWrap.querySelectorAll('.mon-state-pill')) {
        pill.classList.toggle('is-active', pill.dataset.state === 'error');
      }
    }

    const errMsgEl = $('mon-state-error-msg');
    if (errMsgEl) {
      const msg = errDesc ? t(errDesc.key, errDesc.vars) : '';
      errMsgEl.textContent = msg;
      errMsgEl.classList.toggle('hidden', !msg);
    }
  }

  function telemetryHttpErrorDescriptor(status) {
    const code = Number(status) || 0;
    if (code === 401 || code === 403) {
      return { key: 'monErrTelemetryAuthFmt', vars: { status: code } };
    }
    return { key: 'monErrTelemetryHttpFmt', vars: { status: code || '?' } };
  }

  function cancelInFlightPoll() {
    mon.pollGeneration += 1;
    mon.pendingRefresh = false;
    if (mon.pollAbortController) {
      const ctrl = mon.pollAbortController;
      mon.pollAbortController = null;
      try {
        ctrl.abort();
      } catch { /* ignore */ }
    }
    mon.inFlight = false;
  }

  function requestTelemetryRefresh() {
    if (!mon.active || document.hidden) return Promise.resolve();
    if (mon.inFlight) {
      mon.pendingRefresh = true;
      return Promise.resolve();
    }
    return pollTelemetry();
  }

  async function pollTelemetry() {
    if (!mon.active || document.hidden || mon.inFlight) return;
    const gen = ++mon.pollGeneration;
    const AbortControllerCtor = typeof AbortController === 'function'
      ? AbortController
      : (window && typeof window.AbortController === 'function' ? window.AbortController : null);
    const ctrl = AbortControllerCtor ? new AbortControllerCtor() : null;
    mon.pollAbortController = ctrl;
    mon.inFlight = true;
    clearTimer();
    try {
      const fetchInit = { skipAuthPrompt: true, cache: 'no-store' };
      if (ctrl) fetchInit.signal = ctrl.signal;
      const resp = await apiFetch('/api/telemetry', fetchInit);
      if (gen !== mon.pollGeneration || !mon.active || document.hidden) return;
      if (resp.ok) {
        const data = await resp.json();
        if (gen !== mon.pollGeneration || !mon.active || document.hidden) return;
        mon.telemetryError = null;
        setFallbackState(false);

        renderTelemetry(data);
        return;
      }
      // Graceful fallback only when /api/telemetry is unsupported (404/405/501) and /health is reachable
      const isUnsupported = resp.status === 404 || resp.status === 405 || resp.status === 501;
      if (isUnsupported && mon.host && typeof mon.host.getLastHealth === 'function') {
        const h = mon.host.getLastHealth();
        if (h) {
          mon.telemetryError = null;
          setFallbackState(true);
          renderTelemetry(synthesizeFromHealth(h));
          return;
        }
      }
      setFallbackState(false);
      renderTelemetryError(telemetryHttpErrorDescriptor(resp.status));
    } catch {
      if (gen !== mon.pollGeneration || !mon.active || document.hidden || (ctrl && ctrl.signal && ctrl.signal.aborted)) {
        return;
      }
      setFallbackState(false);
      renderTelemetryError({ key: 'monErrTelemetryOffline' });
    } finally {
      if (mon.pollAbortController === ctrl) {
        mon.pollAbortController = null;
      }
      if (gen !== mon.pollGeneration) return;
      mon.inFlight = false;
      if (mon.pendingRefresh && mon.active && !document.hidden) {
        mon.pendingRefresh = false;
        pollTelemetry();
        return;
      }
      schedulePoll();
    }
  }

  function clearTimer() {
    if (mon.timer) {
      clearTimeout(mon.timer);
      mon.timer = null;
    }
  }

  function schedulePoll() {
    clearTimer();
    if (!mon.active || document.hidden || mon.inFlight) return;
    mon.timer = setTimeout(() => {
      mon.timer = null;
      if (!mon.active || document.hidden) return;
      pollTelemetry();
    }, 1000);
  }

  function bindMonitorEvents() {
    const slotsGrid = $('mon-slots-grid');
    if (slotsGrid) {
      slotsGrid.addEventListener('click', async (event) => {
        const btn = event.target && typeof event.target.closest === 'function'
          ? event.target.closest('.mon-slot-lock-btn')
          : null;
        if (!btn || btn.disabled) return;
        const sid = Number(btn.getAttribute('data-session-id') || 0);
        if (!(sid > 0)) return;
        const currentlyLocked = btn.getAttribute('data-locked') === '1';
        btn.disabled = true;
        try {
          const res = await apiFetch('/api/cache/lock', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: sid, locked: !currentlyLocked }),
          });
          if (!res.ok) {
            let detail = 'HTTP ' + res.status;
            if (typeof res.json === 'function') {
              try {
                const body = await res.json();
                const msg = body && ((body.error && body.error.message) || body.error || body.message);
                if (typeof msg === 'string' && msg.trim()) detail = msg.trim();
              } catch { /* ignore body parse error */ }
            }
            throw new Error(detail);
          }
          await requestTelemetryRefresh();
        } catch (err) {
          const detail = (err && err.message) ? String(err.message) : t('monUnavailable');
          const errText = t('monErrSlotLockFmt', { detail });
          if (mon.host && typeof mon.host.showToast === 'function') {
            mon.host.showToast(errText, 'err', 4000);
          } else {
            const errMsgEl = $('mon-state-error-msg');
            if (errMsgEl) {
              errMsgEl.textContent = errText;
              errMsgEl.classList.remove('hidden');
            }
          }
          await requestTelemetryRefresh();
        } finally {
          if (btn.isConnected) btn.disabled = false;
        }
      });
    }

    const toggleBtn = $('mon-recent-toggle');
    if (toggleBtn) {
      toggleBtn.addEventListener('click', () => {
        mon.showAllRequests = !mon.showAllRequests;
        mon.lastRecentKey = '';
        if (mon.lastData) renderRecentRequests(mon.lastData.recent_requests);
      });
    }

    const ticker = $('mon-log-ticker');
    if (ticker) {
      ticker.addEventListener('click', () => {
        if (mon.host && typeof mon.host.openLogsModal === 'function') {
          mon.host.openLogsModal(true);
        } else if (window.AilaExtras && typeof window.AilaExtras.openLogsModal === 'function') {
          window.AilaExtras.openLogsModal(true);
        }
      });
    }

    const rawHealthBtn = $('mon-raw-health-btn');
    if (rawHealthBtn) {
      rawHealthBtn.addEventListener('click', () => {
        if (mon.host && typeof mon.host.openHealthModal === 'function') {
          mon.host.openHealthModal(true);
        }
      });
    }

    async function triggerYield(level) {
      if (mon.yieldBusy) return;
      mon.yieldBusy = true;
      mon.lastRuntimeKey = '';
      if (mon.lastData && mon.lastData.runtime) renderRuntimeLifecycle(mon.lastData.runtime);
      setInlineFeedback('mon-yield-feedback', t('monYieldBusy'), false);
      try {
        const autoBox = $('mon-yield-autoresume');
        const autoResume = autoBox ? Boolean(autoBox.checked) : true;
        const res = await apiFetch('/api/runtime/yield', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ level, reason: 'webui_manual', auto_resume: autoResume }),
        });
        if (!res.ok) {
          throw new Error(await extractApiError(res));
        }
        const body = typeof res.json === 'function' ? await res.json() : {};
        const rt = body && body.runtime ? body.runtime : {};
        setInlineFeedback('mon-yield-feedback', t('monYieldOkFmt', {
          reclaimed: fmtBytesAuto(rt.vram_reclaimed_bytes || 0),
          saved: fmtInt(rt.preserved_sessions || 0),
        }), false);
        requestTelemetryRefresh();
      } catch (err) {
        setInlineFeedback('mon-yield-feedback', (err && err.message) ? err.message : String(err), true);
      } finally {
        mon.yieldBusy = false;
        mon.lastRuntimeKey = '';
        if (mon.lastData && mon.lastData.runtime) renderRuntimeLifecycle(mon.lastData.runtime);
      }
    }

    const yieldL1Btn = $('mon-yield-l1-btn');
    if (yieldL1Btn) yieldL1Btn.addEventListener('click', () => triggerYield('kv_only'));
    const yieldL2Btn = $('mon-yield-l2-btn');
    if (yieldL2Btn) yieldL2Btn.addEventListener('click', () => triggerYield('full_vram_yield'));

    const prefetchBtn = $('mon-yield-prefetch-btn');
    if (prefetchBtn) {
      prefetchBtn.addEventListener('click', async () => {
        if (mon.yieldBusy) return;
        try {
          const res = await apiFetch('/api/runtime/prefetch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: '{}',
          });
          if (!res.ok) throw new Error(await extractApiError(res));
          setInlineFeedback('mon-yield-feedback', t('monYieldPrefetchStarted'), false);
          requestTelemetryRefresh();
        } catch (err) {
          setInlineFeedback('mon-yield-feedback', (err && err.message) ? err.message : String(err), true);
        }
      });
    }

    const resumeBtn = $('mon-yield-resume-btn');
    if (resumeBtn) {
      resumeBtn.addEventListener('click', async () => {
        if (mon.yieldBusy) return;
        mon.yieldBusy = true;
        mon.lastRuntimeKey = '';
        if (mon.lastData && mon.lastData.runtime) renderRuntimeLifecycle(mon.lastData.runtime);
        setInlineFeedback('mon-yield-feedback', t('monYieldBusy'), false);
        try {
          const payload = mon.lastLeaseId ? { lease_id: mon.lastLeaseId } : {};
          const res = await apiFetch('/api/runtime/resume', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          if (!res.ok) {
            throw new Error(await extractApiError(res));
          }
          setInlineFeedback('mon-yield-feedback', t('monYieldResumeOk'), false);
          requestTelemetryRefresh();
        } catch (err) {
          setInlineFeedback('mon-yield-feedback', (err && err.message) ? err.message : String(err), true);
        } finally {
          mon.yieldBusy = false;
          mon.lastRuntimeKey = '';
          if (mon.lastData && mon.lastData.runtime) renderRuntimeLifecycle(mon.lastData.runtime);
        }
      });
    }

    const scFlushBtn = $('mon-sc-flush-btn');
    if (scFlushBtn) {
      scFlushBtn.addEventListener('click', async () => {
        if (mon.cacheBusy) return;
        mon.cacheBusy = true;
        mon.lastStateCacheKey = '';
        if (mon.lastData && mon.lastData.state_cache) renderStateCachePanel(mon.lastData.state_cache);
        try {
          const res = await apiFetch('/api/cache/flush', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: '{}',
          });
          if (!res.ok) throw new Error(await extractApiError(res));
          const body = typeof res.json === 'function' ? await res.json() : {};
          setInlineFeedback('mon-sc-feedback', t('monScFlushedFmt', { n: fmtInt(body.scheduled_count || 0) }), false);
          requestTelemetryRefresh();
        } catch (err) {
          setInlineFeedback('mon-sc-feedback', (err && err.message) ? err.message : String(err), true);
        } finally {
          mon.cacheBusy = false;
          mon.lastStateCacheKey = '';
          if (mon.lastData && mon.lastData.state_cache) renderStateCachePanel(mon.lastData.state_cache);
        }
      });
    }

    const scClearBtn = $('mon-sc-clear-btn');
    if (scClearBtn) {
      scClearBtn.addEventListener('click', async () => {
        if (mon.cacheBusy) return;
        mon.cacheBusy = true;
        mon.lastStateCacheKey = '';
        if (mon.lastData && mon.lastData.state_cache) renderStateCachePanel(mon.lastData.state_cache);
        try {
          const res = await apiFetch('/api/cache/evict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ all: true, scope: 'all', include_pinned: false }),
          });
          if (!res.ok) throw new Error(await extractApiError(res));
          const body = typeof res.json === 'function' ? await res.json() : {};
          setInlineFeedback('mon-sc-feedback', t('monScClearedFmt', { n: fmtInt(body.evicted || 0) }), false);
          requestTelemetryRefresh();
        } catch (err) {
          setInlineFeedback('mon-sc-feedback', (err && err.message) ? err.message : String(err), true);
        } finally {
          mon.cacheBusy = false;
          mon.lastStateCacheKey = '';
          if (mon.lastData && mon.lastData.state_cache) renderStateCachePanel(mon.lastData.state_cache);
        }
      });
    }

    const scEntriesBody = $('mon-sc-entries-body');
    if (scEntriesBody) {
      scEntriesBody.addEventListener('click', async (event) => {
        const pinBtn = event.target && typeof event.target.closest === 'function'
          ? event.target.closest('.mon-sc-pin-btn') : null;
        const evictBtn = event.target && typeof event.target.closest === 'function'
          ? event.target.closest('.mon-sc-evict-btn') : null;
        const btn = pinBtn || evictBtn;
        if (!btn || btn.disabled) return;
        const id = Number(btn.getAttribute('data-entry-id') || 0);
        if (!(id > 0)) return;
        btn.disabled = true;
        try {
          const url = pinBtn ? '/api/cache/pin' : '/api/cache/evict';
          const payload = pinBtn
            ? { id, pinned: btn.getAttribute('data-pinned') !== '1' }
            : { id, include_pinned: false };
          const res = await apiFetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          if (!res.ok) throw new Error(await extractApiError(res));
          setInlineFeedback('mon-sc-feedback', '', false);
          requestTelemetryRefresh();
        } catch (err) {
          setInlineFeedback('mon-sc-feedback', (err && err.message) ? err.message : String(err), true);
          btn.disabled = false;
        }
      });
    }

    document.addEventListener('visibilitychange', () => {
      if (document.hidden || !mon.active) {
        clearTimer();
        cancelInFlightPoll();
      } else {
        pollTelemetry();
      }
    });

    const hexCanvas = $('mon-hex-canvas');
    const ResizeObserverCtor = typeof ResizeObserver === 'function'
      ? ResizeObserver
      : (window && typeof window.ResizeObserver === 'function' ? window.ResizeObserver : null);
    if (hexCanvas && ResizeObserverCtor) {
      mon.hexResizeObserver = new ResizeObserverCtor((entries) => {
        for (const entry of entries) {
          const rectW = entry && entry.contentRect && Number.isFinite(entry.contentRect.width)
            ? entry.contentRect.width
            : hexCanvas.clientWidth;
          const w = Math.floor(rectW);
          if (w >= 8 && w !== mon.hexCanvasWidth) {
            mon.hexCanvasWidth = w;
            if (mon.active && mon.lastData) {
              drawExpertHexGrid(mon.lastData.engine, true, false);
            }
          }
        }
      });
      mon.hexResizeObserver.observe(hexCanvas);
    }

    window.addEventListener('resize', () => {
      if (!mon.active || !mon.lastData) return;
      if (mon.resizeTimer) clearTimeout(mon.resizeTimer);
      mon.resizeTimer = setTimeout(() => {
        mon.resizeTimer = null;
        if (mon.active && mon.lastData) {
          if (!mon.hexResizeObserver) {
            const canvas = $('mon-hex-canvas');
            const w = canvas ? Math.floor(canvas.clientWidth) : 0;
            if (w >= 8) mon.hexCanvasWidth = w;
          }
          drawExpertHexGrid(mon.lastData.engine, true, false);
        }
      }, 150);
    });
  }

  window.AilaMonitor = {
    init(host) {
      mon.host = host || {};
      bindMonitorEvents();
      if (mon.active && !document.hidden) {
        pollTelemetry();
      }
    },
    setActive(isActive) {
      const next = Boolean(isActive);
      if (mon.active === next) return;
      mon.active = next;
      if (mon.active) {
        if (!mon.hexResizeObserver) {
          mon.hexCanvasWidth = 0;
        }
        if (mon.lastData) {
          renderTelemetry(mon.lastData, { forceHex: true });
        }
        if (mon.telemetryError) {
          renderTelemetryError(mon.telemetryError);
        }
        if (!document.hidden) {
          pollTelemetry();
        }
      } else {
        clearTimer();
        cancelInFlightPoll();
      }
    },
    onThemeChange() {
      invalidateRenderCache();
      if (mon.active && mon.lastData) {
        renderTelemetry(mon.lastData, { forceHex: true });
      }
    },
    onLangChange() {
      invalidateRenderCache();
      if (mon.lastData) {
        renderTelemetry(mon.lastData, { forceHex: true });
      }
      if (mon.active && mon.telemetryError) {
        renderTelemetryError(mon.telemetryError);
      }
    },
    onStreamingChange() {
      if (mon.active && !document.hidden) {
        pollTelemetry();
      } else {
        clearTimer();
        cancelInFlightPoll();
      }
    },
    onAuthUpdated() {
      if (mon.active && !document.hidden) pollTelemetry();
    },
    isFallback() {
      return Boolean(mon.isFallback);
    },
    getLastTelemetry() {
      return mon.lastData;
    },
    pollNow() {
      return pollTelemetry();
    },
  };
})();
