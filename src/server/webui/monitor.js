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
    lastData: null,
    isFallback: false,
    showAllRequests: false,
    pollTick: 0,
    resizeTimer: null,
    lastHexKey: '',
  };

  function apiFetch(url, init) {
    if (window.AilaAuth && typeof window.AilaAuth.apiFetch === 'function') {
      return window.AilaAuth.apiFetch(url, init);
    }
    return fetch(url, init);
  }

  function isDarkTheme() {
    return document.documentElement.getAttribute('data-theme') !== 'light';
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

  function clampPct(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return 0;
    return Math.max(0, Math.min(100, n));
  }

  function renderSparkline(svgEl, rawValues, opts = {}) {
    if (!svgEl) return;
    const W = 240;
    const H = 44;
    const padTop = 4;
    const padBot = 3;
    const drawH = H - padTop - padBot;

    const arr = Array.isArray(rawValues) ? rawValues.map((x) => {
      const n = Number(x);
      return Number.isFinite(n) && n >= 0 ? n : 0;
    }) : [];

    const color = opts.color || 'var(--sem-emerald)';
    const fill = opts.fill || 'rgba(52, 211, 153, 0.14)';

    if (arr.length < 2) {
      const y = H - padBot;
      svgEl.innerHTML =
        '<line x1="0" y1="' + y + '" x2="' + W + '" y2="' + y + '" stroke="' + color + '" stroke-opacity="0.3" stroke-width="1.25"/>';
      return;
    }

    let maxV = opts.fixedMax || 0;
    if (!maxV) {
      for (let i = 0; i < arr.length; i++) {
        if (arr[i] > maxV) maxV = arr[i];
      }
      if (maxV <= 0) maxV = 1;
      else maxV *= 1.12;
    }

    const n = arr.length;
    const pts = [];
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * W;
      const ratio = Math.max(0, Math.min(1, arr[i] / maxV));
      const y = padTop + (1 - ratio) * drawH;
      pts.push(x.toFixed(1) + ',' + y.toFixed(1));
    }

    const polyPoints = pts.join(' ');
    const areaPoints = '0,' + (H - padBot) + ' ' + polyPoints + ' ' + W + ',' + (H - padBot);

    svgEl.innerHTML =
      '<polygon points="' + areaPoints + '" fill="' + fill + '"/>' +
      '<polyline points="' + polyPoints + '" fill="none" stroke="' + color + '" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/>';
  }

  // Deterministic pseudo-random hash in [0, 1) for stable mosaic ordering
  function hash01(i) {
    let x = ((i + 1) * 2654435761) >>> 0;
    x = ((x ^ (x >>> 13)) * 1274126177) >>> 0;
    return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
  }

  function drawExpertHexGrid(engine, modelState, force) {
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
    const isHot = modelState === 'generating' || modelState === 'reading';

    const wrap = canvas.parentElement;
    const cssW = Math.max(240, Math.floor((wrap ? wrap.clientWidth : 600) || 600));
    const dark = isDarkTheme();

    const hexKey = [
      cssW,
      dark ? 'd' : 'l',
      vramCount,
      total,
      isHot ? (mon.pollTick % 60) : 'idle',
    ].join('|');
    if (!force && mon.lastHexKey === hexKey) return;
    mon.lastHexKey = hexKey;

    const cols = cssW >= 680 ? 36 : (cssW >= 460 ? 28 : 20);
    const rows = 12;
    const cellCount = cols * rows;

    // Pointy-top hexagon geometry
    const hexW = cssW / (cols + 0.5);
    const r = Math.max(4.5, Math.min(11, (hexW / Math.sqrt(3)) * 0.92));
    const stepX = Math.sqrt(3) * (r / 0.92);
    const stepY = 1.5 * (r / 0.92);
    const padX = stepX * 0.52;
    const padY = r + 3;
    const cssH = Math.ceil(padY * 2 + (rows - 1) * stepY);

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
      canvas.style.width = cssW + 'px';
      canvas.style.height = cssH + 'px';
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    // Theme-aware Basalt + Obsidian palette
    const vramTones = dark
      ? ['#2c4252', '#3a596e', '#4c758a', '#265850', '#317669']
      : ['#64748b', '#475569', '#0f766e', '#0d9488', '#334155'];
    const hotFill = dark ? '#34d399' : '#059669';
    const hotStroke = dark ? '#a7f3d0' : '#047857';
    const ramFill = dark ? '#131820' : '#f1f5f9';
    const ramStroke = dark ? 'rgba(245, 158, 11, 0.52)' : 'rgba(217, 119, 6, 0.65)';
    const vramStroke = dark ? 'rgba(15, 23, 34, 0.7)' : 'rgba(255, 255, 255, 0.6)';

    // Precompute unit pointy-top hexagon offsets
    const vx = new Float32Array(6);
    const vy = new Float32Array(6);
    for (let k = 0; k < 6; k++) {
      const ang = (Math.PI / 180) * (60 * k - 30);
      vx[k] = r * Math.cos(ang);
      vy[k] = r * Math.sin(ang);
    }

    const activeSeed = isHot ? (mon.pollTick * 37 + 11) : -1;

    for (let row = 0; row < rows; row++) {
      const y = padY + row * stepY;
      const offsetX = (row & 1) ? (stepX * 0.5) : 0;
      for (let col = 0; col < cols; col++) {
        const idx = row * cols + col;
        const x = padX + col * stepX + offsetX;
        const h = hash01(idx);
        const inVram = h < vramRatio;

        ctx.beginPath();
        ctx.moveTo(x + vx[0], y + vy[0]);
        for (let k = 1; k < 6; k++) {
          ctx.lineTo(x + vx[k], y + vy[k]);
        }
        ctx.closePath();

        if (inVram) {
          const isPulse = isHot && (((idx * 17 + activeSeed) % 19) === 0);
          if (isPulse) {
            ctx.fillStyle = hotFill;
            ctx.fill();
            ctx.strokeStyle = hotStroke;
            ctx.lineWidth = 1;
            ctx.stroke();
          } else {
            const toneIdx = Math.floor(hash01(idx + 997) * vramTones.length) % vramTones.length;
            ctx.fillStyle = vramTones[toneIdx];
            ctx.fill();
            ctx.strokeStyle = vramStroke;
            ctx.lineWidth = 0.75;
            ctx.stroke();
          }
        } else {
          ctx.fillStyle = ramFill;
          ctx.fill();
          ctx.strokeStyle = ramStroke;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
      }
    }

    const vramPctStr = (vramRatio * 100).toFixed(1);
    const ramPctStr = (ramRatio * 100).toFixed(1);
    if ($('mon-hex-vram-pct')) $('mon-hex-vram-pct').textContent = vramPctStr + '%';
    if ($('mon-hex-ram-pct')) $('mon-hex-ram-pct').textContent = ramPctStr + '%';
    if ($('mon-hex-caption')) {
      $('mon-hex-caption').textContent = t('monHexCaptionFmt', {
        shown: fmtInt(Math.min(cellCount, total)),
        total: fmtInt(total),
        vramPct: vramPctStr,
        ramPct: ramPctStr,
      });
    }
    if ($('mon-hex-hit-rate')) {
      const hr = Number(engine.vram_hit_rate);
      $('mon-hex-hit-rate').textContent = (Number.isFinite(hr) && hr > 0)
        ? t('monHexHitRateFmt', { hit: hr.toFixed(1) })
        : '';
    }
  }

  function renderSlots(slots, maxSessions, mtpEnabled) {
    const grid = $('mon-slots-grid');
    const summary = $('mon-slots-summary');
    if (!grid) return;

    const list = Array.isArray(slots) ? slots : [];
    const total = Math.max(list.length, Number(maxSessions) || 1);
    const busyCount = list.filter((s) => s && (s.state === 'generating' || s.state === 'reading')).length;

    if (summary) {
      summary.textContent = t('monSlotsBusyFmt', { busy: busyCount, total });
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

    grid.innerHTML = normalized.map((s) => {
      const st = String(s.state || 'idle').toLowerCase();
      const isGen = st === 'generating';
      const isRead = st === 'reading';
      const isActive = isGen || isRead;
      const isCached = !isActive && (s.mode === 'cached' || Number(s.context_used) > 0);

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

      const tpsVal = isGen
        ? Number(s.live_tok_per_s || 0)
        : Number(s.last_tok_per_s || s.live_tok_per_s || 0);
      const tpsText = tpsVal > 0 ? tpsVal.toFixed(1) : '—';

      const ctxUsed = Math.max(0, Number(s.context_used) || 0);
      const ctxCap = Math.max(0, Number(s.context_capacity) || 0);
      const ctxPct = ctxCap > 0 ? clampPct((ctxUsed / ctxCap) * 100) : 0;

      const cacheHit = Number(s.cache_hit_pct);
      const cacheHitStr = (Number.isFinite(cacheHit) && cacheHit > 0) ? (cacheHit.toFixed(1) + '%') : '—';
      const prefillVal = Number(s.prefill_tok_per_s);
      const prefillStr = (Number.isFinite(prefillVal) && prefillVal > 0) ? (fmtInt(prefillVal) + ' t/s') : '—';

      const outStr = (isActive && Number(s.max_new_tokens) > 0)
        ? (fmtInt(s.output_tokens) + ' / ' + fmtInt(s.max_new_tokens))
        : fmtInt(s.output_tokens || 0);

      return '<div class="mon-slot-card ' + stClass + '">' +
        '<div class="mon-slot-head">' +
          '<div class="mon-slot-title-row">' +
            '<span class="mon-dot ' + stClass + '"></span>' +
            '<strong class="mono">' + esc(t('monSlotLabelFmt', { n: s.slot || 1 })) + '</strong>' +
            '<span class="mon-slot-state ' + stClass + '">' + esc(stLabel) + '</span>' +
          '</div>' +
          (mtpEnabled ? '<span class="mon-mini-badge mon-badge-emerald mono">MTP</span>' : '') +
        '</div>' +
        '<div class="mon-slot-body">' +
          '<div class="mon-slot-col">' +
            '<div class="mon-slot-col-lbl">' + esc(t(isActive ? 'monSlotCurrentReq' : 'monSlotLastReq')) + '</div>' +
            '<div class="mon-slot-metric mono">' + esc(tpsText) + '<span class="mon-slot-unit"> tok/s</span></div>' +
            '<div class="mon-slot-kv"><span>' + esc(t('monSlotOutput')) + '</span><span class="mono">' + esc(outStr) + '</span></div>' +
            '<div class="mon-slot-kv"><span>' + esc(t('monSlotPrompt')) + '</span><span class="mono">' + esc(fmtInt(s.prompt_tokens || 0)) + '</span></div>' +
          '</div>' +
          '<div class="mon-slot-col">' +
            '<div class="mon-slot-col-lbl">' + esc(t('monSlotContext')) + '</div>' +
            '<div class="mon-slot-metric-sm mono">' + esc(fmtCompact(ctxUsed)) + ' <span class="muted">/ ' + esc(fmtCompact(ctxCap)) + ' · ' + Math.round(ctxPct) + '%</span></div>' +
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
      tbody.innerHTML = '<tr><td colspan="8" class="mon-empty-cell muted">' + esc(t('monNoRequests')) + '</td></tr>';
      return;
    }

    // Most recent first (backend may return chronological or reverse; sort descending by timestamp_ms if present)
    const sorted = all.slice().sort((a, b) => (Number(b.timestamp_ms) || 0) - (Number(a.timestamp_ms) || 0));
    const shown = mon.showAllRequests ? sorted.slice(0, 64) : sorted.slice(0, DEFAULT_RECENT_LIMIT);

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
        '<td class="num mono">' + esc(fmtInt(r.generated_tokens || 0)) + '</td>' +
        '<td class="num mono">' + esc(Number.isFinite(prefillVal) && prefillVal > 0 ? fmtInt(prefillVal) : '—') + '</td>' +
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

    // Fallback banner
    const fb = $('mon-fallback-banner');
    if (fb) fb.classList.toggle('hidden', !mon.isFallback);

    // Header strip
    if ($('mon-model-id')) $('mon-model-id').textContent = model.id || '--';
    if ($('mon-model-backend')) $('mon-model-backend').textContent = model.backend || '--';
    if ($('mon-model-kv')) $('mon-model-kv').textContent = 'KV ' + (model.kv_type || '--');
    if ($('mon-model-addr')) {
      $('mon-model-addr').textContent = (model.host || '127.0.0.1') + ':' + (model.port || 8080);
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
        const toks = fmtInt(st.active_tokens_generated || 0);
        const liveTps = Number(spd.decode_tok_per_s || 0);
        phaseMetricsEl.textContent = toks + ' tokens' + (liveTps > 0 ? (' · ' + liveTps.toFixed(1) + ' tok/s') : '');
      } else if (rawModelState === 'reading') {
        const pTok = fmtInt(st.active_prompt_tokens || 0);
        const cTok = Number(st.active_cached_tokens || 0);
        phaseMetricsEl.textContent = pTok + ' prompt tok' + (cTok > 0 ? (' (' + fmtInt(cTok) + ' cached)') : '');
      } else if (rawModelState === 'queued') {
        phaseMetricsEl.textContent = (st.queued_requests || 0) + ' queued · ' + (st.active_requests || 0) + ' active';
      } else {
        const lastTps = Number(spd.last_decode_tok_per_s || 0);
        phaseMetricsEl.textContent = lastTps > 0 ? (t('monLastDecode') + ': ' + lastTps.toFixed(1) + ' tok/s') : '—';
      }
    }

    const progBar = $('mon-progress-bar');
    if (progBar) {
      let pct = clampPct(st.active_progress_pct);
      if (rawModelState === 'generating' && pct < 4) {
        const maxNew = Number(st.active_max_new_tokens) || 0;
        const curGen = Number(st.active_tokens_generated) || 0;
        pct = maxNew > 0 ? clampPct((curGen / maxNew) * 100) : 100;
      } else if (rawModelState === 'reading' && pct < 6) {
        pct = 25;
      } else if (rawModelState === 'idle') {
        pct = 0;
      }
      progBar.style.width = pct.toFixed(1) + '%';
      progBar.className = 'mon-progress-bar is-' + activeStatePill;
    }

    // B. 2x4 KPI Sparkline Cards
    // 1. Speed
    const isGeneratingNow = rawModelState === 'generating' && Number(spd.decode_tok_per_s) > 0;
    const decodeDisp = isGeneratingNow ? Number(spd.decode_tok_per_s) : Number(spd.last_decode_tok_per_s || 0);
    const prefillDisp = Number(spd.prefill_tok_per_s || 0);
    if ($('mon-speed-decode')) $('mon-speed-decode').textContent = decodeDisp > 0 ? decodeDisp.toFixed(1) : '—';
    if ($('mon-speed-decode-sub')) $('mon-speed-decode-sub').textContent = t(isGeneratingNow ? 'monDecodeNow' : 'monLastDecode');
    if ($('mon-speed-prefill')) $('mon-speed-prefill').textContent = prefillDisp > 0 ? fmtInt(prefillDisp) : '—';
    renderSparkline($('mon-spark-speed'), hist.decode_tps, {
      color: 'var(--sem-emerald)',
      fill: 'rgba(52, 211, 153, 0.14)',
    });

    // 2. GPU Load
    const gpuLoad = hw.gpu_load_pct;
    const hasGpuLoad = gpuLoad !== null && gpuLoad !== undefined && Number.isFinite(Number(gpuLoad)) && Number(gpuLoad) >= 0;
    if ($('mon-gpu-load')) $('mon-gpu-load').textContent = hasGpuLoad ? Number(gpuLoad).toFixed(0) : '—';
    if ($('mon-gpu-name')) $('mon-gpu-name').textContent = hw.gpu_name || t('monUnavailable');
    renderSparkline($('mon-spark-gpu'), hist.gpu_load_pct, {
      fixedMax: 100,
      color: 'var(--sem-emerald)',
      fill: 'rgba(52, 211, 153, 0.14)',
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
    renderSparkline($('mon-spark-vram'), hist.vram_used_gb, {
      fixedMax: vramTotalGb > 0 ? vramTotalGb : 0,
      color: 'var(--sem-emerald)',
      fill: 'rgba(52, 211, 153, 0.2)',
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
      color: 'var(--sem-emerald)',
      fill: 'rgba(52, 211, 153, 0.14)',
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
      color: 'var(--sem-sky)',
      fill: 'rgba(56, 189, 248, 0.16)',
    });

    // 6. Disk I/O
    const diskR = Number(hw.disk_read_mb_s || 0);
    const diskW = Number(hw.disk_write_mb_s || 0);
    if ($('mon-disk-read')) $('mon-disk-read').textContent = Number.isFinite(diskR) ? diskR.toFixed(1) : '0.0';
    if ($('mon-disk-write')) $('mon-disk-write').textContent = t('monDiskWriteFmt', { val: Number.isFinite(diskW) ? diskW.toFixed(1) : '0.0' });
    renderSparkline($('mon-spark-disk'), hist.disk_read_mbs, {
      color: 'var(--sem-sky)',
      fill: 'rgba(56, 189, 248, 0.16)',
    });

    // 7. MoE Experts or Dense Model Runtime
    const isMoe = Boolean(eng.is_moe && Number(eng.experts_total) > 0);
    if ($('mon-experts-title')) {
      $('mon-experts-title').textContent = t(isMoe ? 'monKpiExperts' : 'monKpiRuntime');
    }
    if (isMoe) {
      const ev = Number(eng.experts_vram || 0);
      const et = Math.max(1, Number(eng.experts_total || 1));
      const pct = clampPct((ev / et) * 100);
      const ramGib = Number(eng.experts_ram_gib || 0);
      const hitRate = Number(eng.vram_hit_rate);
      if ($('mon-experts-val')) $('mon-experts-val').textContent = fmtInt(ev);
      if ($('mon-experts-pct')) $('mon-experts-pct').textContent = ' / ' + fmtInt(et) + ' · ' + pct.toFixed(1) + '%';
      if ($('mon-experts-sub')) {
        $('mon-experts-sub').textContent = (Number.isFinite(hitRate) && hitRate > 0)
          ? t('monExpertsRamHitFmt', { gib: ramGib.toFixed(2), hit: hitRate.toFixed(1) + '%' })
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
      if ($('mon-experts-bar-vram')) $('mon-experts-bar-vram').style.width = '100%';
      if ($('mon-experts-bar-ram')) $('mon-experts-bar-ram').style.width = '0%';
    }

    // 8. Prefix Cache & MTP
    const reused = Number(eng.prefix_cache_reused_tokens || 0);
    const hits = Number(eng.prefix_cache_hits || 0);
    if ($('mon-prefix-reused')) $('mon-prefix-reused').textContent = fmtCompact(reused);
    if ($('mon-prefix-hits')) $('mon-prefix-hits').textContent = t('monHitsFmt', { hits: fmtInt(hits) });
    const mtpBadge = $('mon-mtp-badge');
    if (mtpBadge) {
      if (eng.mtp_enabled) {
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
      if (eng.mtp_accept_rate !== null && eng.mtp_accept_rate !== undefined && Number.isFinite(Number(eng.mtp_accept_rate))) {
        parts.push('Accept ' + Number(eng.mtp_accept_rate).toFixed(1) + '%');
      }
      if (eng.mtp_avg_window !== null && eng.mtp_avg_window !== undefined && Number.isFinite(Number(eng.mtp_avg_window))) {
        parts.push('Win ' + Number(eng.mtp_avg_window).toFixed(2));
      }
      if (eng.prefix_cache_idle_sessions !== undefined) {
        parts.push(t('lblIdleSessions') + ': ' + eng.prefix_cache_idle_sessions);
      }
      $('mon-mtp-detail').textContent = parts.join(' · ');
    }

    // C. Left Column — Context Fill Ring & Resource Bars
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

    const expRow = $('mon-res-experts-row');
    if (expRow) {
      expRow.classList.toggle('hidden', !isMoe);
      if (isMoe) {
        const ev = Number(eng.experts_vram || 0);
        const et = Math.max(1, Number(eng.experts_total || 1));
        const pct = clampPct((ev / et) * 100);
        if ($('mon-res-experts-val')) $('mon-res-experts-val').textContent = fmtInt(ev) + ' · ' + pct.toFixed(1) + '%';
        if ($('mon-res-experts-fill')) $('mon-res-experts-fill').style.width = pct.toFixed(1) + '%';
      }
    }

    const vramPct = vramTotal > 0 ? clampPct((vramUsed / vramTotal) * 100) : 0;
    if ($('mon-res-vram-val')) {
      $('mon-res-vram-val').textContent = vramTotal > 0 ? (fmtGb(vramUsed) + ' / ' + fmtGb(vramTotal) + ' GB') : '—';
    }
    if ($('mon-res-vram-fill')) $('mon-res-vram-fill').style.width = vramPct.toFixed(1) + '%';

    const ramPct = ramTotal > 0 ? clampPct((ramUsed / ramTotal) * 100) : 0;
    if ($('mon-res-ram-val')) {
      $('mon-res-ram-val').textContent = ramTotal > 0 ? (fmtGb(ramUsed) + ' / ' + fmtGb(ramTotal) + ' GB') : '—';
    }
    if ($('mon-res-ram-fill')) $('mon-res-ram-fill').style.width = ramPct.toFixed(1) + '%';

    const cpuBarPct = hasCpu ? clampPct(cpuPct) : 0;
    if ($('mon-res-cpu-val')) $('mon-res-cpu-val').textContent = hasCpu ? (Number(cpuPct).toFixed(1) + '%') : '—';
    if ($('mon-res-cpu-fill')) $('mon-res-cpu-fill').style.width = cpuBarPct.toFixed(1) + '%';

    // C. Right Column — Hex Grid & Live Slots
    drawExpertHexGrid(eng, rawModelState, Boolean(opts.forceHex));
    renderSlots(data.slots, model.max_sessions, Boolean(eng.mtp_enabled));

    // D. Recent Requests Table
    renderRecentRequests(data.recent_requests);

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
      generated_tokens: Number(r.generated_tokens) || 0,
      decode_tok_per_s: Number(r.decode_tok_per_s) || 0,
      prefill_tok_per_s: Number(r.prefill_tok_per_s) || 0,
      duration_ms: Number(r.duration_ms) || 0,
    })) : [];

    const maxSessions = Number(h.max_sessions) || 1;
    const slots = [];
    for (let i = 0; i < maxSessions; i++) {
      slots.push({
        slot: i + 1,
        state: i < activeCount ? 'generating' : 'idle',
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
        active_tokens_generated: 0,
        active_prompt_tokens: 0,
        active_cached_tokens: 0,
        active_max_new_tokens: Number(h.max_new_tokens) || 0,
        active_progress_pct: 0,
        error_message: '',
      },
      speed: {
        decode_tok_per_s: 0,
        last_decode_tok_per_s: 0,
        prefill_tok_per_s: 0,
        last_ttft_ms: 0,
        total_requests_served: Number(cnt.completed) || 0,
        total_tokens_generated: 0,
      },
      hardware: {
        gpu_name: 'GPU',
        gpu_load_pct: null,
        vram_used_bytes: Number(rm.device_bytes || mem.model_resident_device_bytes_at_load) || 0,
        vram_budget_bytes: Number(mem.max_device_bytes) || 0,
        vram_total_bytes: Number(mem.max_device_bytes) || 0,
        usm_device_bytes: Number(rm.device_bytes || mem.model_resident_device_bytes_at_load) || 0,
        cpu_pct: null,
        cpu_physical_cores: 0,
        cpu_logical_cores: 0,
        cpu_configured_threads: 0,
        ram_used_bytes: 0,
        ram_total_bytes: 0,
        ram_avail_bytes: 0,
        disk_read_mb_s: 0,
        disk_write_mb_s: 0,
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

  async function pollTelemetry() {
    if (document.hidden || mon.inFlight) return;
    mon.inFlight = true;
    try {
      const resp = await apiFetch('/api/telemetry', { skipAuthPrompt: true, cache: 'no-store' });
      if (resp.ok) {
        const data = await resp.json();
        mon.isFallback = false;
        mon.pollTick++;
        renderTelemetry(data);
        return;
      }
      // Graceful fallback when /api/telemetry is not supported (e.g. 404 or fake worker)
      if (mon.host && typeof mon.host.getLastHealth === 'function') {
        const h = mon.host.getLastHealth();
        if (h) {
          mon.isFallback = true;
          mon.pollTick++;
          renderTelemetry(synthesizeFromHealth(h));
        }
      }
    } catch {
      if (mon.host && typeof mon.host.getLastHealth === 'function') {
        const h = mon.host.getLastHealth();
        if (h) {
          mon.isFallback = true;
          renderTelemetry(synthesizeFromHealth(h));
        }
      }
    } finally {
      mon.inFlight = false;
    }
  }

  function clearTimer() {
    if (mon.timer) {
      clearInterval(mon.timer);
      mon.timer = null;
    }
  }

  function schedulePoll() {
    clearTimer();
    if (document.hidden) return;
    const streaming = Boolean(mon.host && typeof mon.host.isStreaming === 'function' && mon.host.isStreaming());
    // 1 Hz while Monitor view is open or actively streaming; 3 Hz-equivalent (3000ms) idle background update for live status pill
    const intervalMs = (mon.active || streaming) ? 1000 : 3000;
    mon.timer = setInterval(pollTelemetry, intervalMs);
  }

  function bindMonitorEvents() {
    const toggleBtn = $('mon-recent-toggle');
    if (toggleBtn) {
      toggleBtn.addEventListener('click', () => {
        mon.showAllRequests = !mon.showAllRequests;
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

    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        clearTimer();
      } else {
        pollTelemetry();
        schedulePoll();
      }
    });

    window.addEventListener('resize', () => {
      if (!mon.active || !mon.lastData) return;
      if (mon.resizeTimer) clearTimeout(mon.resizeTimer);
      mon.resizeTimer = setTimeout(() => {
        mon.resizeTimer = null;
        if (mon.active && mon.lastData) {
          drawExpertHexGrid(mon.lastData.engine, mon.lastData.state && mon.lastData.state.model_state, true);
        }
      }, 150);
    });
  }

  window.AilaMonitor = {
    init(host) {
      mon.host = host || {};
      bindMonitorEvents();
      if (!document.hidden) {
        pollTelemetry();
        schedulePoll();
      }
    },
    setActive(isActive) {
      const next = Boolean(isActive);
      if (mon.active === next) return;
      mon.active = next;
      if (mon.active) {
        if (mon.lastData) {
          renderTelemetry(mon.lastData, { forceHex: true });
        }
        pollTelemetry();
      }
      schedulePoll();
    },
    onThemeChange() {
      if (mon.active && mon.lastData) {
        drawExpertHexGrid(mon.lastData.engine, mon.lastData.state && mon.lastData.state.model_state, true);
      }
    },
    onLangChange() {
      if (mon.lastData) {
        renderTelemetry(mon.lastData, { forceHex: true });
      }
    },
    onStreamingChange() {
      schedulePoll();
      if (!document.hidden) pollTelemetry();
    },
    onAuthUpdated() {
      if (!document.hidden) pollTelemetry();
    },
    getLastTelemetry() {
      return mon.lastData;
    },
    pollNow() {
      return pollTelemetry();
    },
  };
})();
