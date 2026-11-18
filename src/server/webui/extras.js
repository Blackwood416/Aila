(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const esc = (s) => (window.AilaMarkdown ? window.AilaMarkdown.escapeHtml(String(s ?? '')) : String(s ?? ''));
  const t = (k, vars) => (window.AilaI18n ? window.AilaI18n.t(k, vars) : k);

  let hostCtx = null;

  // ---------- Env Config Editor State ----------
  const envState = {
    draftEnv: null, // Map<string, string> of saved/edited restart_required.env
    activeEnv: {},
    effectiveEnv: {},
    catalog: [],
    group: 'ALL',
    search: '',
  };

  function syncEnvStateFromConfig(cfg) {
    const actRr = (cfg && cfg.active && cfg.active.restart_required) || {};
    const savRr = (cfg && cfg.saved && cfg.saved.restart_required) || actRr;
    envState.catalog = Array.isArray(cfg && cfg.env_catalog) ? cfg.env_catalog : [];
    envState.activeEnv = (actRr.env && typeof actRr.env === 'object') ? { ...actRr.env } : {};
    envState.effectiveEnv = (cfg && cfg.active_env_effective && typeof cfg.active_env_effective === 'object')
      ? { ...cfg.active_env_effective } : {};
    envState.draftEnv = { ...(savRr.env && typeof savRr.env === 'object' ? savRr.env : {}) };
  }

  function renderEnvSectionHtml(cfg) {
    if (!envState.draftEnv || cfg._envResetDraft) {
      syncEnvStateFromConfig(cfg);
      cfg._envResetDraft = false;
    }

    const groups = ['ALL'];
    for (const item of envState.catalog) {
      if (item.group && !groups.includes(item.group)) groups.push(item.group);
    }
    const catalogKeys = new Set(envState.catalog.map((x) => x.key));
    const needle = envState.search.trim().toLowerCase();

    const filtered = envState.catalog.filter((item) => {
      if (envState.group !== 'ALL' && item.group !== envState.group) return false;
      if (!needle) return true;
      return item.key.toLowerCase().includes(needle) ||
        item.group.toLowerCase().includes(needle) ||
        item.description.toLowerCase().includes(needle);
    });

    const tabsHtml = groups.map((g) => {
      const label = g === 'ALL' ? t('cfgEnvAllGroups') : g;
      return '<button type="button" class="btn btn-xs env-group-tab' +
        (envState.group === g ? ' btn-active' : '') + '" data-env-group="' + esc(g) + '">' + esc(label) + '</button>';
    }).join('');

    const cardsHtml = filtered.map((item) => {
      const hasDraft = Object.prototype.hasOwnProperty.call(envState.draftEnv, item.key);
      const draftVal = hasDraft ? envState.draftEnv[item.key] : '';
      const activeVal = Object.prototype.hasOwnProperty.call(envState.activeEnv, item.key) ? envState.activeEnv[item.key] : undefined;
      const effVal = Object.prototype.hasOwnProperty.call(envState.effectiveEnv, item.key) ? envState.effectiveEnv[item.key] : undefined;
      const isPending = (hasDraft ? draftVal : undefined) !== activeVal;

      let controlHtml = '';
      if (item.type === 'bool') {
        controlHtml = '<select class="env-input" data-env-key="' + esc(item.key) + '">' +
          '<option value=""' + (!hasDraft ? ' selected' : '') + '>' + esc(t('cfgEnvUnset')) + '</option>' +
          '<option value="1"' + (hasDraft && (draftVal === '1' || draftVal.toLowerCase() === 'true') ? ' selected' : '') + '>1 (true)</option>' +
          '<option value="0"' + (hasDraft && (draftVal === '0' || draftVal.toLowerCase() === 'false') ? ' selected' : '') + '>0 (false)</option>' +
          '</select>';
      } else {
        const inputType = (item.type === 'int' || item.type === 'float') ? 'number' : 'text';
        const stepAttr = item.type === 'float' ? ' step="any"' : '';
        controlHtml = '<input class="env-input" data-env-key="' + esc(item.key) + '" type="' + inputType + '"' + stepAttr +
          ' placeholder="' + esc(item.default_val ? ('default: ' + item.default_val) : t('cfgEnvUnset')) + '"' +
          ' value="' + esc(hasDraft ? draftVal : '') + '">';
      }

      return '<div class="config-field env-field' + (isPending ? ' is-pending' : '') + '" data-env-card="' + esc(item.key) + '">' +
        '<div class="config-field-head">' +
        '<span class="mono">' + esc(item.key) + '</span>' +
        '<div class="env-badges">' +
        (item.scrubbed ? '<span class="badge env-badge-scrubbed">' + esc(t('cfgEnvScrubbedBadge')) + '</span>' : '') +
        (isPending ? '<span class="config-pending-tag">' + esc(t('cfgPendingTag')) + '</span>' : '') +
        '<button type="button" class="btn btn-ghost btn-xs env-clear-btn' + (hasDraft ? '' : ' hidden') + '" data-env-clear="' + esc(item.key) + '">' + esc(t('cfgEnvClear')) + '</button>' +
        '</div>' +
        '</div>' +
        controlHtml +
        '<div class="config-field-hint">' + esc(item.description) +
        (item.default_val !== '' ? ' · ' + esc(t('cfgEnvDefaultFmt', { val: item.default_val })) : '') +
        (effVal !== undefined ? ' · <strong>' + esc(t('cfgEnvActiveFmt', { val: effVal })) + '</strong>' : '') +
        '</div>' +
        (item.safety_note ? '<div class="env-safety-note">' + esc(item.safety_note) + '</div>' : '') +
        '</div>';
    }).join('');

    const customEntries = Object.entries(envState.draftEnv).filter(([k]) => !catalogKeys.has(k));
    const customRowsHtml = customEntries.length
      ? customEntries.map(([k, v]) => {
          const activeVal = Object.prototype.hasOwnProperty.call(envState.activeEnv, k) ? envState.activeEnv[k] : undefined;
          const isPending = v !== activeVal;
          return '<div class="env-custom-row' + (isPending ? ' is-pending' : '') + '">' +
            '<span class="mono env-custom-key">' + esc(k) + '</span>' +
            '<input type="text" class="env-input env-custom-val" data-env-key="' + esc(k) + '" value="' + esc(v) + '">' +
            '<button type="button" class="btn btn-ghost btn-xs env-clear-btn" data-env-clear="' + esc(k) + '">' + esc(t('cfgEnvClear')) + '</button>' +
            '</div>';
        }).join('')
      : '<div class="muted" style="font-size:12px;">' + esc(t('cfgEnvEmptyCustom')) + '</div>';

    return '<section class="config-section" id="cfg-env-section">' +
      '<div class="config-section-head"><div><h3>' + esc(t('cfgEnvTitle')) + '</h3>' +
      '<div class="muted">' + esc(t('cfgEnvDesc')) + '</div></div>' +
      '<span class="badge badge-warn">' + esc(t('cfgRestartBadge')) + '</span></div>' +
      '<div class="env-controls-bar">' +
      '<input id="env-search-input" type="search" value="' + esc(envState.search) + '" placeholder="' + esc(t('cfgEnvSearchPlaceholder')) + '">' +
      '</div>' +
      '<div class="env-group-tabs">' + tabsHtml + '</div>' +
      '<div class="config-grid env-grid">' + cardsHtml + '</div>' +
      '<div class="env-custom-box">' +
      '<div class="env-custom-title">' + esc(t('cfgEnvCustomTitle')) + '</div>' +
      '<div class="env-custom-add">' +
      '<input id="env-custom-key-input" type="text" placeholder="' + esc(t('cfgEnvKeyPlaceholder')) + '">' +
      '<input id="env-custom-val-input" type="text" placeholder="' + esc(t('cfgEnvValPlaceholder')) + '">' +
      '<button id="env-custom-add-btn" type="button" class="btn btn-sm">' + esc(t('cfgEnvAddBtn')) + '</button>' +
      '</div>' +
      '<div id="env-custom-list" class="env-custom-list">' + customRowsHtml + '</div>' +
      '</div>' +
      '</section>';
  }

  function refreshEnvSectionInModal() {
    const sec = $('cfg-env-section');
    const cfg = hostCtx ? hostCtx.getConfigData() : null;
    if (!sec || !cfg) return;
    const focusId = document.activeElement && document.activeElement.id;
    const selStart = (focusId === 'env-search-input' && document.activeElement.selectionStart) || 0;
    const wrapper = document.createElement('div');
    wrapper.innerHTML = renderEnvSectionHtml(cfg);
    sec.replaceWith(wrapper.firstElementChild);
    if (focusId && $(focusId)) {
      $(focusId).focus();
      if (focusId === 'env-search-input' && typeof $(focusId).setSelectionRange === 'function') {
        $(focusId).setSelectionRange(selStart, selStart);
      }
    }
  }

  function bindConfigEnvEvents() {
    const formBody = $('config-form-body');
    if (!formBody || formBody._ailaEnvBound) return;
    formBody._ailaEnvBound = true;

    formBody.addEventListener('click', (e) => {
      const tabBtn = e.target.closest('.env-group-tab');
      if (tabBtn) {
        envState.group = tabBtn.dataset.envGroup || 'ALL';
        refreshEnvSectionInModal();
        return;
      }
      const clearBtn = e.target.closest('.env-clear-btn');
      if (clearBtn) {
        const key = clearBtn.dataset.envClear;
        if (key && envState.draftEnv) {
          delete envState.draftEnv[key];
          refreshEnvSectionInModal();
        }
        return;
      }
      if (e.target.closest('#env-custom-add-btn')) {
        const keyEl = $('env-custom-key-input');
        const valEl = $('env-custom-val-input');
        const key = (keyEl ? keyEl.value : '').trim();
        const val = valEl ? valEl.value : '';
        if (!key || /[\s=]/.test(key)) {
          if (hostCtx) hostCtx.showConfigBanner('err', 'Invalid environment variable name: ' + (key || '(empty)'));
          return;
        }
        if (!envState.draftEnv) envState.draftEnv = {};
        envState.draftEnv[key] = val;
        if (keyEl) keyEl.value = '';
        if (valEl) valEl.value = '';
        refreshEnvSectionInModal();
      }
    });

    formBody.addEventListener('input', (e) => {
      if (e.target.id === 'env-search-input') {
        envState.search = e.target.value;
        refreshEnvSectionInModal();
        return;
      }
      const envInput = e.target.closest('.env-input');
      if (envInput && envState.draftEnv) {
        const key = envInput.dataset.envKey;
        const val = envInput.value;
        const isCustom = envInput.classList.contains('env-custom-val');
        if (!isCustom && val === '') {
          delete envState.draftEnv[key];
        } else {
          envState.draftEnv[key] = val;
        }
        const card = envInput.closest('[data-env-card]');
        if (card) {
          const clr = card.querySelector('.env-clear-btn');
          if (clr) clr.classList.toggle('hidden', !Object.prototype.hasOwnProperty.call(envState.draftEnv, key));
        }
      }
    });

    formBody.addEventListener('change', (e) => {
      const envInput = e.target.closest('select.env-input');
      if (envInput && envState.draftEnv) {
        const key = envInput.dataset.envKey;
        if (envInput.value === '') {
          delete envState.draftEnv[key];
        } else {
          envState.draftEnv[key] = envInput.value;
        }
        refreshEnvSectionInModal();
      }
    });
  }

  // ---------- Log Viewer State ----------
  const logState = {
    entries: [],
    latestSeq: 0,
    clearedBeforeSeq: 0,
    serverLevel: 'info',
    timer: null,
    autoScroll: true,
  };

  function isLogsModalOpen() {
    const m = $('logs-modal');
    return Boolean(m && !m.classList.contains('hidden'));
  }

  function renderLogsModal() {
    const body = $('logs-body');
    const meta = $('logs-meta-line');
    if (!body) return;
    const minLevel = ($('logs-level-filter') && $('logs-level-filter').value) || 'info';
    const srcFilter = ($('logs-source-filter') && $('logs-source-filter').value) || '';
    const search = ($('logs-search-input') ? $('logs-search-input').value : '').trim().toLowerCase();
    const order = { verbose: -1, debug: 0, info: 1, warning: 2, error: 3 };
    const minRank = order[minLevel] !== undefined ? order[minLevel] : 1;

    const visible = logState.entries.filter((e) => {
      if (e.seq <= logState.clearedBeforeSeq) return false;
      const rank = order[e.level] !== undefined ? order[e.level] : 1;
      if (rank < minRank) return false;
      if (srcFilter && e.source !== srcFilter) return false;
      if (search && !String(e.message || '').toLowerCase().includes(search) &&
          !String(e.source || '').toLowerCase().includes(search)) return false;
      return true;
    });

    if (meta) {
      meta.textContent = t('logsMetaFmt', {
        level: logState.serverLevel,
        shown: visible.length,
        seq: logState.latestSeq,
      });
    }

    if (!visible.length) {
      body.innerHTML = '<div class="muted" style="padding:12px;">' + esc(t('logsEmpty')) + '</div>';
      return;
    }

    const wasAtBottom = logState.autoScroll || (body.scrollHeight - body.scrollTop - body.clientHeight < 40);
    body.innerHTML = visible.map((e) =>
      '<div class="log-line log-lv-' + esc(e.level) + '">' +
      '<span class="log-ts">' + esc(e.timestamp) + '</span>' +
      '<span class="log-lvl">[' + esc(String(e.level || '').toUpperCase()) + ']</span>' +
      '<span class="log-src">[' + esc(e.source) + ']</span>' +
      '<span class="log-msg">' + esc(e.message) + '</span>' +
      '</div>'
    ).join('');
    if (wasAtBottom) {
      body.scrollTop = body.scrollHeight;
    }
  }

  async function pollLogs() {
    try {
      const resp = await fetch('/api/logs?since=' + encodeURIComponent(String(logState.latestSeq)) + '&limit=500');
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.level) logState.serverLevel = data.level;
      if (typeof data.latest_seq === 'number') {
        if (data.latest_seq < logState.latestSeq) {
          logState.entries = [];
          logState.clearedBeforeSeq = 0;
        }
        logState.latestSeq = data.latest_seq;
      }
      if (Array.isArray(data.entries) && data.entries.length) {
        for (const entry of data.entries) {
          logState.entries.push(entry);
        }
        if (logState.entries.length > 500) {
          logState.entries.splice(0, logState.entries.length - 500);
        }
      }
      if (isLogsModalOpen()) renderLogsModal();
    } catch { /* ignore transient poll errors */ }
  }

  function scheduleLogPoll() {
    if (logState.timer) {
      clearInterval(logState.timer);
      logState.timer = null;
    }
    const autoOn = $('logs-auto-checkbox') ? $('logs-auto-checkbox').checked : true;
    if (isLogsModalOpen() && autoOn) {
      logState.timer = setInterval(pollLogs, 1000);
    }
  }

  function openLogsModal(open) {
    const modal = $('logs-modal');
    if (!modal) return;
    modal.classList.toggle('hidden', !open);
    if (open) {
      pollLogs();
      scheduleLogPoll();
    } else {
      scheduleLogPoll();
    }
  }

  // ---------- Multimodal Lab State ----------
  const mediaState = {
    tab: 'asr',
    modalities: { llm: false, asr: false, tts: false, yolo: false },
    asrResult: null,
    asrError: '',
    asrBusy: false,
    ttsAudioUrl: '',
    ttsFormat: 'wav',
    ttsDurationMs: 0,
    ttsError: '',
    ttsBusy: false,
    yoloImageUrl: '',
    yoloDetections: null,
    yoloDurationMs: 0,
    yoloError: '',
    yoloBusy: false,
  };

  function updateMediaStatusPills() {
    const pills = $('media-status-pills');
    if (!pills) return;
    const mods = mediaState.modalities || {};
    pills.innerHTML = ['asr', 'tts', 'yolo'].map((m) => {
      const ok = Boolean(mods[m]);
      return '<span class="badge ' + (ok ? 'badge-ok' : '') + '">' +
        esc(m.toUpperCase()) + ': ' + esc(t(ok ? 'mediaLoaded' : 'mediaNotLoaded')) + '</span>';
    }).join('');
  }

  function renderYoloCanvas(imgUrl, detections) {
    const canvas = $('yolo-preview-canvas');
    if (!canvas || !imgUrl) return;
    const img = new Image();
    img.onload = () => {
      canvas.width = img.naturalWidth || img.width;
      canvas.height = img.naturalHeight || img.height;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const colors = ['#2563eb', '#16a34a', '#dc2626', '#d97706', '#9333ea', '#0891b2'];
      const lineW = Math.max(2, Math.round(Math.min(canvas.width, canvas.height) / 250));
      const fontSize = Math.max(12, Math.round(Math.min(canvas.width, canvas.height) / 36));
      ctx.font = 'bold ' + fontSize + 'px sans-serif';
      (detections || []).forEach((d, idx) => {
        const color = colors[(d.class_id || idx) % colors.length];
        const w = Math.max(1, d.x2 - d.x1);
        const h = Math.max(1, d.y2 - d.y1);
        ctx.strokeStyle = color;
        ctx.lineWidth = lineW;
        ctx.strokeRect(d.x1, d.y1, w, h);
        const label = (d.class_name || ('cls_' + d.class_id)) + ' ' + Math.round((d.confidence || 0) * 100) + '%';
        const tw = ctx.measureText(label).width + 8;
        const th = fontSize + 6;
        const ty = d.y1 - th >= 0 ? d.y1 - th : d.y1;
        ctx.fillStyle = color;
        ctx.fillRect(d.x1, ty, tw, th);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, d.x1 + 4, ty + fontSize);
      });
    };
    img.src = imgUrl;
  }

  function renderMediaLab() {
    updateMediaStatusPills();
    for (const btn of document.querySelectorAll('.media-tab-btn')) {
      btn.classList.toggle('btn-active', btn.dataset.mediaTab === mediaState.tab);
    }
    const body = $('media-lab-body');
    if (!body) return;
    const mods = mediaState.modalities || {};

    if (mediaState.tab === 'asr') {
      const loaded = Boolean(mods.asr);
      let html = '';
      if (!loaded) {
        html += '<div class="config-banner warn">' + esc(t('asrNotLoadedHint')) + '</div>';
      }
      html += '<div class="media-panel"><div class="config-grid">' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('asrFileLabel')) + '</span></div>' +
        '<input id="media-asr-file" type="file" accept="audio/*,.wav,.mp3,.flac"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('asrLanguageLabel')) + '</span></div>' +
        '<input id="media-asr-lang" type="text" placeholder="e.g. Chinese / English"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('asrPromptLabel')) + '</span></div>' +
        '<input id="media-asr-prompt" type="text" placeholder=""></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('asrSegmentLabel')) + '</span></div>' +
        '<input id="media-asr-seg" type="number" min="0" step="1" value="0"></div>' +
        '</div>' +
        '<div class="media-actions-row">' +
        '<button id="media-asr-run" class="btn btn-primary btn-sm" type="button"' + (mediaState.asrBusy || !loaded ? ' disabled' : '') + '>' +
        esc(t(mediaState.asrBusy ? 'asrRunning' : 'asrRunBtn')) + '</button></div>';
      if (mediaState.asrError) {
        html += '<div class="config-banner err">' + esc(mediaState.asrError) + '</div>';
      }
      if (mediaState.asrResult) {
        html += '<div class="media-result-box">' +
          '<div class="media-result-head"><strong>' + esc(t('asrResultTitle')) + '</strong>' +
          '<span class="muted mono">lang=' + esc(mediaState.asrResult.language || '-') + ' · ' + esc(mediaState.asrResult.duration_ms) + ' ms</span></div>' +
          '<pre class="media-result-text">' + esc(mediaState.asrResult.text || '') + '</pre></div>';
      }
      html += '</div>';
      body.innerHTML = html;
      return;
    }

    if (mediaState.tab === 'tts') {
      const loaded = Boolean(mods.tts);
      let html = '';
      if (!loaded) {
        html += '<div class="config-banner warn">' + esc(t('ttsNotLoadedHint')) + '</div>';
      }
      html += '<div class="media-panel">' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsTextLabel')) + '</span></div>' +
        '<textarea id="media-tts-text" rows="3" placeholder="Hello, welcome to Aila local inference!"></textarea></div>' +
        '<div class="config-grid">' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsVoiceLabel')) + '</span></div>' +
        '<input id="media-tts-voice" type="text" placeholder="e.g. Vivian"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsInstructLabel')) + '</span></div>' +
        '<input id="media-tts-instruct" type="text" placeholder=""></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsLanguageLabel')) + '</span></div>' +
        '<input id="media-tts-lang" type="text" placeholder="e.g. Chinese / English"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsFormatLabel')) + '</span></div>' +
        '<select id="media-tts-format"><option value="wav">wav (24kHz PCM16)</option><option value="pcm">pcm (raw 24kHz PCM16)</option></select></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsRefAudioLabel')) + '</span></div>' +
        '<input id="media-tts-ref-file" type="file" accept="audio/*,.wav,.mp3,.flac"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsRefTextLabel')) + '</span></div>' +
        '<input id="media-tts-ref-text" type="text" placeholder=""></div>' +
        '</div>' +
        '<div class="media-actions-row">' +
        '<button id="media-tts-run" class="btn btn-primary btn-sm" type="button"' + (mediaState.ttsBusy || !loaded ? ' disabled' : '') + '>' +
        esc(t(mediaState.ttsBusy ? 'ttsRunning' : 'ttsRunBtn')) + '</button></div>';
      if (mediaState.ttsError) {
        html += '<div class="config-banner err">' + esc(mediaState.ttsError) + '</div>';
      }
      if (mediaState.ttsAudioUrl) {
        html += '<div class="media-result-box">' +
          '<div class="media-result-head"><span class="muted mono">' + esc(mediaState.ttsDurationMs) + ' ms</span>' +
          '<a class="btn btn-sm" href="' + esc(mediaState.ttsAudioUrl) + '" download="aila_tts.' + esc(mediaState.ttsFormat) + '">' + esc(t('ttsDownloadWav')) + '</a></div>' +
          (mediaState.ttsFormat === 'wav' ? '<audio controls src="' + esc(mediaState.ttsAudioUrl) + '" style="width:100%;margin-top:8px;"></audio>' : '') +
          '</div>';
      }
      html += '</div>';
      body.innerHTML = html;
      return;
    }

    // YOLO tab
    const loaded = Boolean(mods.yolo);
    let html = '';
    if (!loaded) {
      html += '<div class="config-banner warn">' + esc(t('yoloNotLoadedHint')) + '</div>';
    }
    html += '<div class="media-panel"><div class="config-grid">' +
      '<div class="config-field"><div class="config-field-head"><span>' + esc(t('yoloImageLabel')) + '</span></div>' +
      '<input id="media-yolo-file" type="file" accept="image/*"></div>' +
      '<div class="config-field"><div class="config-field-head"><span>' + esc(t('yoloConfLabel')) + '</span><span id="yolo-conf-val" class="mono">0.25</span></div>' +
      '<input id="media-yolo-conf" type="range" min="0.05" max="0.95" step="0.05" value="0.25"></div>' +
      '<div class="config-field"><div class="config-field-head"><span>' + esc(t('yoloMaxDetLabel')) + '</span></div>' +
      '<input id="media-yolo-max" type="number" min="1" max="300" value="100"></div>' +
      '</div>' +
      '<div class="media-actions-row">' +
      '<button id="media-yolo-run" class="btn btn-primary btn-sm" type="button"' + (mediaState.yoloBusy || !loaded ? ' disabled' : '') + '>' +
      esc(t(mediaState.yoloBusy ? 'yoloRunning' : 'yoloRunBtn')) + '</button></div>';
    if (mediaState.yoloError) {
      html += '<div class="config-banner err">' + esc(mediaState.yoloError) + '</div>';
    }
    if (mediaState.yoloImageUrl) {
      html += '<div class="yolo-canvas-wrap"><canvas id="yolo-preview-canvas"></canvas></div>';
    }
    if (Array.isArray(mediaState.yoloDetections)) {
      if (!mediaState.yoloDetections.length) {
        html += '<div class="muted">' + esc(t('yoloEmptyDetections')) + ' (' + esc(mediaState.yoloDurationMs) + ' ms)</div>';
      } else {
        html += '<div class="muted mono" style="font-size:12px;">count=' + mediaState.yoloDetections.length + ' · ' + mediaState.yoloDurationMs + ' ms</div>' +
          '<div class="req-table-wrap"><table class="req-table"><thead><tr>' +
          '<th>' + esc(t('yoloColClass')) + '</th><th>' + esc(t('yoloColConf')) + '</th><th>' + esc(t('yoloColBox')) + '</th>' +
          '</tr></thead><tbody>' +
          mediaState.yoloDetections.map((d) =>
            '<tr><td>' + esc(d.class_name) + ' (' + esc(d.class_id) + ')</td><td>' +
            esc((Number(d.confidence) * 100).toFixed(1) + '%') + '</td><td>[' +
            esc([d.x1, d.y1, d.x2, d.y2].map((v) => Number(v).toFixed(1)).join(', ')) + ']</td></tr>'
          ).join('') +
          '</tbody></table></div>';
      }
    }
    html += '</div>';
    body.innerHTML = html;
    if (mediaState.yoloImageUrl) {
      renderYoloCanvas(mediaState.yoloImageUrl, mediaState.yoloDetections || []);
    }
  }

  function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const res = String(reader.result || '');
        const idx = res.indexOf(',');
        resolve(idx >= 0 ? res.slice(idx + 1) : res);
      };
      reader.onerror = () => reject(reader.error || new Error('FileReader failed'));
      reader.readAsDataURL(file);
    });
  }

  async function runAsrLab() {
    const fileInput = $('media-asr-file');
    const file = fileInput && fileInput.files && fileInput.files[0];
    if (!file) {
      mediaState.asrError = 'Please select an audio file first.';
      renderMediaLab();
      return;
    }
    const fd = new FormData();
    fd.append('file', file, file.name);
    const lang = ($('media-asr-lang') ? $('media-asr-lang').value : '').trim();
    const prompt = ($('media-asr-prompt') ? $('media-asr-prompt').value : '').trim();
    const seg = ($('media-asr-seg') ? $('media-asr-seg').value : '').trim();
    if (lang) fd.append('language', lang);
    if (prompt) fd.append('prompt', prompt);
    if (seg) fd.append('segment_sec', seg);

    mediaState.asrBusy = true;
    mediaState.asrError = '';
    renderMediaLab();
    try {
      const resp = await fetch('/v1/audio/transcriptions', { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error((data && data.error && data.error.message) || ('HTTP ' + resp.status));
      mediaState.asrResult = data;
    } catch (err) {
      mediaState.asrError = err.message || String(err);
    } finally {
      mediaState.asrBusy = false;
      renderMediaLab();
    }
  }

  async function runTtsLab() {
    const text = ($('media-tts-text') ? $('media-tts-text').value : '').trim();
    if (!text) {
      mediaState.ttsError = 'Please enter text to synthesize.';
      renderMediaLab();
      return;
    }
    const format = ($('media-tts-format') ? $('media-tts-format').value : 'wav') || 'wav';
    const payload = { input: text, response_format: format };
    const voice = ($('media-tts-voice') ? $('media-tts-voice').value : '').trim();
    const instruct = ($('media-tts-instruct') ? $('media-tts-instruct').value : '').trim();
    const lang = ($('media-tts-lang') ? $('media-tts-lang').value : '').trim();
    const refText = ($('media-tts-ref-text') ? $('media-tts-ref-text').value : '').trim();
    if (voice) payload.voice = voice;
    if (instruct) payload.instruct = instruct;
    if (lang) payload.language = lang;
    if (refText) payload.reference_text = refText;

    const refFile = $('media-tts-ref-file') && $('media-tts-ref-file').files && $('media-tts-ref-file').files[0];
    if (refFile) {
      payload.reference_audio_base64 = await readFileAsBase64(refFile);
      const dot = refFile.name.lastIndexOf('.');
      if (dot >= 0) payload.reference_audio_ext = refFile.name.slice(dot);
    }

    mediaState.ttsBusy = true;
    mediaState.ttsError = '';
    if (mediaState.ttsAudioUrl) {
      URL.revokeObjectURL(mediaState.ttsAudioUrl);
      mediaState.ttsAudioUrl = '';
    }
    renderMediaLab();
    const t0 = performance.now();
    try {
      const resp = await fetch('/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const errData = await resp.json().catch(() => null);
        throw new Error((errData && errData.error && errData.error.message) || ('HTTP ' + resp.status));
      }
      const blob = await resp.blob();
      mediaState.ttsAudioUrl = URL.createObjectURL(blob);
      mediaState.ttsFormat = format;
      mediaState.ttsDurationMs = Math.round(performance.now() - t0);
    } catch (err) {
      mediaState.ttsError = err.message || String(err);
    } finally {
      mediaState.ttsBusy = false;
      renderMediaLab();
    }
  }

  async function runYoloLab() {
    const fileInput = $('media-yolo-file');
    const file = fileInput && fileInput.files && fileInput.files[0];
    if (!file) {
      mediaState.yoloError = 'Please select an image file first.';
      renderMediaLab();
      return;
    }
    const conf = ($('media-yolo-conf') ? $('media-yolo-conf').value : '0.25');
    const maxDet = ($('media-yolo-max') ? $('media-yolo-max').value : '100');
    const fd = new FormData();
    fd.append('image', file, file.name);
    fd.append('confidence', conf);
    fd.append('max_detections', maxDet);

    if (mediaState.yoloImageUrl) URL.revokeObjectURL(mediaState.yoloImageUrl);
    mediaState.yoloImageUrl = URL.createObjectURL(file);
    mediaState.yoloBusy = true;
    mediaState.yoloError = '';
    mediaState.yoloDetections = null;
    renderMediaLab();
    try {
      const resp = await fetch('/v1/vision/detections', { method: 'POST', body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error((data && data.error && data.error.message) || ('HTTP ' + resp.status));
      mediaState.yoloDetections = Array.isArray(data.detections) ? data.detections : [];
      mediaState.yoloDurationMs = Number(data.duration_ms) || 0;
    } catch (err) {
      mediaState.yoloError = err.message || String(err);
    } finally {
      mediaState.yoloBusy = false;
      renderMediaLab();
    }
  }

  function openMediaModal(open) {
    const modal = $('media-modal');
    if (!modal) return;
    modal.classList.toggle('hidden', !open);
    if (open) {
      renderMediaLab();
    }
  }

  function bindUiEvents() {
    if ($('logs-btn')) $('logs-btn').addEventListener('click', () => openLogsModal(true));
    if ($('logs-close-btn')) $('logs-close-btn').addEventListener('click', () => openLogsModal(false));
    if ($('logs-modal')) {
      $('logs-modal').addEventListener('click', (e) => {
        if (e.target === $('logs-modal')) openLogsModal(false);
      });
    }
    if ($('logs-auto-checkbox')) $('logs-auto-checkbox').addEventListener('change', scheduleLogPoll);
    if ($('logs-level-filter')) $('logs-level-filter').addEventListener('change', renderLogsModal);
    if ($('logs-source-filter')) $('logs-source-filter').addEventListener('change', renderLogsModal);
    if ($('logs-search-input')) $('logs-search-input').addEventListener('input', renderLogsModal);
    if ($('logs-bottom-btn')) {
      $('logs-bottom-btn').addEventListener('click', () => {
        const b = $('logs-body');
        if (b) { logState.autoScroll = true; b.scrollTop = b.scrollHeight; }
      });
    }
    if ($('logs-clear-btn')) {
      $('logs-clear-btn').addEventListener('click', () => {
        logState.clearedBeforeSeq = logState.latestSeq;
        renderLogsModal();
      });
    }
    if ($('logs-copy-btn')) {
      $('logs-copy-btn').addEventListener('click', async () => {
        const b = $('logs-body');
        if (!b) return;
        const lines = Array.from(b.querySelectorAll('.log-line')).map((el) => el.textContent).join('\n');
        await navigator.clipboard.writeText(lines).catch(() => {});
        $('logs-copy-btn').textContent = t('copied');
        setTimeout(() => { $('logs-copy-btn').textContent = t('copy'); }, 1200);
      });
    }

    if ($('media-btn')) $('media-btn').addEventListener('click', () => openMediaModal(true));
    if ($('media-close-btn')) $('media-close-btn').addEventListener('click', () => openMediaModal(false));
    if ($('media-modal')) {
      $('media-modal').addEventListener('click', (e) => {
        if (e.target === $('media-modal')) openMediaModal(false);
      });
      $('media-modal').addEventListener('click', (e) => {
        const tabBtn = e.target.closest('.media-tab-btn');
        if (tabBtn) {
          mediaState.tab = tabBtn.dataset.mediaTab || 'asr';
          renderMediaLab();
          return;
        }
        if (e.target.closest('#media-asr-run')) { runAsrLab(); return; }
        if (e.target.closest('#media-tts-run')) { runTtsLab(); return; }
        if (e.target.closest('#media-yolo-run')) { runYoloLab(); return; }
      });
      $('media-modal').addEventListener('input', (e) => {
        if (e.target.id === 'media-yolo-conf' && $('yolo-conf-val')) {
          $('yolo-conf-val').textContent = Number(e.target.value).toFixed(2);
        }
      });
    }
  }

  window.AilaExtras = {
    init(ctx) {
      hostCtx = ctx;
      bindUiEvents();
      bindConfigEnvEvents();
    },
    renderConfigExtraHtml(cfg) {
      return renderEnvSectionHtml(cfg);
    },
    collectConfigExtra(payload) {
      if (envState.draftEnv) {
        payload.restart_required.env = { ...envState.draftEnv };
      }
    },
    onConfigLoaded(cfg) {
      if (cfg) cfg._envResetDraft = true;
      syncEnvStateFromConfig(cfg);
    },
    onHealthUpdate(h) {
      if (h && h.modalities) {
        mediaState.modalities = h.modalities;
        updateMediaStatusPills();
        if ($('media-modal') && !$('media-modal').classList.contains('hidden')) {
          // Refresh loaded/unloaded badges without wiping user file inputs unless empty.
          updateMediaStatusPills();
        }
      }
    },
    onLangChange() {
      if (isLogsModalOpen()) renderLogsModal();
      if ($('media-modal') && !$('media-modal').classList.contains('hidden')) renderMediaLab();
    },
    buildMultimodalExamples(baseUrl) {
      return {
        curl: '\n\n# 4. ASR speech-to-text\n' +
          'curl -s "' + baseUrl + '/v1/audio/transcriptions" \\\n' +
          '  -F "file=@sample.wav" -F "response_format=json"\n\n' +
          '# 5. TTS text-to-speech\n' +
          'curl -s "' + baseUrl + '/v1/audio/speech" \\\n' +
          '  -H "Content-Type: application/json" \\\n' +
          '  -d \'{"input":"你好，欢迎使用 Aila 推理服务。","response_format":"wav"}\' -o speech.wav\n\n' +
          '# 6. YOLO26 object detection\n' +
          'curl -s "' + baseUrl + '/v1/vision/detections" \\\n' +
          '  -F "image=@photo.jpg" -F "confidence=0.25" -F "max_detections=50"',
        python: '\n# Multimodal endpoints (ASR / TTS / YOLO)\n' +
          'import requests\n' +
          'asr = requests.post("' + baseUrl + '/v1/audio/transcriptions", files={"file": open("sample.wav", "rb")}).json()\n' +
          'wav = requests.post("' + baseUrl + '/v1/audio/speech", json={"input": "Hello Aila", "response_format": "wav"}).content\n' +
          'det = requests.post("' + baseUrl + '/v1/vision/detections", files={"image": open("photo.jpg", "rb")}, data={"confidence": "0.25"}).json()\n',
        js: '\n// Multimodal endpoints (ASR / TTS / YOLO)\n' +
          'const ttsResp = await fetch("' + baseUrl + '/v1/audio/speech", {\n' +
          '  method: "POST",\n' +
          '  headers: { "Content-Type": "application/json" },\n' +
          '  body: JSON.stringify({ input: "Hello Aila", response_format: "wav" }),\n' +
          '});\n' +
          'const wavBlob = await ttsResp.blob();\n',
      };
    },
  };
})();
