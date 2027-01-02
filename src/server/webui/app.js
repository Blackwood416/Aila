(() => {
  'use strict';

  const STORAGE_SESSIONS = 'aila.sessions.v1';
  const STORAGE_ACTIVE = 'aila.activeSessionId.v1';
  const STORAGE_SETTINGS = 'aila.settings.v1';
  const STORAGE_THEME = 'aila.theme.v1';
  const STORAGE_VIEW = 'aila.viewMode.v1';
  const STORAGE_GRID_COUNT = 'aila.gridCount.v1';
  const STORAGE_SEND_MODE = 'aila.sendKeyMode.v1';
  const STORAGE_API_KEY = 'aila.apiKey.v1';

  const DEFAULT_SETTINGS = {
    systemPrompt: '',
    enableThinking: true,
    reasoningEffort: '',
    maxThinkingTokens: 0,
    temperature: 0.6,
    topP: 0.95,
    topK: 20,
    maxTokens: 0,
    repetitionPenalty: 1.0,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => window.AilaMarkdown.escapeHtml(s);
  const renderMd = (s) => window.AilaMarkdown.render(s);
  const t = (k, vars) => window.AilaI18n.t(k, vars);
  const showToast = (msg, kind = 'info', ms = 2400) => {
    if (window.AilaToast && typeof window.AilaToast.show === 'function') {
      window.AilaToast.show(msg, kind, ms);
    }
  };
  const copyTextToClipboard = (text) => {
    if (window.AilaExtras && typeof window.AilaExtras.copyTextToClipboard === 'function') {
      return window.AilaExtras.copyTextToClipboard(text);
    }
    return Promise.resolve(false);
  };

  const state = {
    sessions: [],
    activeId: null,
    settings: { ...DEFAULT_SETTINGS },
    server: {
      modelId: 'qwen3',
      backend: 'qwen3_nf4',
      kvType: 'bf16',
      host: '127.0.0.1',
      port: 8080,
      contextLength: 4096,
      maxCompletionTokens: 1024,
      maxNewTokensCeiling: 4095,
      maxVisionImages: 8,
      maxSessions: 4,
      maxDecodeBatchSize: 1,
      reuseSessions: true,
      defaultTemperature: 0.6,
      prefillChunkSize: 512,
      restartPending: false,
      authRequired: false,
      status: 'connecting',
      activeRequests: 0,
      models: [],
      reasoningEffortSupported: false,
      reasoningEffortLevels: [],
      defaultReasoningEffort: '',
      dflash2Enabled: false,
      dflash2BlockSize: 0,
      modelState: '',
      queuedRequests: 0,
      decodeTokPerS: 0,
    },
    apiKey: '',
    authPromptDismissed: false,
    configData: null,
    activeStreams: new Map(), // sessionId -> { abortController, assistantMsg, thinkTimer }
    editIndex: null,
    paneEditIndex: new Map(), // paneIdx -> msgIdx
    paneEditImages: new Map(), // paneIdx -> string[] (preserved multimodal images while editing)
    lastStorageWarnKey: '',
    lastStorageWarnAt: 0,
    searchQuery: '',
    apiTab: 'curl',
    workspace: 'chat', // 'chat' | 'monitor'
    viewMode: 'single', // 'single' | 'grid'
    hasRenderedSingle: false,
    renderedSingleSessionId: null,
    gridCount: 2,
    sendKeyMode: 'enter', // 'enter' | 'ctrl-enter'
    paneSessionIds: [],
    healthTimer: null,
    healthInFlight: false,
    lastHealth: null,
    lastTelemetry: null,
    healthReachable: false,
    modalities: { llm: true, vision: false, asr: false, align: false, tts: false, yolo: false },
    pendingImages: [], // [{ dataUrl, name }]
    pendingImagesRender: null,
    imagePreviewReturnFocus: null,
    autoOpenedMediaOnly: false,
    ttsRuntime: new Map(), // msgId -> { url, loading, open, error, abortController }
    micRecorder: null,
    micRecording: false,
    micStarting: false,
    micBusy: false,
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

  const FALLBACK_BACKEND_CATALOG = [
    { id: 'qwen3_nf4', supports_continuous_batching: true },
    { id: 'qwen3_bf16', supports_continuous_batching: true },
    { id: 'qwen35_nf4', supports_continuous_batching: true },
    { id: 'qwen35_bf16', supports_continuous_batching: true },
    { id: 'qwen4exp_nf4', supports_continuous_batching: true },
    { id: 'muse_glimmer_mlx4', supports_continuous_batching: true },
    { id: 'mistral_large5_mxfp4', supports_continuous_batching: false },
    { id: 'diffusion_gemma_nf4', supports_continuous_batching: false },
    { id: 'qwen3_asr', supports_continuous_batching: false },
    { id: 'qwen3_forced_aligner', supports_continuous_batching: false },
    { id: 'qwen3_tts', supports_continuous_batching: false },
    { id: 'voxcpm2', supports_continuous_batching: false },
    { id: 'yolo26', supports_continuous_batching: false },
  ];

  function getBackendCatalog(cfg) {
    if (cfg && Array.isArray(cfg.backend_catalog) && cfg.backend_catalog.length > 0) {
      return cfg.backend_catalog;
    }
    return FALLBACK_BACKEND_CATALOG;
  }

  function getBackendSelectOptions(cfg, activeBackend, savedBackend) {
    const opts = ['auto'];
    for (const entry of getBackendCatalog(cfg)) {
      if (entry && typeof entry.id === 'string' && entry.id && !opts.includes(entry.id)) {
        opts.push(entry.id);
      }
    }
    for (const cur of [activeBackend, savedBackend]) {
      if (typeof cur === 'string' && cur && !opts.includes(cur)) {
        opts.push(cur);
      }
    }
    return opts;
  }

  function backendSupportsContinuousBatching(backendId, cfg) {
    if (!backendId) return true;
    const entry = getBackendCatalog(cfg).find((item) => item && item.id === backendId);
    if (!entry) return true;
    return entry.supports_continuous_batching !== false;
  }

  function uid() {
    return Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
  }

  function updateAuthUi() {
    const btn = $('auth-btn');
    const dot = $('auth-btn-dot');
    if (dot) {
      dot.classList.toggle('hidden', !(state.server.authRequired && !state.apiKey));
    }
    if (btn) {
      btn.classList.toggle('btn-active', Boolean(state.apiKey));
    }
  }

  function openAuthModal(open, opts = {}) {
    const modal = $('auth-modal');
    if (!modal) return;
    modal.classList.toggle('hidden', !open);
    if (!open) {
      if (opts.dismissed) state.authPromptDismissed = true;
      return;
    }
    const input = $('auth-key-input');
    if (input) {
      input.value = state.apiKey || '';
      setTimeout(() => { input.focus(); input.select(); }, 20);
    }
    const banner = $('auth-modal-banner');
    if (banner) {
      if (opts.reason === 'unauthorized') {
        banner.className = 'config-banner err';
        banner.textContent = t('authUnauthorizedBanner');
      } else if (state.server.authRequired) {
        banner.className = 'config-banner warn';
        banner.textContent = t('authRequiredBanner');
      } else {
        banner.className = 'config-banner';
        banner.textContent = t('authNotRequiredBanner');
      }
    }
  }

  async function apiFetch(url, init = {}) {
    const fetchInit = (init && typeof init === 'object') ? { ...init } : {};
    const skipAuthPrompt = Boolean(fetchInit.skipAuthPrompt);
    delete fetchInit.skipAuthPrompt;
    const isProtectedUrl = typeof url === 'string' && (url.startsWith('/v1/') || url.startsWith('/api/') || url === '/health');
    if (isProtectedUrl && state.apiKey) {
      const headers = new Headers(fetchInit.headers || {});
      if (!headers.has('Authorization')) {
        headers.set('Authorization', 'Bearer ' + state.apiKey);
      }
      fetchInit.headers = headers;
    }
    const resp = await fetch(url, fetchInit);
    if (resp.status === 401) {
      state.server.authRequired = true;
      updateAuthUi();
      if (!skipAuthPrompt) {
        openAuthModal(true, { reason: 'unauthorized' });
      }
    }
    return resp;
  }

  window.AilaAuth = {
    apiFetch,
    getApiKey: () => state.apiKey,
    isAuthRequired: () => Boolean(state.server.authRequired),
    openAuthModal: (opts) => openAuthModal(true, opts),
  };

  function isSessionStreaming(sessionId) {
    return Boolean(sessionId && state.activeStreams.has(sessionId));
  }

  function anyStreaming() {
    return state.activeStreams.size > 0;
  }

  function revokeTtsForMessageId(msgId) {
    if (!msgId) return;
    const entry = state.ttsRuntime.get(msgId);
    if (entry) {
      if (entry.abortController) {
        try { entry.abortController.abort(); } catch { /* ignore */ }
      }
      if (entry.url) {
        URL.revokeObjectURL(entry.url);
      }
    }
    state.ttsRuntime.delete(msgId);
  }

  function revokeTtsForMessages(messages) {
    if (!Array.isArray(messages)) return;
    for (const m of messages) {
      if (m && m.id) revokeTtsForMessageId(m.id);
    }
  }

  function revokeTtsForSession(session) {
    if (!session || !Array.isArray(session.messages)) return;
    revokeTtsForMessages(session.messages);
  }

  function revokeAllTts() {
    for (const entry of state.ttsRuntime.values()) {
      if (entry && entry.abortController) {
        try { entry.abortController.abort(); } catch { /* ignore */ }
      }
      if (entry && entry.url) URL.revokeObjectURL(entry.url);
    }
    state.ttsRuntime.clear();
  }

  function cleanTextForTts(raw) {
    let text = String(raw || '');
    text = text.replace(/<think>[\s\S]*?<\/think>/g, '');
    text = text.replace(/```[\w-]*\n?/g, '').replace(/```/g, '');
    text = text.replace(/`([^`]+)`/g, '$1');
    text = text.replace(/\*\*([^*]+)\*\*/g, '$1').replace(/__([^_]+)__/g, '$1');
    text = text.replace(/^\s{0,3}#{1,6}\s+/gm, '');
    return text.trim();
  }

  function formatStreamPhaseText(msg) {
    const started = msg.streamStartAt || msg.startedAtPerf || performance.now();
    const sec = formatDurationSec(performance.now() - started);
    const queued = state.activeStreams.size > state.server.maxSessions ||
      (state.server.maxSessions > 1 && state.server.activeRequests >= state.server.maxSessions);
    return t(queued ? 'streamWaitQueuedFmt' : 'streamWaitPrefillFmt', { sec });
  }

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function notifyStorageWarning(warnKey, msg, kind = 'warn') {
    const now = Date.now();
    if (state.lastStorageWarnKey === warnKey && (now - state.lastStorageWarnAt) < 8000) {
      return;
    }
    state.lastStorageWarnKey = warnKey;
    state.lastStorageWarnAt = now;
    showToast(msg, kind, 5000);
  }

  function saveSettings() {
    try {
      localStorage.setItem(STORAGE_SETTINGS, JSON.stringify(state.settings));
    } catch { /* ignore storage quota errors */ }
  }

  function saveUiState() {
    try {
      localStorage.setItem(STORAGE_ACTIVE, state.activeId || '');
      localStorage.setItem(STORAGE_VIEW, state.viewMode);
      localStorage.setItem(STORAGE_GRID_COUNT, String(state.gridCount));
    } catch { /* ignore storage quota errors */ }
  }

  function buildPrunedSessionsSnapshot(stripRefs, stripCount) {
    const strippedSet = new Set();
    for (let i = 0; i < stripCount && i < stripRefs.length; i++) {
      strippedSet.add(stripRefs[i].key);
    }
    return state.sessions.map((s, sIdx) => {
      if (!s || !Array.isArray(s.messages)) return s;
      let changed = false;
      const nextMsgs = s.messages.map((m, mIdx) => {
        if (m && Array.isArray(m.images) && m.images.length && strippedSet.has(sIdx + ':' + mIdx)) {
          changed = true;
          const copy = { ...m };
          delete copy.images;
          return copy;
        }
        return m;
      });
      return changed ? { ...s, messages: nextMsgs } : s;
    });
  }

  function saveSessions() {
    try {
      localStorage.setItem(STORAGE_SESSIONS, JSON.stringify(state.sessions));
      state.lastStorageWarnKey = '';
      return { ok: true, strippedImages: 0 };
    } catch {
      // QuotaExceeded fallback: non-destructively prune images from oldest non-active sessions first,
      // keeping in-memory state.sessions untouched and warning the user.
      const visibleIds = new Set();
      if (state.activeId) visibleIds.add(state.activeId);
      if (state.viewMode === 'grid' && Array.isArray(state.paneSessionIds)) {
        for (let i = 0; i < state.gridCount; i++) {
          if (state.paneSessionIds[i]) visibleIds.add(state.paneSessionIds[i]);
        }
      }
      const imageEntries = [];
      let totalImages = 0;
      for (let sIdx = 0; sIdx < state.sessions.length; sIdx++) {
        const s = state.sessions[sIdx];
        if (!s || !Array.isArray(s.messages)) continue;
        const isVisible = visibleIds.has(s.id) ? 1 : 0;
        const stamp = Number(s.updatedAt || s.createdAt || 0);
        for (let mIdx = 0; mIdx < s.messages.length; mIdx++) {
          const m = s.messages[mIdx];
          if (m && Array.isArray(m.images) && m.images.length) {
            totalImages += m.images.length;
            imageEntries.push({
              key: sIdx + ':' + mIdx,
              isVisible,
              stamp,
              sIdx,
              mIdx,
              imageCount: m.images.length,
            });
          }
        }
      }
      // Evict oldest non-visible sessions first, and oldest messages within each session first.
      imageEntries.sort((a, b) =>
        (a.isVisible - b.isVisible) ||
        (a.stamp - b.stamp) ||
        (b.sIdx - a.sIdx) ||
        (a.mIdx - b.mIdx)
      );

      if (imageEntries.length > 0) {
        const tryWriteCount = (count) => {
          try {
            const snapshot = buildPrunedSessionsSnapshot(imageEntries, count);
            localStorage.setItem(STORAGE_SESSIONS, JSON.stringify(snapshot));
            return true;
          } catch {
            return false;
          }
        };
        if (tryWriteCount(imageEntries.length)) {
          let lo = 1;
          let hi = imageEntries.length;
          let best = imageEntries.length;
          while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (tryWriteCount(mid)) {
              best = mid;
              hi = mid;
            } else {
              lo = mid + 1;
            }
          }
          // Ensure the minimal-pruned snapshot is what remains stored in localStorage.
          if (best !== imageEntries.length) {
            tryWriteCount(best);
          }
          let strippedImages = 0;
          for (let i = 0; i < best; i++) strippedImages += imageEntries[i].imageCount;
          const keptImages = Math.max(0, totalImages - strippedImages);
          notifyStorageWarning(
            'pruned:' + strippedImages + ':' + keptImages,
            t('toastStorageQuotaImagesPruned', { stripped: strippedImages, kept: keptImages }),
            'warn'
          );
          return { ok: true, strippedImages, keptImages };
        }
      }

      notifyStorageWarning('failed', t('toastStorageSaveFailed'), 'err');
      return { ok: false, strippedImages: 0 };
    }
  }

  function saveState() {
    saveSessions();
    saveUiState();
    saveSettings();
  }

  function applyTheme(theme) {
    const th = theme === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', th);
    $('theme-icon-sun').classList.toggle('hidden', th === 'light');
    $('theme-icon-moon').classList.toggle('hidden', th === 'dark');
    try { localStorage.setItem(STORAGE_THEME, th); } catch { /* ignore */ }
    if (window.AilaMonitor && typeof window.AilaMonitor.onThemeChange === 'function') {
      window.AilaMonitor.onThemeChange();
    }
  }

  function initTheme() {
    let saved = null;
    try { saved = localStorage.getItem(STORAGE_THEME); } catch { /* ignore */ }
    if (saved === 'light' || saved === 'dark') {
      applyTheme(saved);
    } else {
      applyTheme('dark');
    }
  }

  function getSessionById(id) {
    return state.sessions.find((s) => s.id === id) || null;
  }

  function getActiveSession() {
    return getSessionById(state.activeId);
  }

  function isDefaultTitle(title) {
    return !title || title === 'New Chat' || title === '新对话';
  }

  function createSession(activate = true) {
    const s = {
      id: uid(),
      title: t('newChatSessionTitle'),
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: [],
    };
    state.sessions.unshift(s);
    if (activate) {
      resetSingleEditState();
      state.activeId = s.id;
    }
    saveSessions();
    saveUiState();
    if (activate) renderAll();
    else refreshPaneSelectOptions();
    return s;
  }

  function cloneSessionMessages(messages) {
    if (!Array.isArray(messages)) return [];
    return messages.map((m) => {
      const copy = {
        id: uid(),
        role: m.role,
        content: m.content !== undefined ? String(m.content) : '',
      };
      if (m.role === 'user' && Array.isArray(m.images) && m.images.length) {
        const validImages = m.images
          .filter((img) => typeof img === 'string' && /^data:image\//i.test(img.trim()))
          .map((img) => img.trim());
        if (validImages.length) {
          copy.images = validImages;
        }
      }
      if (m.role === 'assistant') {
        if (m.model) copy.model = m.model;
        if (m.reasoning) copy.reasoning = String(m.reasoning);
        if (m.thinkMs) copy.thinkMs = Number(m.thinkMs) || 0;
        if (m.genMs) copy.genMs = Number(m.genMs) || 0;
        if (m.decodeMs) copy.decodeMs = Number(m.decodeMs) || 0;
        copy.thinkingActive = false;
        if (m.thinkExpanded !== undefined) copy.thinkExpanded = Boolean(m.thinkExpanded);
        if (m.usage) copy.usage = JSON.parse(JSON.stringify(m.usage));
        if (m.error) copy.error = String(m.error);
        if (m.errorInfo && typeof m.errorInfo === 'object') copy.errorInfo = { ...m.errorInfo };
        if (m.stopped) copy.stopped = true;
      }
      return copy;
    });
  }

  function forkSession(sourceSession, upToIndex = null) {
    if (!sourceSession) return null;
    const msgs = Array.isArray(sourceSession.messages) ? sourceSession.messages : [];
    const endIdx = (upToIndex !== null && upToIndex !== undefined)
      ? Math.max(0, Math.min(msgs.length, Number(upToIndex) + 1))
      : msgs.length;
    const baseTitle = isDefaultTitle(sourceSession.title) ? t('newChatSessionTitle') : sourceSession.title;
    const forked = {
      id: uid(),
      title: (baseTitle + t('forkSuffix')).slice(0, 80),
      createdAt: Date.now(),
      updatedAt: Date.now(),
      messages: cloneSessionMessages(msgs.slice(0, endIdx)),
    };
    state.sessions.unshift(forked);
    if (state.viewMode === 'single') {
      resetSingleEditState();
      state.activeId = forked.id;
      saveSessions();
      saveUiState();
      renderAll();
    } else {
      saveSessions();
      renderSessions();
      refreshPaneSelectOptions();
    }
    showToast(t('toastSessionForked'), 'ok');
    return forked;
  }

  function sessionMatchesQuery(session, query) {
    const needle = String(query || '').trim().toLowerCase();
    if (!needle) return true;
    const displayTitle = (isDefaultTitle(session.title) ? t('newChatSessionTitle') : session.title).toLowerCase();
    if (displayTitle.includes(needle) || String(session.title || '').toLowerCase().includes(needle)) {
      return true;
    }
    if (Array.isArray(session.messages)) {
      for (const m of session.messages) {
        if (m.content && String(m.content).toLowerCase().includes(needle)) return true;
        if (m.reasoning && String(m.reasoning).toLowerCase().includes(needle)) return true;
      }
    }
    return false;
  }

  function ensureSession() {
    return getActiveSession() || createSession(true);
  }

  function ensurePaneSessions() {
    const target = state.gridCount;
    const slots = new Array(target).fill(null);
    const used = new Set();
    const current = Array.isArray(state.paneSessionIds) ? state.paneSessionIds : [];
    for (let i = 0; i < target; i++) {
      const id = current[i];
      if (id && getSessionById(id) && !used.has(id)) {
        slots[i] = id;
        used.add(id);
      }
    }
    for (let i = 0; i < target; i++) {
      if (slots[i]) continue;
      const next = state.sessions.find((s) => !used.has(s.id));
      const sid = next ? next.id : createSession(false).id;
      slots[i] = sid;
      used.add(sid);
    }
    state.paneSessionIds = slots;
  }

  function clampSettings() {
    const maxCap = Math.max(1, Number(state.server.maxCompletionTokens) || 1024);
    const rawMax = Number(state.settings.maxTokens);
    state.settings.maxTokens = (!Number.isFinite(rawMax) || rawMax <= 0)
      ? 0
      : Math.min(maxCap, Math.max(1, Math.round(rawMax)));
    state.settings.temperature = Math.min(2, Math.max(0, Number(state.settings.temperature) || 0));
    state.settings.topP = Math.min(1, Math.max(0.05, Number(state.settings.topP) || 0.95));
    state.settings.topK = Math.max(0, Math.round(Number(state.settings.topK) || 0));
    state.settings.maxThinkingTokens = Math.max(0, Math.round(Number(state.settings.maxThinkingTokens) || 0));
    state.settings.repetitionPenalty = Math.min(2, Math.max(0.5, Number(state.settings.repetitionPenalty) || 1));
    if (typeof state.settings.reasoningEffort !== 'string') state.settings.reasoningEffort = '';
    const levels = Array.isArray(state.server.reasoningEffortLevels) ? state.server.reasoningEffortLevels : [];
    if (state.settings.reasoningEffort && levels.length && !levels.includes(state.settings.reasoningEffort)) {
      state.settings.reasoningEffort = '';
    }
  }

  function syncReasoningEffortControl() {
    const field = $('field-reasoning-effort');
    const sel = $('param-reasoning-effort');
    if (!field || !sel) return;
    const supported = Boolean(state.server.reasoningEffortSupported) &&
      Array.isArray(state.server.reasoningEffortLevels) &&
      state.server.reasoningEffortLevels.length > 0;
    field.classList.toggle('hidden', !supported);
    if (!supported) return;
    const levels = state.server.reasoningEffortLevels;
    const defLvl = state.server.defaultReasoningEffort || levels[levels.length - 1] || 'high';
    const optKey = levels.join(',') + '|' + defLvl + '|' + ((window.AilaI18n && window.AilaI18n.getLang) ? window.AilaI18n.getLang() : 'en');
    if (sel._optKey !== optKey) {
      sel._optKey = optKey;
      sel.innerHTML = '';
      const defOpt = document.createElement('option');
      defOpt.value = '';
      defOpt.textContent = t('reasoningEffortDefault', { level: defLvl });
      sel.appendChild(defOpt);
      for (const lvl of levels) {
        const opt = document.createElement('option');
        opt.value = lvl;
        opt.textContent = lvl;
        sel.appendChild(opt);
      }
    }
    sel.disabled = !Boolean(state.settings.enableThinking);
    if (document.activeElement !== sel) {
      sel.value = state.settings.reasoningEffort || '';
    }
  }

  function syncDflash2TemperatureHint() {
    const el = $('param-dflash2-hint');
    if (!el) return;
    const temp = Number(state.settings.temperature) || 0;
    const topK = Number(state.settings.topK) || 0;
    const rep = Number(state.settings.repetitionPenalty);
    const hasPenalty = Number.isFinite(rep) && Math.abs(rep - 1.0) > 1e-6;
    const unsupportedTopK = temp > 0 && (topK <= 0 || topK > 64);
    const show = Boolean(state.server.dflash2Enabled) && (hasPenalty || unsupportedTopK);
    el.classList.toggle('hidden', !show);
  }

  function syncSettingsInputs() {
    clampSettings();
    const active = document.activeElement;
    if (active !== $('param-system')) $('param-system').value = state.settings.systemPrompt || '';
    $('param-thinking').checked = Boolean(state.settings.enableThinking);
    syncReasoningEffortControl();
    $('param-thinking-budget').max = String(state.server.maxCompletionTokens);
    if (active !== $('param-thinking-budget')) $('param-thinking-budget').value = state.settings.maxThinkingTokens;
    $('param-max-tokens').max = String(state.server.maxCompletionTokens);
    if (active !== $('param-max-tokens')) $('param-max-tokens').value = state.settings.maxTokens;
    $('param-max-limit').textContent = t('maxTokensLimitFmt', { max: state.server.maxCompletionTokens });
    if (active !== $('param-temperature')) $('param-temperature').value = state.settings.temperature;
    $('val-temperature').textContent = Number(state.settings.temperature).toFixed(2);
    syncDflash2TemperatureHint();
    if (active !== $('param-top-p')) $('param-top-p').value = state.settings.topP;
    $('val-top-p').textContent = Number(state.settings.topP).toFixed(2);
    if (active !== $('param-top-k')) $('param-top-k').value = state.settings.topK;
    if (active !== $('param-rep-penalty')) $('param-rep-penalty').value = state.settings.repetitionPenalty;
    if ($('param-send-mode') && active !== $('param-send-mode')) {
      $('param-send-mode').value = state.sendKeyMode;
    }
  }

  function readSettingsFromInputs() {
    state.settings.systemPrompt = $('param-system').value;
    state.settings.enableThinking = $('param-thinking').checked;
    if ($('param-reasoning-effort')) {
      state.settings.reasoningEffort = $('param-reasoning-effort').value || '';
    }
    state.settings.maxThinkingTokens = Number($('param-thinking-budget').value);
    state.settings.maxTokens = Number($('param-max-tokens').value);
    state.settings.temperature = Number($('param-temperature').value);
    state.settings.topP = Number($('param-top-p').value);
    state.settings.topK = Number($('param-top-k').value);
    state.settings.repetitionPenalty = Number($('param-rep-penalty').value);
    clampSettings();
    $('val-temperature').textContent = state.settings.temperature.toFixed(2);
    $('val-top-p').textContent = state.settings.topP.toFixed(2);
    syncReasoningEffortControl();
    syncDflash2TemperatureHint();
    saveSettings();
    updateModelUi();
    if (!$('api-modal').classList.contains('hidden')) renderApiModal();
  }

  function splitInlineThink(content) {
    if (!content) return { reasoning: '', answer: '', thinkingOpen: false };
    const start = content.indexOf('<think>');
    if (start === -1) return { reasoning: '', answer: content, thinkingOpen: false };
    const before = content.slice(0, start);
    const afterStart = content.slice(start + 7);
    const end = afterStart.indexOf('</think>');
    if (end === -1) {
      return { reasoning: afterStart, answer: before, thinkingOpen: true };
    }
    return {
      reasoning: afterStart.slice(0, end),
      answer: (before + afterStart.slice(end + 8)).replace(/^\n+/, ''),
      thinkingOpen: false,
    };
  }

  function createThinkState() {
    return { phase: 'none', openIdx: -1, closeIdx: -1 };
  }

  function advanceThinkState(msg, prevLen) {
    let ts = msg._thinkState;
    if (!ts) {
      ts = createThinkState();
      msg._thinkState = ts;
    }
    const content = msg.content || '';
    const wasNone = ts.phase === 'none';
    if (ts.phase === 'none') {
      const openIdx = content.indexOf('<think>', Math.max(0, prevLen - 6));
      if (openIdx !== -1) {
        ts.openIdx = openIdx;
        ts.phase = 'open';
      }
    }
    if (ts.phase === 'open') {
      const closeIdx = content.indexOf('</think>', Math.max(ts.openIdx + 7, prevLen - 7));
      if (closeIdx !== -1) {
        ts.closeIdx = closeIdx;
        ts.phase = 'closed';
      }
    }
    return { phase: ts.phase, openedAndClosedInChunk: wasNone && ts.phase === 'closed' };
  }

  function getMessageParts(msg, isLive) {
    let reasoning = msg.reasoning || '';
    let content = msg.content || '';
    let inlineOpen = false;
    if (!reasoning) {
      if (isLive && msg._thinkState) {
        const ts = msg._thinkState;
        if (ts.phase === 'open') {
          reasoning = content.slice(ts.openIdx + 7);
          content = content.slice(0, ts.openIdx);
          inlineOpen = true;
        } else if (ts.phase === 'closed') {
          reasoning = content.slice(ts.openIdx + 7, ts.closeIdx);
          const before = ts.openIdx > 0 ? content.slice(0, ts.openIdx) : '';
          const after = content.slice(ts.closeIdx + 8);
          content = (before + after).replace(/^\n+/, '');
        }
      } else if (content.includes('<think>')) {
        const split = splitInlineThink(content);
        reasoning = split.reasoning;
        content = split.answer;
        inlineOpen = split.thinkingOpen;
      }
    }
    const thinkingActive = Boolean(isLive && (msg.thinkingActive || inlineOpen));
    return { reasoning, content, thinkingActive };
  }

  function normalizeLiveContent(contentEl, content, canReuse) {
    if (!canReuse) {
      const hasCr = content.includes('\r');
      contentEl._liveNorm = hasCr ? content.replace(/\r\n?/g, '\n') : content;
      contentEl._liveRawLen = content.length;
      contentEl._liveRawHead = content.slice(0, Math.min(64, content.length));
      contentEl._liveRawTail = content.slice(Math.max(0, content.length - 16));
      contentEl._liveEndsWithCr = hasCr && content.endsWith('\r');
      contentEl._liveHasCr = hasCr;
      return contentEl._liveNorm;
    }
    const prevRawLen = contentEl._liveRawLen || 0;
    if (content.length > prevRawLen) {
      let rawDelta = content.slice(prevRawLen);
      const deltaEndsWithCr = rawDelta.endsWith('\r');
      if (contentEl._liveEndsWithCr && rawDelta.charCodeAt(0) === 10) {
        rawDelta = rawDelta.slice(1);
      }
      const deltaHasCr = rawDelta.includes('\r');
      if (deltaHasCr) contentEl._liveHasCr = true;
      if (contentEl._liveHasCr) {
        const normDelta = deltaHasCr ? rawDelta.replace(/\r\n?/g, '\n') : rawDelta;
        contentEl._liveNorm += normDelta;
      } else {
        contentEl._liveNorm = content;
      }
      contentEl._liveRawLen = content.length;
      if (prevRawLen < 64) {
        contentEl._liveRawHead = content.slice(0, Math.min(64, content.length));
      }
      contentEl._liveRawTail = content.slice(Math.max(0, content.length - 16));
      contentEl._liveEndsWithCr = deltaEndsWithCr;
    }
    return contentEl._liveNorm;
  }

  function translateStatus(raw) {
    if (!raw) return t('status_offline');
    const key = 'status_' + String(raw).toLowerCase();
    const translated = t(key);
    return translated === key ? String(raw) : translated;
  }

  function formatDurationSec(ms) {
    return ((Math.max(0, Number(ms) || 0)) / 1000).toFixed(1);
  }

  function formatThinkHeader(msg, thinkingActive) {
    const sec = formatDurationSec(msg.thinkMs || 0);
    if (thinkingActive) {
      return '<span class="pulse-dot"></span><span>' + esc(t('thinkingLiveFmt', { sec })) + '</span>';
    }
    return '<span>' + esc(t('thoughtDoneFmt', { sec })) + '</span>';
  }

  function formatUsageLine(msg) {
    if (!msg.usage) return '';
    const cachedN = msg.usage.prompt_tokens_details && msg.usage.prompt_tokens_details.cached_tokens;
    const cached = cachedN ? t('cachedFmt', { n: cachedN }) : '';
    let tps = '';
    const decodeMs = Number(msg.decodeMs) || Number(msg.genMs) || 0;
    if (decodeMs > 0 && msg.usage.completion_tokens > 0) {
      const rate = (msg.usage.completion_tokens / (decodeMs / 1000)).toFixed(1);
      tps = t('tpsFmt', { tps: rate });
    }
    return t('usageFmt', {
      inTok: msg.usage.prompt_tokens,
      cached,
      outTok: msg.usage.completion_tokens,
      tps,
    });
  }

  function formatHeaderMetrics(msg, isLive) {
    const elapsedMs = isLive && msg.startedAtPerf ? (performance.now() - msg.startedAtPerf) : (msg.genMs || 0);
    const decodeMs = isLive
      ? (msg.firstTokenAtPerf ? Math.max(1, performance.now() - msg.firstTokenAtPerf) : 0)
      : (Number(msg.decodeMs) || Number(msg.genMs) || 0);
    const parts = [];
    if (elapsedMs > 0) parts.push(formatDurationSec(elapsedMs) + 's');
    if (msg.usage && msg.usage.completion_tokens > 0 && decodeMs > 0) {
      parts.push((msg.usage.completion_tokens / (decodeMs / 1000)).toFixed(1) + ' tok/s');
    }
    return parts.join(' · ');
  }

  function ensureAssistantShell(el, idx) {
    let bubble = el.querySelector(':scope > .msg-bubble');
    if (bubble) return bubble;
    el.innerHTML =
      '<div class="msg-bubble">' +
      '<div class="msg-header">' +
      '<div class="msg-header-left">' +
      '<span class="msg-role-badge"></span>' +
      '<span class="msg-model-name"></span>' +
      '<span class="msg-live-pill hidden"><span class="pulse-dot"></span><span class="msg-live-text"></span></span>' +
      '</div>' +
      '<div class="msg-header-right"></div>' +
      '</div>' +
      '<div class="msg-content"></div>' +
      '<div class="msg-error hidden"></div>' +
      '</div>' +
      '<div class="msg-footer"></div>';
    el.dataset.idx = String(idx);
    return el.querySelector(':scope > .msg-bubble');
  }

  function syncAssistantElement(el, msg, idx, isLast, isLive, sessionStreaming, compact) {
    el.dataset.idx = String(idx);
    const bubble = ensureAssistantShell(el, idx);
    const { reasoning, content, thinkingActive } = getMessageParts(msg, isLive);

    const roleBadge = bubble.querySelector('.msg-role-badge');
    const roleLabel = t('assistantBadge');
    if (roleBadge.textContent !== roleLabel) roleBadge.textContent = roleLabel;

    const modelEl = bubble.querySelector('.msg-model-name');
    const modelName = msg.model || state.server.modelId || '';
    if (modelEl.textContent !== modelName) modelEl.textContent = modelName;

    const livePill = bubble.querySelector('.msg-live-pill');
    livePill.classList.toggle('hidden', !isLive);
    if (isLive) {
      const liveText = thinkingActive
        ? t('thinkingLiveFmt', { sec: formatDurationSec(msg.thinkMs || 0) })
        : t('generating');
      const liveTextEl = livePill.querySelector('.msg-live-text');
      if (liveTextEl.textContent !== liveText) liveTextEl.textContent = liveText;
    }

    const headerRight = bubble.querySelector('.msg-header-right');
    const headerMeta = formatHeaderMetrics(msg, isLive);
    if (headerRight.textContent !== headerMeta) headerRight.textContent = headerMeta;

    const contentEl = bubble.querySelector(':scope > .msg-content');
    let phaseEl = bubble.querySelector(':scope > .stream-phase-hint');
    const showWaitPhase = Boolean(isLive && msg.streamPhase === 'waiting' && !reasoning && !content);
    if (showWaitPhase) {
      if (!phaseEl) {
        phaseEl = document.createElement('div');
        phaseEl.className = 'stream-phase-hint';
        phaseEl.innerHTML = '<span class="pulse-dot"></span><span class="stream-phase-text"></span>';
        bubble.insertBefore(phaseEl, contentEl);
      }
      const phaseText = formatStreamPhaseText(msg);
      const phaseTextEl = phaseEl.querySelector('.stream-phase-text');
      if (phaseTextEl && phaseTextEl.textContent !== phaseText) phaseTextEl.textContent = phaseText;
    } else if (phaseEl) {
      phaseEl.remove();
    }

    let box = bubble.querySelector(':scope > .thinking-box');
    if (reasoning || thinkingActive) {
      const expanded = msg.thinkExpanded !== undefined ? msg.thinkExpanded : thinkingActive;
      if (!box) {
        box = document.createElement('div');
        box.className = 'thinking-box';
        box.innerHTML =
          '<button class="thinking-toggle" type="button">' +
          '<span class="thinking-label"></span>' +
          '<span class="thinking-toggle-action"></span>' +
          '</button>' +
          '<div class="thinking-body" tabindex="0"></div>';
        bubble.insertBefore(box, contentEl);
      }
      box.dataset.msgIdx = String(idx);

      const labelEl = box.querySelector('.thinking-label');
      const labelHtml = formatThinkHeader(msg, thinkingActive);
      if (labelEl._lastHtml !== labelHtml) {
        labelEl._lastHtml = labelHtml;
        labelEl.innerHTML = labelHtml;
      }

      const toggleActionEl = box.querySelector('.thinking-toggle-action');
      const toggleLabel = t(expanded ? 'hide' : 'show');
      if (toggleActionEl.textContent !== toggleLabel) toggleActionEl.textContent = toggleLabel;

      const bodyEl = box.querySelector('.thinking-body');
      const wasHidden = bodyEl.classList.contains('hidden');
      bodyEl.classList.toggle('hidden', !expanded);

      const prevText = bodyEl._renderedText || '';
      if (reasoning !== prevText || (expanded && wasHidden)) {
        const stickToBottom = expanded && !wasHidden && (bodyEl.scrollHeight - bodyEl.scrollTop - bodyEl.clientHeight < 24);
        if (reasoning !== prevText) {
          if (
            prevText.length > 0 &&
            reasoning.startsWith(prevText) &&
            bodyEl.firstChild &&
            bodyEl.firstChild.nodeType === Node.TEXT_NODE &&
            bodyEl.childNodes.length === 1
          ) {
            bodyEl.firstChild.appendData(reasoning.slice(prevText.length));
          } else {
            bodyEl.textContent = reasoning;
          }
          bodyEl._renderedText = reasoning;
        }
        if (expanded && (stickToBottom || wasHidden)) {
          bodyEl.scrollTop = bodyEl.scrollHeight;
        }
      }
    } else if (box) {
      box.remove();
    }

    const lang = (window.AilaI18n && window.AilaI18n.getLang) ? window.AilaI18n.getLang() : 'en';
    const mdApi = window.AilaMarkdown;
    if (isLive && content && mdApi && typeof mdApi.splitStableBoundary === 'function' && typeof mdApi.renderBlocksHtml === 'function') {
      const prevRawLen = contentEl._liveRawLen || 0;
      const rawHeadSample = content.slice(0, Math.min(64, prevRawLen));
      const rawTailSample = content.slice(Math.max(0, prevRawLen - 16), prevRawLen);
      const canReuse = Boolean(
        contentEl._liveMdBody &&
        contentEl._liveLang === lang &&
        contentEl._liveMsgId === msg.id &&
        content.length >= prevRawLen &&
        rawHeadSample === (contentEl._liveRawHead || '') &&
        rawTailSample === (contentEl._liveRawTail || '')
      );
      if (!canReuse) {
        contentEl.className = 'msg-content';
        contentEl.innerHTML = '<div class="md-body"><div class="md-tail"></div></div>';
        contentEl._liveMdBody = contentEl.firstElementChild;
        contentEl._liveTailEl = contentEl._liveMdBody.querySelector(':scope > .md-tail');
        contentEl._liveCommittedLen = 0;
        contentEl._liveCommittedHead = '';
        contentEl._liveTailKey = '';
        contentEl._liveBoundaryState = { scanPos: 0, fence: null, mathFence: null, hasContent: false, lastSafe: 0 };
        contentEl._liveLang = lang;
        contentEl._liveMsgId = msg.id;
      } else if (!contentEl._liveBoundaryState) {
        const seeded = contentEl._liveCommittedLen || 0;
        contentEl._liveBoundaryState = { scanPos: seeded, fence: null, mathFence: null, hasContent: false, lastSafe: seeded };
      }
      const norm = normalizeLiveContent(contentEl, content, canReuse);
      const splitPos = mdApi.splitStableBoundary(norm, contentEl._liveBoundaryState);
      const tailEl = contentEl._liveTailEl;
      const committedSoFar = contentEl._liveCommittedLen || 0;
      if (splitPos > committedSoFar) {
        const delta = norm.slice(committedSoFar, splitPos);
        const deltaHtml = mdApi.renderBlocksHtml(delta, { fastTail: false });
        if (deltaHtml) tailEl.insertAdjacentHTML('beforebegin', deltaHtml);
        contentEl._liveCommittedLen = splitPos;
        contentEl._liveCommittedHead = norm.slice(0, Math.min(64, splitPos));
      }
      const tailText = norm.slice(contentEl._liveCommittedLen || 0);
      if (contentEl._liveTailKey !== tailText) {
        contentEl._liveTailKey = tailText;
        tailEl.innerHTML = tailText ? mdApi.renderBlocksHtml(tailText, { fastTail: true }) : '';
      }
      contentEl._contentKey = '';
    } else {
      contentEl._liveMdBody = null;
      contentEl._liveTailEl = null;
      contentEl._liveCommittedLen = 0;
      contentEl._liveCommittedHead = '';
      contentEl._liveTailKey = '';
      contentEl._liveBoundaryState = null;
      contentEl._liveNorm = '';
      contentEl._liveRawLen = 0;
      contentEl._liveRawHead = '';
      contentEl._liveRawTail = '';
      contentEl._liveEndsWithCr = false;
      contentEl._liveHasCr = false;
      const contentKey = content ? ('md:' + lang + ':' + content) : (isLive && !reasoning && !showWaitPhase ? ('gen:' + lang) : 'empty');
      if (contentEl._contentKey !== contentKey) {
        contentEl._contentKey = contentKey;
        if (content) {
          contentEl.className = 'msg-content';
          contentEl.innerHTML = renderMd(content);
        } else if (isLive && !reasoning && !showWaitPhase) {
          contentEl.className = 'msg-content muted';
          contentEl.textContent = t('generating');
        } else {
          contentEl.className = 'msg-content';
          contentEl.innerHTML = '';
        }
      }
    }

    const errEl = bubble.querySelector(':scope > .msg-error');
    if (msg.error || msg.errorInfo) {
      errEl.classList.remove('hidden');
      const errKey = lang + ':' + JSON.stringify(msg.errorInfo || msg.error);
      if (errEl._errKey !== errKey) {
        errEl._errKey = errKey;
        if (window.AilaExtras && typeof window.AilaExtras.renderFriendlyErrorHtml === 'function') {
          errEl.innerHTML = window.AilaExtras.renderFriendlyErrorHtml(msg.errorInfo || { message: msg.error, context: 'chat' });
        } else {
          errEl.textContent = msg.error || '';
        }
      }
    } else {
      errEl.classList.add('hidden');
      if (errEl._errKey) {
        errEl._errKey = '';
        errEl.innerHTML = '';
      }
    }

    const ttsState = msg.id ? state.ttsRuntime.get(msg.id) : null;
    let ttsBar = bubble.querySelector(':scope > .msg-tts-bar');
    if (ttsState && ((ttsState.open && ttsState.url) || ttsState.error)) {
      if (!ttsBar) {
        ttsBar = document.createElement('div');
        ttsBar.className = 'msg-tts-bar';
        bubble.appendChild(ttsBar);
      }
      const ttsKey = ttsState.error ? ('err:' + ttsState.error) : ('url:' + ttsState.url);
      if (ttsBar._ttsKey !== ttsKey) {
        ttsBar._ttsKey = ttsKey;
        if (ttsState.error) {
          ttsBar.innerHTML = '<div class="muted" style="color:var(--danger);">' + esc(ttsState.error) + '</div>';
        } else {
          ttsBar.innerHTML = '<audio controls autoplay src="' + esc(ttsState.url) + '"></audio>';
        }
      }
    } else if (ttsBar) {
      ttsBar.remove();
    }

    const footerEl = el.querySelector(':scope > .msg-footer');
    let footerHtml = '';
    if (!isLive) {
      footerHtml += '<button class="btn btn-ghost btn-xs copy-msg-btn" type="button" data-idx="' + idx + '">' + esc(t('copy')) + '</button>';
      if (state.modalities.tts && content.trim()) {
        const ttsLabelKey = (ttsState && ttsState.loading)
          ? 'ttsSynthesizing'
          : (ttsState && ttsState.open && ttsState.url) ? 'ttsHideAudio' : 'ttsReadAloud';
        footerHtml += '<button class="btn btn-ghost btn-xs tts-msg-btn" type="button" data-idx="' + idx + '"' +
          (ttsState && ttsState.loading ? ' disabled' : '') + '>' + esc(t(ttsLabelKey)) + '</button>';
      }
      if (!sessionStreaming) {
        footerHtml += '<button class="btn btn-ghost btn-xs regen-btn" type="button" data-idx="' + idx + '">' + esc(t('regenerate')) + '</button>';
        footerHtml += '<button class="btn btn-ghost btn-xs fork-msg-btn" type="button" data-idx="' + idx + '">' + esc(t('fork')) + '</button>';
      }
      if (msg.stopped) footerHtml += '<span class="muted">' + esc(t('stopped')) + '</span>';
      const usageLine = formatUsageLine(msg);
      if (usageLine) footerHtml += '<span class="muted">' + esc(usageLine) + '</span>';
    }
    if (footerEl._footerHtml !== footerHtml) {
      footerEl._footerHtml = footerHtml;
      footerEl.innerHTML = footerHtml;
    }
  }

  function renderSessionMessagesInto(container, session) {
    const msgs = session ? session.messages : [];
    const sessionStreaming = session ? isSessionStreaming(session.id) : false;
    container.innerHTML = '';
    msgs.forEach((msg, idx) => {
      const el = document.createElement('div');
      const isLast = idx === msgs.length - 1;
      const isLive = sessionStreaming && isLast && msg.role === 'assistant';
      el.className = 'msg ' + (msg.role === 'user' ? 'msg-user' : 'msg-assistant');
      el.dataset.idx = String(idx);
      if (msg.role === 'user') {
        let imgsHtml = '';
        if (Array.isArray(msg.images) && msg.images.length) {
          imgsHtml = '<div class="msg-images">' +
            msg.images.map((src) =>
              '<button class="msg-img-btn" type="button" aria-label="' + esc(t('imagePreviewOpenLabel')) + '">' +
              '<img class="msg-img-thumb" src="' + esc(src) + '" alt="' + esc(t('imagePreviewAlt')) + '" />' +
              '</button>'
            ).join('') +
            '</div>';
        }
        el.innerHTML =
          '<div class="msg-bubble">' + imgsHtml + esc(msg.content) + '</div>' +
          '<div class="msg-footer">' +
          (!sessionStreaming
            ? '<button class="btn btn-ghost btn-xs copy-msg-btn" type="button" data-idx="' + idx + '">' + esc(t('copy')) + '</button>' +
              '<button class="btn btn-ghost btn-xs edit-msg-btn" type="button" data-idx="' + idx + '">' + esc(t('edit')) + '</button>' +
              '<button class="btn btn-ghost btn-xs fork-msg-btn" type="button" data-idx="' + idx + '">' + esc(t('fork')) + '</button>'
            : '') +
          '</div>';
      } else {
        syncAssistantElement(el, msg, idx, isLast, isLive, sessionStreaming);
      }
      container.appendChild(el);
    });
  }

  function renderSessions() {
    const list = $('session-list');
    list.innerHTML = '';
    const query = (state.searchQuery || '').trim();
    const visible = query ? state.sessions.filter((s) => sessionMatchesQuery(s, query)) : state.sessions;

    const clearBtn = $('session-search-clear');
    if (clearBtn) clearBtn.classList.toggle('hidden', !query);
    const metaEl = $('session-search-meta');
    if (metaEl) {
      metaEl.classList.toggle('hidden', !query);
      if (query) {
        metaEl.textContent = t('sessionSearchCountFmt', { matched: visible.length, total: state.sessions.length });
      }
    }
    const emptyEl = $('session-search-empty');
    if (emptyEl) {
      emptyEl.classList.toggle('hidden', !(query && visible.length === 0));
    }

    for (const s of visible) {
      const item = document.createElement('div');
      const live = isSessionStreaming(s.id);
      item.className = 'session-item' + (s.id === state.activeId ? ' active' : '');
      item.dataset.id = s.id;
      item.setAttribute('role', 'listitem');
      const displayTitle = isDefaultTitle(s.title) ? t('newChatSessionTitle') : s.title;
      item.innerHTML =
        (live ? '<span class="session-live-dot" title="' + esc(t('streamingBadge')) + '"></span>' : '') +
        '<span class="session-name">' + esc(displayTitle) + '</span>' +
        '<span class="session-actions">' +
        '<button class="btn btn-ghost btn-xs fork-session-btn" type="button" title="' + esc(t('forkTitle')) + '">' + esc(t('fork')) + '</button>' +
        '<button class="btn btn-ghost btn-xs rename-session-btn" type="button" title="' + esc(t('rename')) + '">' + esc(t('rename')) + '</button>' +
        '<button class="btn btn-ghost btn-xs delete-session-btn" type="button" title="' + esc(t('deleteTitle')) + '" aria-label="' + esc(t('deleteTitle')) + '">' +
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg></button>' +
        '</span>';
      list.appendChild(item);
    }
  }

  function isMediaOnlyMode() {
    return Boolean(state.lastHealth && state.lastHealth.status === 'ok' && state.modalities && state.modalities.llm === false);
  }

  function isSendKeyEvent(e) {
    if (e.key !== 'Enter' || e.isComposing) return false;
    if (state.sendKeyMode === 'ctrl-enter') {
      return Boolean(e.ctrlKey || e.metaKey);
    }
    return !e.shiftKey;
  }

  function updateSendModeUi() {
    const ctrlEnter = state.sendKeyMode === 'ctrl-enter';
    const mediaOnly = isMediaOnlyMode();
    const sel = $('param-send-mode');
    if (sel && sel.value !== state.sendKeyMode) sel.value = state.sendKeyMode;

    const promptInput = $('prompt-input');
    if (promptInput) {
      promptInput.placeholder = mediaOnly
        ? t('mediaOnlyInputPlaceholder')
        : t(ctrlEnter ? 'inputPlaceholderCtrlEnter' : 'inputPlaceholder');
    }
    const keyHint = $('composer-key-hint');
    if (keyHint) {
      keyHint.textContent = mediaOnly
        ? ''
        : t(ctrlEnter ? 'composerHintCtrlEnter' : 'composerHintEnter');
    }
    const panePh = t(ctrlEnter ? 'panePlaceholderCtrlEnter' : 'panePlaceholder');
    for (const el of document.querySelectorAll('.pane-input')) {
      el.placeholder = panePh;
    }
  }

  function exportActiveSessionMarkdown() {
    const session = getActiveSession();
    if (!session || !window.AilaExtras) return;
    const title = isDefaultTitle(session.title) ? t('newChatSessionTitle') : session.title;
    const md = window.AilaExtras.buildSessionMarkdown(session, {
      title,
      modelId: state.server.modelId,
      getParts: (m) => getMessageParts(m, false),
    });
    const filename = window.AilaExtras.sanitizeFilename(title, 'aila-session') + '.md';
    window.AilaExtras.downloadTextFile(filename, md, 'text/markdown;charset=utf-8');
    showToast(t('toastExportedMd', { file: filename }), 'ok');
  }

  function exportAllSessionsJson() {
    if (!window.AilaExtras) return;
    const payload = {
      version: 1,
      exportedAt: new Date().toISOString(),
      activeId: state.activeId,
      settings: state.settings,
      sessions: state.sessions,
    };
    const filename = window.AilaExtras.buildBackupFilename();
    window.AilaExtras.downloadTextFile(filename, JSON.stringify(payload, null, 2), 'application/json;charset=utf-8');
    showToast(t('toastExportedJson', { count: state.sessions.length }), 'ok');
  }

  async function importSessionsFromFile(file) {
    if (!file) return;
    let parsed;
    try {
      const text = await file.text();
      parsed = JSON.parse(text);
    } catch {
      showToast(t('toastImportInvalid'), 'err', 3200);
      return;
    }
    if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.sessions)) {
      showToast(t('toastImportInvalid'), 'err', 3200);
      return;
    }
    const existingIds = new Set(state.sessions.map((s) => s.id));
    const imported = [];
    for (const entry of parsed.sessions) {
      if (!entry || typeof entry !== 'object' || !Array.isArray(entry.messages)) continue;
      let nextId = (typeof entry.id === 'string' && entry.id.trim()) ? entry.id.trim() : uid();
      if (existingIds.has(nextId)) {
        nextId = uid();
      }
      existingIds.add(nextId);
      const validMsgs = entry.messages.filter((m) => m && typeof m === 'object' && (m.role === 'user' || m.role === 'assistant'));
      const rawTitle = typeof entry.title === 'string' && entry.title.trim() ? entry.title.trim().slice(0, 80) : t('newChatSessionTitle');
      imported.push({
        id: nextId,
        title: rawTitle,
        createdAt: Number(entry.createdAt) || Date.now(),
        updatedAt: Number(entry.updatedAt) || Date.now(),
        messages: cloneSessionMessages(validMsgs),
      });
    }
    if (!imported.length) {
      showToast(t('toastImportEmpty'), 'warn', 2800);
      return;
    }

    state.sessions = [...imported, ...state.sessions];
    const activeSession = getActiveSession();
    if (
      state.viewMode === 'single' &&
      (!activeSession || (activeSession.messages.length === 0 && !isSessionStreaming(activeSession.id)))
    ) {
      resetSingleEditState();
      state.activeId = imported[0].id;
    }
    saveSessions();
    saveUiState();
    renderSessions();
    refreshPaneSelectOptions();
    if (state.viewMode === 'single') {
      renderSingleMessages();
    }
    updateModelUi();
    showToast(t('toastImportedSessions', { count: imported.length }), 'ok');
  }

  function updateSingleSessionHeader() {
    const session = getActiveSession();
    const title = session ? (isDefaultTitle(session.title) ? t('newChatSessionTitle') : session.title) : t('newChatSessionTitle');
    $('session-title').textContent = title;
  }

  function renderSingleMessages(preserveScroll = false) {
    const session = getActiveSession();
    const msgs = session ? session.messages : [];
    const mediaOnly = isMediaOnlyMode();
    updateSingleSessionHeader();
    $('empty-state').classList.toggle('hidden', !mediaOnly && msgs.length > 0);
    $('chat-messages').classList.toggle('hidden', mediaOnly);
    const scrollEl = $('chat-scroll');
    const nearBottom = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 120;
    const prevTop = scrollEl.scrollTop;
    renderSessionMessagesInto($('chat-messages'), session);
    state.hasRenderedSingle = true;
    state.renderedSingleSessionId = session ? session.id : null;
    if (preserveScroll && !nearBottom) {
      scrollEl.scrollTop = prevTop;
    } else {
      scrollEl.scrollTop = scrollEl.scrollHeight;
    }
  }

  function buildPaneSelectOptionsHtml(selectedId) {
    let optionsHtml = '';
    for (const s of state.sessions) {
      const sTitle = isDefaultTitle(s.title) ? t('newChatSessionTitle') : s.title;
      optionsHtml += '<option value="' + esc(s.id) + '"' + (s.id === selectedId ? ' selected' : '') + '>' + esc(sTitle) + '</option>';
    }
    return optionsHtml;
  }

  function refreshPaneSelectOptions() {
    if (state.viewMode !== 'grid') return;
    const grid = $('concurrent-grid');
    if (!grid) return;
    for (const pane of grid.querySelectorAll('.concurrent-pane')) {
      const sel = pane.querySelector('.pane-select');
      const sid = pane.dataset.sessionId;
      if (sel) {
        sel.innerHTML = buildPaneSelectOptionsHtml(sid);
        sel.value = sid;
      }
    }
  }

  function autoResizePaneInput(el) {
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = Math.min(120, el.scrollHeight) + 'px';
  }

  function buildConcurrentPaneElement(paneIdx) {
    const pane = document.createElement('div');
    pane.className = 'concurrent-pane';
    pane.dataset.paneIdx = String(paneIdx);
    pane.innerHTML =
      '<div class="pane-header">' +
      '<div class="pane-header-left">' +
      '<strong class="pane-label"></strong>' +
      '<select class="pane-select" data-pane-idx="' + paneIdx + '"></select>' +
      '</div>' +
      '<button class="btn btn-ghost btn-xs pane-clear-btn" type="button">' + esc(t('paneClear')) + '</button>' +
      '</div>' +
      '<div class="pane-messages"></div>' +
      '<div class="pane-edit-banner hidden">' +
      '<span class="pane-edit-label"></span>' +
      '<button class="btn btn-ghost btn-xs pane-cancel-edit-btn" type="button"></button>' +
      '</div>' +
      '<div class="pane-composer">' +
      '<textarea class="pane-input" rows="1"></textarea>' +
      '<button class="btn btn-primary btn-xs pane-send-btn" type="button"></button>' +
      '</div>';
    return pane;
  }

  function syncConcurrentPane(paneIdx, opts = {}) {
    if (state.viewMode !== 'grid') return;
    const grid = $('concurrent-grid');
    const pane = grid.querySelector('.concurrent-pane[data-pane-idx="' + paneIdx + '"]');
    if (!pane) {
      renderConcurrentGrid();
      return;
    }
    const sid = state.paneSessionIds[paneIdx];
    const session = getSessionById(sid);
    const live = isSessionStreaming(sid);
    pane.dataset.sessionId = sid;
    pane.classList.toggle('is-streaming', live);

    const labelEl = pane.querySelector('.pane-label');
    if (labelEl) labelEl.textContent = t('paneLabelFmt', { n: paneIdx + 1 });

    const sel = pane.querySelector('.pane-select');
    if (sel) {
      sel.dataset.paneIdx = String(paneIdx);
      sel.innerHTML = buildPaneSelectOptionsHtml(sid);
      sel.value = sid;
    }

    const clearBtn = pane.querySelector('.pane-clear-btn');
    if (clearBtn) {
      clearBtn.dataset.sessionId = sid;
      clearBtn.dataset.paneIdx = String(paneIdx);
      clearBtn.disabled = live;
      clearBtn.textContent = t('paneClear');
    }

    const body = pane.querySelector('.pane-messages');
    if (body) {
      const nearBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 80;
      const prevTop = body.scrollTop;
      renderSessionMessagesInto(body, session);
      if (opts.preserveScroll && !nearBottom) {
        body.scrollTop = prevTop;
      } else {
        body.scrollTop = body.scrollHeight;
      }
    }

    if (live && state.paneEditIndex.has(paneIdx)) {
      clearPaneEditState(paneIdx);
    }
    const editing = !live && state.paneEditIndex.has(paneIdx);
    const editBanner = pane.querySelector('.pane-edit-banner');
    if (editBanner) {
      editBanner.classList.toggle('hidden', !editing);
      const editLabel = editBanner.querySelector('.pane-edit-label');
      if (editLabel) editLabel.textContent = t('paneEditBanner');
      const cancelBtn = editBanner.querySelector('.pane-cancel-edit-btn');
      if (cancelBtn) {
        cancelBtn.textContent = t('cancel');
        cancelBtn.dataset.paneIdx = String(paneIdx);
      }
    }

    const input = pane.querySelector('.pane-input');
    if (input) {
      input.dataset.sessionId = sid;
      input.dataset.paneIdx = String(paneIdx);
      input.placeholder = t(state.sendKeyMode === 'ctrl-enter' ? 'panePlaceholderCtrlEnter' : 'panePlaceholder');
      if (opts.clearInput) {
        input.value = '';
        autoResizePaneInput(input);
      }
    }

    updateConcurrentPaneChrome(sid);
  }

  function renderConcurrentPaneBySession(sessionId, opts = {}) {
    if (state.viewMode !== 'grid') return;
    ensurePaneSessions();
    const grid = $('concurrent-grid');
    if (!grid.querySelector('.concurrent-pane')) {
      renderConcurrentGrid();
      return;
    }
    for (let i = 0; i < state.gridCount; i++) {
      const pane = grid.querySelector('.concurrent-pane[data-pane-idx="' + i + '"]');
      if (state.paneSessionIds[i] === sessionId || (pane && pane.dataset.sessionId === sessionId)) {
        syncConcurrentPane(i, opts);
      }
    }
  }

  function renderConcurrentGrid() {
    if (state.viewMode !== 'grid') return;
    ensurePaneSessions();
    $('concurrent-server-info').textContent = t('concurrentInfoFmt', {
      sessions: state.server.maxSessions,
      batch: state.server.maxDecodeBatchSize,
    });
    const hintEl = $('concurrent-batch-hint');
    if (state.server.maxDecodeBatchSize <= 1 && backendSupportsContinuousBatching(state.server.backend, state.configData)) {
      hintEl.textContent = t('concurrentBatchHint', { sessions: state.server.maxSessions });
      hintEl.classList.remove('hidden');
    } else {
      hintEl.classList.add('hidden');
    }
    $('broadcast-input').placeholder = t('broadcastPlaceholder', { n: state.gridCount });
    $('broadcast-stop-btn').classList.toggle('hidden', !anyStreaming());
    for (const btn of document.querySelectorAll('.slot-count-btn')) {
      btn.classList.toggle('btn-active', Number(btn.dataset.slots) === state.gridCount);
    }

    const grid = $('concurrent-grid');
    grid.className = 'concurrent-grid' + (state.gridCount === 3 ? ' cols-3' : state.gridCount === 4 ? ' cols-4' : '');

    for (const existing of Array.from(grid.querySelectorAll('.concurrent-pane'))) {
      if (Number(existing.dataset.paneIdx) >= state.gridCount) {
        clearPaneEditState(Number(existing.dataset.paneIdx));
        existing.remove();
      }
    }

    for (let i = 0; i < state.gridCount; i++) {
      if (!grid.querySelector('.concurrent-pane[data-pane-idx="' + i + '"]')) {
        grid.appendChild(buildConcurrentPaneElement(i));
      }
      syncConcurrentPane(i);
    }
  }

  function isThinkingBodyFocused(msgEl) {
    const active = document.activeElement;
    return Boolean(active && msgEl && msgEl.contains(active) && active.classList.contains('thinking-body'));
  }

  function updateAssistantDomForSession(sessionId, isLive, targetIdx) {
    const session = getSessionById(sessionId);
    if (!session || !session.messages.length) return;
    const idx = Number.isInteger(targetIdx) ? targetIdx : (session.messages.length - 1);
    const msg = session.messages[idx];
    if (!msg || msg.role !== 'assistant') return;
    const isLast = idx === session.messages.length - 1;
    const live = Boolean(isLive && isLast);
    const sessionStreaming = isSessionStreaming(sessionId);

    if (state.viewMode === 'single' && sessionId === state.activeId) {
      const el = $('chat-messages').querySelector('.msg[data-idx="' + idx + '"]');
      if (el) {
        const scrollEl = $('chat-scroll');
        const nearBottom = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 120;
        syncAssistantElement(el, msg, idx, isLast, live, sessionStreaming);
        if (live && nearBottom && !isThinkingBodyFocused(el)) {
          scrollEl.scrollTop = scrollEl.scrollHeight;
        }
      }
    }

    if (state.viewMode === 'grid') {
      const panes = $('concurrent-grid').querySelectorAll('.concurrent-pane');
      for (const pane of panes) {
        if (pane.dataset.sessionId !== sessionId) continue;
        const msgBox = pane.querySelector('.pane-messages');
        const el = msgBox && msgBox.querySelector('.msg[data-idx="' + idx + '"]');
        if (el) {
          const nearBottom = msgBox.scrollHeight - msgBox.scrollTop - msgBox.clientHeight < 80;
          syncAssistantElement(el, msg, idx, isLast, live, sessionStreaming);
          if (live && nearBottom && !isThinkingBodyFocused(el)) {
            msgBox.scrollTop = msgBox.scrollHeight;
          }
        }
      }
    }
  }

  function updateLiveAssistantDom(sessionId) {
    updateAssistantDomForSession(sessionId, true);
  }

  function scheduleLiveAssistantDom(sessionId, streamCtx) {
    if (!streamCtx) {
      updateLiveAssistantDom(sessionId);
      return;
    }
    if (streamCtx.rafId) return;
    const raf = typeof requestAnimationFrame === 'function'
      ? requestAnimationFrame
      : (fn) => setTimeout(fn, 16);
    streamCtx.rafId = raf(() => {
      streamCtx.rafId = 0;
      if (state.activeStreams.get(sessionId) === streamCtx) {
        updateLiveAssistantDom(sessionId);
      }
    });
  }

  function updateConcurrentPaneChrome(sessionId) {
    if (state.viewMode !== 'grid') return;
    const panes = $('concurrent-grid').querySelectorAll('.concurrent-pane');
    for (const pane of panes) {
      if (pane.dataset.sessionId !== sessionId) continue;
      const live = isSessionStreaming(sessionId);
      pane.classList.toggle('is-streaming', live);
      const clearBtn = pane.querySelector('.pane-clear-btn');
      if (clearBtn) clearBtn.disabled = live;
      const left = pane.querySelector('.pane-header-left');
      if (left) {
        const existingDot = left.querySelector('.pulse-dot');
        const existingBadge = left.querySelector('.pane-live-badge');
        if (live && !existingDot) {
          left.insertAdjacentHTML('beforeend', '<span class="pulse-dot"></span><span class="muted pane-live-badge">' + esc(t('streamingBadge')) + '</span>');
        } else if (live && existingBadge) {
          const badgeText = t('streamingBadge');
          if (existingBadge.textContent !== badgeText) existingBadge.textContent = badgeText;
        } else if (!live) {
          if (existingDot) existingDot.remove();
          if (existingBadge) existingBadge.remove();
        }
      }
      const footer = pane.querySelector('.pane-composer');
      if (footer) {
        const oldBtn = footer.querySelector('.pane-send-btn, .pane-stop-btn');
        if (oldBtn) {
          const nextBtn = document.createElement('button');
          nextBtn.type = 'button';
          nextBtn.dataset.sessionId = sessionId;
          nextBtn.className = live ? 'btn btn-danger btn-xs pane-stop-btn' : 'btn btn-primary btn-xs pane-send-btn';
          nextBtn.textContent = t(live ? 'stop' : 'send');
          oldBtn.replaceWith(nextBtn);
        }
      }
    }
  }

  function renderComposerState() {
    const activeLive = isSessionStreaming(state.activeId);
    $('send-btn').classList.toggle('hidden', activeLive);
    $('stop-btn').classList.toggle('hidden', !activeLive);
    $('edit-banner').classList.toggle('hidden', state.editIndex === null);
    $('clear-sessions-btn').disabled = anyStreaming();
    $('broadcast-stop-btn').classList.toggle('hidden', !anyStreaming());
  }

  function renderViewToggle() {
    const isMonitor = state.workspace === 'monitor';
    const isGrid = state.viewMode === 'grid';
    const appEl = $('app');
    if (appEl) appEl.classList.toggle('is-monitor-mode', isMonitor);
    if ($('monitor-view')) $('monitor-view').classList.toggle('hidden', !isMonitor);
    $('single-view').classList.toggle('hidden', isMonitor || isGrid);
    $('concurrent-view').classList.toggle('hidden', isMonitor || !isGrid);
    $('view-mode-btn').classList.toggle('btn-active', isGrid);
    $('view-mode-label').textContent = t(isGrid ? 'viewSingle' : 'viewConcurrent');
    if ($('nav-chat-btn')) $('nav-chat-btn').classList.toggle('is-active', !isMonitor);
    if ($('nav-monitor-btn')) $('nav-monitor-btn').classList.toggle('is-active', isMonitor);
  }

  function setWorkspace(ws) {
    const prev = state.workspace;
    const next = ws === 'monitor' ? 'monitor' : 'chat';
    if (next !== 'chat') {
      cancelChatMicRecording();
    }
    state.workspace = next;
    renderViewToggle();
    if (next === 'chat') {
      if (state.viewMode === 'grid') {
        const grid = $('concurrent-grid');
        if (!grid || !grid.querySelector('.concurrent-pane')) {
          renderConcurrentGrid();
        }
      } else if (!state.hasRenderedSingle || state.renderedSingleSessionId !== state.activeId) {
        renderSingleMessages(true);
      }
    }
    updateBackdrop();
    if (window.AilaMonitor && typeof window.AilaMonitor.setActive === 'function') {
      window.AilaMonitor.setActive(next === 'monitor');
    }
    if (next === 'monitor') {
      scheduleHealthPoll();
    } else if (prev === 'monitor') {
      if (shouldPollHealth()) refreshHealth();
      else scheduleHealthPoll();
    }
    updateHealthPillDisplay();
  }

  function renderAll() {
    renderViewToggle();
    renderSessions();
    if (state.viewMode === 'single') {
      renderSingleMessages();
    } else {
      renderConcurrentGrid();
    }
    renderComposerState();
    updateModelUi();
  }

  function resetSingleEditState(opts = {}) {
    const wasEditing = state.editIndex !== null;
    state.editIndex = null;
    const shouldClearInput = Boolean(opts.forceClearInput || (wasEditing && opts.clearInput !== false));
    const shouldClearImages = Boolean(opts.forceClearImages || (wasEditing && opts.clearImages !== false));
    if (shouldClearInput) {
      const promptEl = $('prompt-input');
      if (promptEl) {
        promptEl.value = '';
        autoResizeInput();
      }
    }
    if (shouldClearImages && state.pendingImages.length) {
      state.pendingImages = [];
      renderPendingImages();
    }
  }

  function clearPaneEditState(paneIdx) {
    state.paneEditIndex.delete(paneIdx);
    state.paneEditImages.delete(paneIdx);
  }

  function clearAllPaneEdits() {
    state.paneEditIndex.clear();
    state.paneEditImages.clear();
  }

  function setEditMode(idx) {
    const session = getActiveSession();
    if (!session || isSessionStreaming(session.id) || !session.messages[idx]) return;
    const msg = session.messages[idx];
    state.editIndex = idx;
    $('prompt-input').value = msg.content || '';
    const imgs = Array.isArray(msg.images) ? msg.images.filter(Boolean) : [];
    state.pendingImages = imgs.map((dataUrl, i) => ({
      dataUrl,
      name: 'image-' + (i + 1),
    }));
    renderPendingImages();
    autoResizeInput();
    renderComposerState();
    $('prompt-input').focus();
  }

  function cancelEdit() {
    resetSingleEditState({ forceClearInput: true, forceClearImages: true });
    renderComposerState();
  }

  function setPaneEditMode(paneIdx, session, idx) {
    if (!session || isSessionStreaming(session.id) || !session.messages[idx]) return;
    const pane = $('concurrent-grid').querySelector('.concurrent-pane[data-pane-idx="' + paneIdx + '"]');
    if (!pane) return;
    const msg = session.messages[idx];
    state.paneEditIndex.set(paneIdx, idx);
    const imgs = Array.isArray(msg.images) ? msg.images.filter(Boolean) : [];
    if (imgs.length) state.paneEditImages.set(paneIdx, imgs.slice());
    else state.paneEditImages.delete(paneIdx);
    const banner = pane.querySelector('.pane-edit-banner');
    if (banner) {
      banner.classList.remove('hidden');
      const lbl = banner.querySelector('.pane-edit-label');
      if (lbl) lbl.textContent = t('paneEditBanner');
      const btn = banner.querySelector('.pane-cancel-edit-btn');
      if (btn) {
        btn.textContent = t('cancel');
        btn.dataset.paneIdx = String(paneIdx);
      }
    }
    const input = pane.querySelector('.pane-input');
    if (input) {
      input.value = msg.content || '';
      autoResizePaneInput(input);
      input.focus();
    }
  }

  function cancelPaneEdit(paneIdx) {
    clearPaneEditState(paneIdx);
    const pane = $('concurrent-grid').querySelector('.concurrent-pane[data-pane-idx="' + paneIdx + '"]');
    if (!pane) return;
    const banner = pane.querySelector('.pane-edit-banner');
    if (banner) banner.classList.add('hidden');
    const input = pane.querySelector('.pane-input');
    if (input) {
      input.value = '';
      autoResizePaneInput(input);
    }
  }

  function autoResizeInput() {
    const el = $('prompt-input');
    el.style.height = 'auto';
    el.style.height = Math.min(180, el.scrollHeight) + 'px';
  }

  function getMaxVisionImages() {
    const cfgLimit = state.configData && state.configData.limits && Number(state.configData.limits.max_vision_images);
    if (Number.isFinite(cfgLimit) && cfgLimit >= 1) return Math.floor(cfgLimit);
    const srvLimit = Number(state.server.maxVisionImages);
    return (Number.isFinite(srvLimit) && srvLimit >= 1) ? Math.floor(srvLimit) : 8;
  }

  function countHistoryImages(messages, endExclusive) {
    if (!Array.isArray(messages)) return 0;
    const end = (endExclusive === null || endExclusive === undefined)
      ? messages.length
      : Math.max(0, Math.min(messages.length, endExclusive));
    let total = 0;
    for (let i = 0; i < end; i++) {
      const m = messages[i];
      if (m && m.role === 'user' && Array.isArray(m.images)) {
        total += m.images.length;
      }
    }
    return total;
  }

  function checkVisionImageLimit(messages, attachedCount, endExclusive) {
    if (!state.modalities || !state.modalities.vision) return true;
    const limit = getMaxVisionImages();
    const history = countHistoryImages(messages, endExclusive);
    const attached = Math.max(0, Number(attachedCount) || 0);
    const total = history + attached;
    if (total > limit) {
      showToast(t('vlTotalImagesExceededErr', { total, history, attached, limit }), 'err', 5000);
      return false;
    }
    return true;
  }

  function buildPayload(messages) {
    clampSettings();
    const apiMessages = [];
    const sys = (state.settings.systemPrompt || '').trim();
    if (sys) apiMessages.push({ role: 'system', content: sys });
    const allowVision = Boolean(state.modalities && state.modalities.vision);
    for (let i = 0; i < messages.length; i++) {
      const m = messages[i];
      if (m.role === 'assistant' && m.error && !String(m.content || '').trim()) {
        continue;
      }
      if (m.role === 'user' || m.role === 'assistant') {
        if (allowVision && m.role === 'user' && Array.isArray(m.images) && m.images.length) {
          const parts = [];
          for (let j = 0; j < m.images.length; j++) {
            parts.push({ type: 'image_url', image_url: { url: m.images[j] } });
          }
          const txt = String(m.content || '');
          if (txt) parts.push({ type: 'text', text: txt });
          apiMessages.push({ role: 'user', content: parts });
        } else {
          apiMessages.push({ role: m.role, content: String(m.content || '') });
        }
      }
    }
    const payload = {
      model: state.server.modelId,
      messages: apiMessages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: state.settings.temperature,
      top_p: state.settings.topP,
      top_k: state.settings.topK,
      repetition_penalty: state.settings.repetitionPenalty,
      enable_thinking: Boolean(state.settings.enableThinking),
    };
    if (state.settings.maxTokens > 0) {
      payload.max_tokens = state.settings.maxTokens;
    }
    if (state.settings.enableThinking && state.settings.maxThinkingTokens > 0) {
      payload.max_thinking_tokens = state.settings.maxThinkingTokens;
    }
    if (state.settings.enableThinking && state.server.reasoningEffortSupported && state.settings.reasoningEffort) {
      payload.reasoning_effort = state.settings.reasoningEffort;
    }
    return payload;
  }

  function updateThinkingLabels(sessionId, assistantMsg) {
    const html = formatThinkHeader(assistantMsg, true);
    const liveThinkText = t('thinkingLiveFmt', { sec: formatDurationSec(assistantMsg.thinkMs || 0) });
    const headerMeta = formatHeaderMetrics(assistantMsg, true);
    const updateContainer = (container) => {
      if (!container) return;
      const msgEl = container.querySelector('.msg:last-child');
      if (!msgEl) return;
      const label = msgEl.querySelector('.thinking-label');
      if (label && label._lastHtml !== html) {
        label._lastHtml = html;
        label.innerHTML = html;
      }
      const liveTextEl = msgEl.querySelector('.msg-live-text');
      if (liveTextEl && assistantMsg.thinkingActive && liveTextEl.textContent !== liveThinkText) {
        liveTextEl.textContent = liveThinkText;
      }
      const headerRight = msgEl.querySelector('.msg-header-right');
      if (headerRight && headerRight.textContent !== headerMeta) {
        headerRight.textContent = headerMeta;
      }
      if (assistantMsg.streamPhase === 'waiting') {
        const phaseTextEl = msgEl.querySelector('.stream-phase-text');
        if (phaseTextEl) {
          const phaseText = formatStreamPhaseText(assistantMsg);
          if (phaseTextEl.textContent !== phaseText) phaseTextEl.textContent = phaseText;
        }
      }
    };
    if (state.viewMode === 'single' && sessionId === state.activeId) {
      updateContainer($('chat-messages'));
    }
    if (state.viewMode === 'grid') {
      for (const pane of $('concurrent-grid').querySelectorAll('.concurrent-pane')) {
        if (pane.dataset.sessionId === sessionId) {
          updateContainer(pane.querySelector('.pane-messages'));
        }
      }
    }
  }

  function stopSessionStream(sessionId) {
    const ctx = state.activeStreams.get(sessionId);
    if (ctx && ctx.abortController) ctx.abortController.abort();
  }

  function stopAllStreams() {
    for (const ctx of state.activeStreams.values()) {
      if (ctx.abortController) ctx.abortController.abort();
    }
  }

  async function streamAssistantResponse(session) {
    if (!session || isSessionStreaming(session.id)) return;
    const history = session.messages.slice();
    const startedAt = performance.now();
    const assistantMsg = {
      id: uid(),
      role: 'assistant',
      model: state.server.modelId,
      content: '',
      reasoning: '',
      thinkMs: 0,
      genMs: 0,
      decodeMs: 0,
      startedAtPerf: startedAt,
      firstTokenAtPerf: 0,
      streamStartAt: startedAt,
      streamPhase: 'waiting',
      thinkingActive: false,
      thinkExpanded: undefined,
      usage: null,
      error: null,
      stopped: false,
      _thinkState: createThinkState(),
    };
    session.messages.push(assistantMsg);
    session.updatedAt = Date.now();

    const streamCtx = {
      abortController: new AbortController(),
      assistantMsg,
      thinkTimer: null,
      liveTimer: null,
      rafId: 0,
    };
    state.activeStreams.set(session.id, streamCtx);
    renderSessions();
    if (state.viewMode === 'single') {
      if (session.id === state.activeId) renderSingleMessages();
    } else {
      renderConcurrentPaneBySession(session.id);
    }
    renderComposerState();
    updateModelUi();
    scheduleHealthPoll();
    if (window.AilaMonitor && typeof window.AilaMonitor.onStreamingChange === 'function') {
      window.AilaMonitor.onStreamingChange();
    }
    setTimeout(() => {
      if (shouldPollHealth()) refreshHealth();
    }, 150);

    streamCtx.liveTimer = setInterval(() => {
      updateThinkingLabels(session.id, assistantMsg);
    }, 200);

    let thinkStartedAt = null;
    let firstTokenAt = null;
    const stopThinkTimer = () => {
      if (streamCtx.thinkTimer) {
        clearInterval(streamCtx.thinkTimer);
        streamCtx.thinkTimer = null;
      }
    };
    const ensureThinkTimer = () => {
      if (thinkStartedAt !== null) return;
      thinkStartedAt = performance.now();
      assistantMsg.thinkingActive = true;
      stopThinkTimer();
      streamCtx.thinkTimer = setInterval(() => {
        if (!assistantMsg.thinkingActive) return;
        assistantMsg.thinkMs = performance.now() - thinkStartedAt;
        updateThinkingLabels(session.id, assistantMsg);
      }, 100);
    };
    const finishThinking = () => {
      if (thinkStartedAt !== null && assistantMsg.thinkingActive) {
        assistantMsg.thinkMs = performance.now() - thinkStartedAt;
        assistantMsg.thinkingActive = false;
        stopThinkTimer();
        if (assistantMsg.thinkExpanded === undefined) assistantMsg.thinkExpanded = false;
      }
    };

    try {
      const resp = await apiFetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildPayload(history)),
        signal: streamCtx.abortController.signal,
      });

      if (!resp.ok) {
        if (window.AilaExtras && typeof window.AilaExtras.buildErrorFromResponse === 'function') {
          throw await window.AilaExtras.buildErrorFromResponse(resp, 'chat');
        }
        let msg = 'HTTP ' + resp.status;
        try {
          const errJson = await resp.json();
          if (errJson && errJson.error && errJson.error.message) msg = errJson.error.message;
        } catch { /* ignore */ }
        throw new Error(msg);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';
      let streamDone = false;

      const processSseLines = (lines) => {
        let batchDirty = false;
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (data === '[DONE]') { streamDone = true; break; }
          let chunk;
          try { chunk = JSON.parse(data); } catch { continue; }
          if (chunk.error) {
            const sseErr = new Error(chunk.error.message || 'Inference failed');
            sseErr.apiCode = chunk.error.code || '';
            sseErr.rawMessage = chunk.error.message || 'Inference failed';
            sseErr.errorContext = 'chat';
            throw sseErr;
          }
          if (chunk.usage) { assistantMsg.usage = chunk.usage; batchDirty = true; }
          const choice = chunk.choices && chunk.choices[0];
          if (!choice || !choice.delta) continue;
          const delta = choice.delta;
          if (firstTokenAt === null && (delta.reasoning_content || delta.content)) {
            firstTokenAt = performance.now();
            assistantMsg.firstTokenAtPerf = firstTokenAt;
          }
          if (delta.reasoning_content) {
            assistantMsg.streamPhase = 'thinking';
            ensureThinkTimer();
            assistantMsg.reasoning += delta.reasoning_content;
            batchDirty = true;
          }
          if (delta.content) {
            const prevLen = assistantMsg.content.length;
            assistantMsg.content += delta.content;
            if (!assistantMsg.reasoning) {
              const { phase, openedAndClosedInChunk } = advanceThinkState(assistantMsg, prevLen);
              if (phase === 'open') {
                assistantMsg.streamPhase = 'thinking';
                ensureThinkTimer();
              } else {
                if (openedAndClosedInChunk) ensureThinkTimer();
                assistantMsg.streamPhase = 'answering';
                finishThinking();
              }
            } else {
              assistantMsg.streamPhase = 'answering';
              finishThinking();
            }
            batchDirty = true;
          }
        }
        if (batchDirty) {
          scheduleLiveAssistantDom(session.id, streamCtx);
        }
      };

      while (!streamDone) {
        const { value, done } = await reader.read();
        if (done) {
          buffer += decoder.decode();
          if (buffer) {
            const trailingLines = buffer.split(/\r?\n/);
            buffer = '';
            processSseLines(trailingLines);
          }
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() || '';
        processSseLines(lines);
      }
    } catch (err) {
      if (err && err.name === 'AbortError') {
        assistantMsg.stopped = true;
      } else if (window.AilaExtras && typeof window.AilaExtras.errorToInfo === 'function') {
        const errInfo = window.AilaExtras.errorToInfo(err, 'chat');
        assistantMsg.errorInfo = errInfo;
        assistantMsg.error = window.AilaExtras.formatFriendlyError(errInfo).summary;
      } else {
        assistantMsg.error = (err && err.message) ? err.message : 'Request failed';
      }
    } finally {
      finishThinking();
      stopThinkTimer();
      if (streamCtx.liveTimer) {
        clearInterval(streamCtx.liveTimer);
        streamCtx.liveTimer = null;
      }
      if (streamCtx.rafId) {
        if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(streamCtx.rafId);
        else clearTimeout(streamCtx.rafId);
        streamCtx.rafId = 0;
      }
      const finishedAt = performance.now();
      assistantMsg.genMs = Math.max(1, finishedAt - startedAt);
      assistantMsg.decodeMs = (firstTokenAt !== null)
        ? Math.max(1, finishedAt - firstTokenAt)
        : assistantMsg.genMs;
      delete assistantMsg.startedAtPerf;
      delete assistantMsg.firstTokenAtPerf;
      delete assistantMsg.streamStartAt;
      delete assistantMsg.streamPhase;
      delete assistantMsg._thinkState;
      state.activeStreams.delete(session.id);
      session.updatedAt = Date.now();
      saveSessions();
      if (state.viewMode === 'single' && session.id === state.activeId) {
        renderSingleMessages(true);
      } else if (state.viewMode === 'grid') {
        renderConcurrentPaneBySession(session.id, { preserveScroll: true });
      }
      renderSessions();
      renderComposerState();
      updateModelUi();
      if (shouldPollHealth()) {
        refreshHealth();
      } else {
        scheduleHealthPoll();
      }
      if (window.AilaMonitor && typeof window.AilaMonitor.onStreamingChange === 'function') {
        window.AilaMonitor.onStreamingChange();
      }
    }
  }

  async function sendToSession(session, rawText, images) {
    const imgs = Array.isArray(images) ? images.filter(Boolean) : [];
    let text = String(rawText || '').trim();
    if (!text && imgs.length) text = t('vlImageFallbackPrompt');
    if ((!text && !imgs.length) || !session || isSessionStreaming(session.id)) return;
    if (!checkVisionImageLimit(session.messages, imgs.length)) return;
    if (isDefaultTitle(session.title) && session.messages.length === 0) {
      session.title = text.replace(/\s+/g, ' ').slice(0, 36) + (text.length > 36 ? '...' : '');
    }
    const userMsg = { id: uid(), role: 'user', content: text };
    if (imgs.length) userMsg.images = imgs;
    session.messages.push(userMsg);
    saveSessions();
    await streamAssistantResponse(session);
  }

  async function sendMessage(overrideText) {
    if (isMediaOnlyMode()) return;
    const session = ensureSession();
    if (isSessionStreaming(session.id)) return;
    const text = (overrideText !== undefined ? overrideText : $('prompt-input').value).trim();
    const allowPendingImages = overrideText === undefined &&
      ((state.modalities && state.modalities.vision) || (state.editIndex !== null && state.pendingImages.length > 0));
    const attached = allowPendingImages
      ? state.pendingImages.map((item) => item.dataUrl)
      : [];
    if (!text && !attached.length) return;
    if (!checkVisionImageLimit(session.messages, attached.length, state.editIndex)) return;

    if (state.editIndex !== null) {
      revokeTtsForMessages(session.messages.slice(state.editIndex));
      session.messages = session.messages.slice(0, state.editIndex);
      state.editIndex = null;
    }
    if (overrideText === undefined) {
      $('prompt-input').value = '';
      autoResizeInput();
      if (state.pendingImages.length) {
        state.pendingImages = [];
        renderPendingImages();
      }
    }
    await sendToSession(session, text, attached);
  }

  async function broadcastToGrid() {
    const text = $('broadcast-input').value.trim();
    if (!text) return;
    ensurePaneSessions();
    $('broadcast-input').value = '';
    const jobs = [];
    for (let i = 0; i < state.gridCount; i++) {
      const s = getSessionById(state.paneSessionIds[i]);
      if (s && !isSessionStreaming(s.id)) {
        jobs.push(sendToSession(s, text));
      }
    }
    await Promise.all(jobs);
  }

  async function regenerateAt(session, idx) {
    if (!session || !Array.isArray(session.messages) || isSessionStreaming(session.id)) return;
    const targetIdx = Number(idx);
    if (!Number.isInteger(targetIdx) || targetIdx < 0 || targetIdx >= session.messages.length) return;
    if (session.messages[targetIdx].role !== 'assistant') return;
    if (!checkVisionImageLimit(session.messages, 0, targetIdx)) return;
    revokeTtsForMessages(session.messages.slice(targetIdx));
    session.messages = session.messages.slice(0, targetIdx);
    if (!session.messages.length) return;
    if (state.viewMode === 'single' && state.activeId === session.id) {
      resetSingleEditState();
    }
    for (const [pIdx, pSid] of state.paneSessionIds.entries()) {
      if (pSid === session.id) clearPaneEditState(pIdx);
    }
    saveSessions();
    await streamAssistantResponse(session);
  }

  function formatBytes(bytes) {
    const n = Number(bytes);
    if (!Number.isFinite(n) || n <= 0) return '0 B';
    const units = ['B', 'KiB', 'MiB', 'GiB'];
    let u = 0;
    let v = n;
    while (v >= 1024 && u < units.length - 1) { v /= 1024; u++; }
    return (u === 0 ? v : v.toFixed(2)) + ' ' + units[u];
  }

  function kvRow(k, v) {
    return '<div class="kv-row"><span>' + esc(k) + '</span><span>' + esc(String(v)) + '</span></div>';
  }

  function renderHealthModal(h) {
    if (!h) {
      $('health-body').innerHTML = '<p class="muted">' + esc(t('healthUnreachable')) + '</p>';
      return;
    }
    const pc = h.prefix_cache || {};
    const mem = h.memory || {};
    const rm = h.runtime_memory || null;
    const cnt = h.counters || {};
    const tr = h.transport || {};
    const conn = h.connections || {};
    const ipc = h.ipc || {};

    let html = '<div class="health-grid">';
    html += '<div class="health-card"><h3>' + esc(t('cardModel')) + '</h3>' +
      kvRow(t('lblStatus'), translateStatus(h.status)) +
      kvRow(t('lblModel'), h.model) +
      kvRow(t('lblBackend'), h.backend) +
      kvRow(t('lblKvType'), h.kv_type || state.server.kvType) +
      kvRow(t('lblListenAddr'), (h.host || state.server.host) + ':' + (h.port ?? state.server.port)) +
      kvRow(t('lblContextTokens'), h.context_tokens) +
      kvRow(t('lblMaxNewTokens'), h.max_new_tokens) +
      kvRow(t('lblPrefillChunk'), h.prefill_chunk_size ?? state.server.prefillChunkSize) +
      kvRow(t('lblDefaultTemp'), h.default_temperature ?? state.server.defaultTemperature) +
      kvRow(t('lblMaxSessions'), h.max_sessions ?? state.server.maxSessions) +
      kvRow(t('lblDecodeBatch'), h.max_decode_batch_size) +
      kvRow(t('lblActiveRequests'), h.active_requests_total ?? h.active_requests) +
      kvRow(t('lblRestartPending'), h.restart_pending ? t('yes') : t('no')) + '</div>';

    html += '<div class="health-card"><h3>' + esc(t('cardPrefix')) + '</h3>' +
      kvRow(t('lblEnabled'), pc.enabled ? t('yes') : t('no')) +
      kvRow(t('lblHits'), pc.hits ?? 0) +
      kvRow(t('lblReusedTokens'), pc.reused_tokens ?? 0) +
      kvRow(t('lblIdleSessions'), pc.idle_sessions ?? 0) + '</div>';

    html += '<div class="health-card"><h3>' + esc(t('cardMemory')) + '</h3>' +
      kvRow(t('lblModelResident'), formatBytes(mem.model_resident_device_bytes_at_load)) +
      kvRow(t('lblSessionDevResv'), formatBytes(mem.session_device_reservation_bytes)) +
      kvRow(t('lblSessionHostResv'), formatBytes(mem.session_host_reservation_bytes)) +
      kvRow(t('lblMaxDeviceBytes'), mem.max_device_bytes ? formatBytes(mem.max_device_bytes) : t('unlimited')) +
      kvRow(t('lblMemorySampleMs'), (h.memory_sample_ms || 0) > 0 ? (h.memory_sample_ms + ' ms') : t('memorySamplingDisabled'));
    if (rm && rm.memory) {
      html += kvRow(t('lblLiveDevice'), formatBytes(rm.memory.device_bytes)) +
        kvRow(t('lblPeakDevice'), formatBytes(rm.memory.peak_device_bytes));
    } else if (rm) {
      html += kvRow(t('lblRuntimeState'), rm.state || 'n/a');
    }
    html += '</div>';

    if (h.media) {
      const media = h.media || {};
      const modalities = media.modalities || {};
      html += '<div class="health-card"><h3>' + esc(t('cardMedia')) + '</h3>' +
        kvRow(t('lblActiveRequests'), media.active_requests ?? 0) +
        kvRow(t('lblAdmitted'), (media.counters || {}).admitted ?? 0) +
        kvRow(t('lblCompleted'), (media.counters || {}).completed ?? 0) +
        kvRow(t('lblFailed'), (media.counters || {}).failed ?? 0);
      for (const kind of ['tts', 'asr', 'align', 'vision']) {
        const m = modalities[kind] || {};
        const c = m.counters || {};
        html += kvRow(kind.toUpperCase(), t('lblActiveRequests') + ': ' + (m.active_requests ?? 0) +
          ' · ' + t('lblCompleted') + ': ' + (c.completed ?? 0) +
          ' · ' + t('lblFailed') + ': ' + (c.failed ?? 0));
      }
      html += '</div>';
    }

    html += '<div class="health-card"><h3>' + esc(t('cardCounters')) + '</h3>' +
      kvRow(t('lblAdmitted'), cnt.admitted ?? 0) +
      kvRow(t('lblCompleted'), cnt.completed ?? 0) +
      kvRow(t('lblFailed'), cnt.failed ?? 0) +
      kvRow(t('lblCancelled'), cnt.cancelled ?? 0) +
      kvRow(t('lblRejected'), cnt.rejected ?? 0) + '</div>';

    html += '<div class="health-card"><h3>' + esc(t('cardTransport')) + '</h3>' +
      kvRow(t('lblIpcStatus'), ipc.status ?? 'n/a') +
      kvRow(t('lblConnActive'), conn.active ?? 0) +
      kvRow(t('lblConnAccepted'), conn.accepted ?? 0) +
      kvRow(t('lblPeakPending'), formatBytes(tr.peak_pending_bytes ?? 0)) +
      kvRow(t('lblPauseTicks'), tr.pause_ticks ?? 0) +
      kvRow(t('lblMaxBodyBytes'), formatBytes(h.max_body_bytes ?? 0)) +
      kvRow(t('lblMaxOutputBytes'), formatBytes(h.max_output_bytes ?? 0)) +
      kvRow(t('lblRequestTimeoutMs'), (h.request_timeout_ms ?? 0) === 0 ? t('unlimited') : ((h.request_timeout_ms ?? 0) + ' ms')) +
      kvRow(t('lblStreamStallMs'), (h.stream_stall_ms ?? 0) + ' ms') + '</div>';
    html += '</div>';

    const activeDetail = Array.isArray(h.active_requests_detail) ? h.active_requests_detail : [];
    html += '<h3 class="muted" style="margin:2px 0 0;">' + esc(t('activeRequestsTitle')) + '</h3>';
    html += '<div class="req-table-wrap"><table class="req-table"><thead><tr>' +
      '<th>' + esc(t('colReqId')) + '</th><th>' + esc(t('colStatus')) + '</th><th class="num">' + esc(t('colCachedPrompt')) +
      '</th><th class="num">' + esc(t('colPeakPending')) + '</th><th class="num">' + esc(t('colPauses')) + '</th>' +
      '</tr></thead><tbody>';
    if (!activeDetail.length) {
      html += '<tr><td colspan="5" class="muted">' + esc(t('noActiveRequests')) + '</td></tr>';
    } else {
      for (const r of activeDetail) {
        html += '<tr><td>' + esc(r.id) + '</td><td>' + esc(translateStatus(r.status)) + '</td><td class="num">' +
          esc(r.cached_prompt_tokens ?? 0) + '</td><td class="num">' + esc(formatBytes(r.peak_pending_bytes ?? 0)) +
          '</td><td class="num">' + esc(r.pause_ticks ?? 0) + '</td></tr>';
      }
    }
    html += '</tbody></table></div>';

    const recent = Array.isArray(h.recent_requests) ? h.recent_requests.slice().reverse() : [];
    html += '<h3 class="muted" style="margin:2px 0 0;">' + esc(t('recentRequestsTitle')) + '</h3>';
    html += '<div class="req-table-wrap"><table class="req-table"><thead><tr>' +
      '<th>' + esc(t('colReqId')) + '</th><th>' + esc(t('colStatus')) + '</th><th class="num">' + esc(t('colGenerated')) +
      '</th><th class="num">' + esc(t('colCachedPrompt')) + '</th><th class="num">' + esc(t('colPeakPending')) + '</th><th class="num">' + esc(t('colPauses')) + '</th>' +
      '</tr></thead><tbody>';
    if (!recent.length) {
      html += '<tr><td colspan="6" class="muted">' + esc(t('noCompletedRequests')) + '</td></tr>';
    } else {
      for (const r of recent) {
        html += '<tr><td>' + esc(r.id) + '</td><td>' + esc(translateStatus(r.status)) + '</td><td class="num">' +
          esc(r.generated_tokens ?? '-') + '</td><td class="num">' + esc(r.cached_prompt_tokens ?? 0) +
          '</td><td class="num">' + esc(formatBytes(r.peak_pending_bytes ?? 0)) + '</td><td class="num">' + esc(r.pause_ticks ?? 0) + '</td></tr>';
      }
    }
    html += '</tbody></table></div>';
    $('health-body').innerHTML = html;
  }

  function activeSessionStats() {
    const session = getActiveSession();
    if (!session || !Array.isArray(session.messages)) return { turns: 0, chars: 0, usedTokens: 0 };
    let turns = 0;
    let chars = 0;
    let usedTokens = 0;
    for (const m of session.messages) {
      if (m.role === 'user') turns++;
      if (m.content) chars += String(m.content).length;
      if (m.reasoning) chars += String(m.reasoning).length;
      if (m.role === 'assistant' && m.usage) {
        const p = Number(m.usage.prompt_tokens) || 0;
        const c = Number(m.usage.completion_tokens) || 0;
        if (p + c > 0) usedTokens = p + c;
      }
    }
    return { turns, chars, usedTokens };
  }

  function readImageFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      if (!file || !String(file.type || '').startsWith('image/')) {
        reject(new Error(t('vlBadImageErr')));
        return;
      }
      const reader = new FileReader();
      reader.onerror = () => reject(new Error(t('vlBadImageErr')));
      reader.onload = () => {
        const rawUrl = String(reader.result || '');
        if (!/^data:image\//i.test(rawUrl)) {
          reject(new Error(t('vlBadImageErr')));
          return;
        }
        const img = new Image();
        img.onerror = () => reject(new Error(t('vlBadImageErr')));
        img.onload = () => {
          const maxSide = 1024;
          let w = img.naturalWidth || img.width;
          let h = img.naturalHeight || img.height;
          if (!w || !h) { reject(new Error(t('vlBadImageErr'))); return; }
          if (w <= maxSide && h <= maxSide && file.size <= 512 * 1024) {
            resolve(rawUrl);
            return;
          }
          if (w > maxSide || h > maxSide) {
            const scale = maxSide / Math.max(w, h);
            w = Math.max(1, Math.round(w * scale));
            h = Math.max(1, Math.round(h * scale));
          }
          try {
            const canvas = document.createElement('canvas');
            canvas.width = w;
            canvas.height = h;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(img, 0, 0, w, h);
            resolve(canvas.toDataURL('image/jpeg', 0.88));
          } catch {
            resolve(rawUrl);
          }
        };
        img.src = rawUrl;
      };
      reader.readAsDataURL(file);
    });
  }

  function renderPendingImages() {
    const strip = $('composer-images');
    if (!strip) return;
    const show = Boolean(
      !isMediaOnlyMode() &&
      state.pendingImages.length &&
      ((state.modalities && state.modalities.vision) || state.editIndex !== null)
    );
    const prev = state.pendingImagesRender;
    if (prev && prev.strip === strip && prev.show === show) {
      if (!show) return;
      if (prev.items.length === state.pendingImages.length) {
        let same = true;
        for (let i = 0; i < prev.items.length; i++) {
          const cur = state.pendingImages[i];
          const prevItem = prev.items[i];
          if (
            !cur ||
            prevItem.dataUrl !== cur.dataUrl ||
            prevItem.name !== (cur.name || 'image')
          ) {
            same = false;
            break;
          }
        }
        if (same) return;
      }
    }
    strip.classList.toggle('hidden', !show);
    if (!show) {
      strip.innerHTML = '';
      state.pendingImagesRender = { strip, show: false, items: [] };
      return;
    }
    strip.innerHTML = state.pendingImages.map((item, idx) =>
      '<div class="composer-img-chip">' +
      '<img src="' + esc(item.dataUrl) + '" alt="' + esc(item.name || 'image') + '" />' +
      '<button class="composer-img-remove" type="button" data-img-idx="' + idx + '" aria-label="Remove">&times;</button>' +
      '</div>'
    ).join('');
    state.pendingImagesRender = {
      strip,
      show: true,
      items: state.pendingImages.map((item) => ({
        dataUrl: item.dataUrl,
        name: item.name || 'image',
      })),
    };
  }

  async function addPendingImageFiles(files) {
    if (!state.modalities || !state.modalities.vision || isMediaOnlyMode()) return;
    const list = Array.from(files || []).filter((f) => f && String(f.type || '').startsWith('image/'));
    if (!list.length) return;
    const limit = getMaxVisionImages();
    const activeSession = getActiveSession();
    const historyCount = activeSession ? countHistoryImages(activeSession.messages, state.editIndex) : 0;
    let added = 0;
    for (const file of list) {
      if (historyCount + state.pendingImages.length >= limit) {
        showToast(t('vlMaxImagesErr', { limit, history: historyCount }), 'warn', 4000);
        break;
      }
      try {
        const dataUrl = await readImageFileAsDataUrl(file);
        state.pendingImages.push({ dataUrl, name: file.name || 'image' });
        added++;
      } catch {
        showToast(t('vlBadImageErr'), 'err');
      }
    }
    if (added > 0) {
      renderPendingImages();
      showToast(t('vlImageAdded', { count: added }), 'ok', 1800);
    }
  }

  function updateComposerVisionUi() {
    const mediaOnly = isMediaOnlyMode();
    const hasVision = Boolean(state.modalities && state.modalities.vision && !mediaOnly);
    const badge = $('vision-badge');
    if (badge) badge.classList.toggle('hidden', !hasVision);
    const btn = $('attach-img-btn');
    if (btn) {
      btn.classList.toggle('hidden', !hasVision);
      btn.disabled = !hasVision;
    }
    renderPendingImages();
  }

  function cancelChatMicRecording() {
    if (state.micBusy && !state.micRecording && !state.micStarting) return;
    const hasActiveRecorder = Boolean(
      state.micRecorder &&
      typeof state.micRecorder.isRecording === 'function' &&
      state.micRecorder.isRecording()
    );
    if (!state.micRecording && !state.micStarting && !hasActiveRecorder) return;
    const recorder = state.micRecorder;
    state.micRecorder = null;
    state.micRecording = false;
    state.micStarting = false;
    if (recorder && typeof recorder.cancel === 'function') {
      recorder.cancel();
    }
    updateComposerMicUi();
  }

  function updateComposerMicUi() {
    const mediaOnly = isMediaOnlyMode();
    const show = Boolean(state.modalities && state.modalities.asr);
    if ((!show || mediaOnly) && (state.micRecording || state.micStarting)) {
      cancelChatMicRecording();
      return;
    }
    const btn = $('mic-btn');
    if (!btn) return;
    btn.classList.toggle('hidden', !show);
    btn.disabled = Boolean(state.micBusy || state.micStarting) || mediaOnly;
    btn.classList.toggle('is-recording', Boolean(state.micRecording));
    btn.title = t(state.micRecording ? 'micStopTitle' : 'micBtnTitle');
    const lbl = $('mic-btn-label');
    if (lbl) {
      if (state.micBusy) {
        lbl.textContent = t('micTranscribing');
        lbl.classList.remove('hidden');
      } else if (state.micRecording) {
        lbl.classList.remove('hidden');
      } else {
        lbl.textContent = '';
        lbl.classList.add('hidden');
      }
    }
  }

  function updateEmptyStateModalities() {
    const box = $('empty-media-only-box');
    const starterGrid = $('empty-starter-grid');
    const actions = $('empty-media-only-actions');
    const unloadedEl = $('empty-media-only-unloaded');
    if (!box || !starterGrid || !actions) return;
    const mods = state.modalities || {};
    const mediaOnly = isMediaOnlyMode();
    box.classList.toggle('hidden', !mediaOnly);
    starterGrid.classList.toggle('hidden', mediaOnly);
    if (mediaOnly && window.AilaExtras && typeof window.AilaExtras.renderMediaOnlyCardsHtml === 'function') {
      const rendered = window.AilaExtras.renderMediaOnlyCardsHtml(mods);
      actions.innerHTML = rendered.cardsHtml;
      if (unloadedEl) {
        unloadedEl.textContent = rendered.unloadedText || '';
        unloadedEl.classList.toggle('hidden', !rendered.unloadedText);
      }
    } else if (unloadedEl) {
      unloadedEl.textContent = '';
      unloadedEl.classList.add('hidden');
    }

    const promptEl = $('prompt-input');
    const sendBtn = $('send-btn');
    if (promptEl) promptEl.disabled = mediaOnly;
    if (sendBtn) sendBtn.disabled = mediaOnly;

    const viewBtn = $('view-mode-btn');
    const paramsToggle = $('params-toggle');
    if (viewBtn) viewBtn.classList.toggle('hidden', mediaOnly);
    if (paramsToggle) paramsToggle.classList.toggle('hidden', mediaOnly);
    if (mediaOnly) {
      setDrawerOpen('params', false, { restoreFocus: true });
      if (state.viewMode === 'grid') {
        state.viewMode = 'single';
        renderViewToggle();
        renderSingleMessages();
      }
    }
  }

  function updateHealthPillDisplay() {
    const pill = $('health-pill');
    const textEl = $('health-pill-text');
    const shortEl = $('health-pill-short');
    const h = state.lastHealth;
    const tel = state.lastTelemetry;
    pill.classList.remove('ok', 'err', 'is-generating', 'is-reading', 'is-queued');

    let healthState = 'initializing';
    let fullText = '';
    let shortText = '';

    if (state.server.status === 'auth_required') {
      pill.classList.add('err');
      healthState = 'err';
      fullText = t('healthAuthRequired');
      shortText = t('monPillShortAuth');
    } else if (!state.healthReachable || !h) {
      if (state.lastHealth === null && state.server.status === 'connecting') {
        healthState = 'initializing';
        fullText = t('healthConnecting');
        shortText = t('monPillShortInit');
      } else {
        pill.classList.add('err');
        healthState = 'err';
        fullText = t('healthOffline');
        shortText = t('monPillShortOffline');
      }
    } else if (h.status === 'initializing' || h.initializing === true) {
      healthState = 'initializing';
      fullText = translateStatus('initializing');
      shortText = t('monPillShortInit');
    } else if (h.status !== 'ok') {
      pill.classList.add('err');
      healthState = 'err';
      fullText = translateStatus(h.status);
      shortText = t('monPillShortError');
    } else {
      const monitorActive = state.workspace === 'monitor';
      let pillModelState = null;
      let pillQueued = 0;
      let pillDecodeTps = 0;
      if (monitorActive && tel && tel.state) {
        pillModelState = String(tel.state.model_state || 'idle').toLowerCase();
        pillQueued = Number(tel.state.queued_requests) || 0;
        pillDecodeTps = Number((tel.speed || {}).decode_tok_per_s || 0);
      } else if (typeof h.model_state === 'string' && h.model_state) {
        pillModelState = h.model_state.toLowerCase();
        pillQueued = Number(h.queued_requests) || 0;
        pillDecodeTps = Number(h.decode_tok_per_s || 0);
      }
      if (pillModelState !== null) {
        if (pillModelState === 'generating') {
          pill.classList.add('ok', 'is-generating');
          healthState = 'generating';
          fullText = pillDecodeTps > 0
            ? t('monPillGeneratingFmt', { tps: pillDecodeTps.toFixed(1) })
            : t('monStateGenerating');
          shortText = t('monPillShortGenerating');
        } else if (pillModelState === 'reading') {
          pill.classList.add('is-reading');
          healthState = 'reading';
          fullText = t('monPillReading');
          shortText = t('monPillShortReading');
        } else if (pillModelState === 'queued') {
          pill.classList.add('is-queued');
          healthState = 'queued';
          const queuedCount = pillQueued || 1;
          fullText = t('monPillQueuedFmt', { n: queuedCount });
          shortText = t('monPillShortQueuedFmt', { n: queuedCount });
        } else if (pillModelState === 'error') {
          pill.classList.add('err');
          healthState = 'err';
          fullText = t('monPillError');
          shortText = t('monPillShortError');
        } else {
          pill.classList.add('ok');
          healthState = 'ok';
          fullText = t('monPillReadyIdle');
          shortText = t('monPillShortReady');
        }
      } else {
        const ok = h.status === 'ok';
        pill.classList.toggle('ok', ok);
        pill.classList.toggle('err', !ok);
        healthState = ok ? 'ok' : 'err';
        if (h.active_requests > 0) {
          fullText = t('healthActiveFmt', {
            status: translateStatus(h.status),
            active: h.active_requests ?? 0,
            max: state.server.maxSessions,
          });
          shortText = t('monPillShortActiveFmt', { active: h.active_requests ?? 0 });
        } else {
          fullText = t('monPillReadyIdle');
          shortText = t('monPillShortReady');
        }
      }
    }

    textEl.textContent = fullText;
    if (shortEl) {
      shortEl.textContent = shortText;
    }
    pill.dataset.healthState = healthState;

    const pending = Boolean(state.server.restartPending);
    $('health-restart-tag').classList.toggle('hidden', !pending);
    $('config-restart-dot').classList.toggle('hidden', !pending);

    const statusSummary = pending
      ? fullText + ' · ' + t('restartPendingBadge')
      : fullText;
    const combinedLabel = statusSummary + ' — ' + t('navMonitorTitle');
    pill.setAttribute('title', combinedLabel);
    pill.setAttribute('aria-label', combinedLabel);
  }

  function updateModelUi() {
    const mediaOnly = isMediaOnlyMode();
    const loadedMods = ['asr', 'align', 'tts', 'yolo'].filter((m) => Boolean(state.modalities && state.modalities[m])).map((m) => m.toUpperCase());
    $('model-badge').textContent = mediaOnly
      ? (loadedMods.length ? loadedMods.join('+') : 'media-only')
      : state.server.modelId;
    const stats = activeSessionStats();
    const liveStatus = state.healthReachable
      ? translateStatus(state.server.status)
      : (state.server.status === 'connecting' ? t('healthConnecting') : t('status_offline'));
    $('context-hint').textContent = mediaOnly
      ? t('mediaOnlyContextHint', { mods: loadedMods.join(', ') || '-', status: liveStatus })
      : t('contextHintFmt', {
          model: state.server.modelId,
          backend: state.server.backend,
          kv: state.server.kvType,
          used: stats.usedTokens,
          ctx: state.server.contextLength,
          userGen: state.settings.maxTokens > 0
            ? (state.settings.maxTokens + '/' + state.server.maxCompletionTokens)
            : (t('maxTokensAuto') + ' (' + state.server.maxCompletionTokens + ')'),
          serverGen: state.server.maxCompletionTokens,
          active: state.server.activeRequests ?? 0,
          sessions: state.server.maxSessions,
          batch: state.server.maxDecodeBatchSize,
          cache: t(state.server.reuseSessions ? 'cacheOn' : 'cacheOff'),
          turns: stats.turns,
          chars: stats.chars,
          status: liveStatus,
          pending: state.server.restartPending ? t('pendingRestartSuffix') : '',
        });
    $('empty-model-meta').textContent = mediaOnly
      ? t('mediaOnlyMetaHint', { mods: loadedMods.join(', ') || '-' })
      : t('emptyMetaFmt', {
          model: state.server.modelId,
          backend: state.server.backend,
          kv: state.server.kvType,
          ctx: state.server.contextLength,
          sessions: state.server.maxSessions,
          batch: state.server.maxDecodeBatchSize,
        });
    updateEmptyStateModalities();
    updateComposerVisionUi();
    updateComposerMicUi();
    updateSendModeUi();
    const concInfo = $('concurrent-server-info');
    if (concInfo) {
      concInfo.textContent = t('concurrentInfoFmt', {
        sessions: state.server.maxSessions,
        batch: state.server.maxDecodeBatchSize,
      });
    }
    syncSettingsInputs();
    updateHealthPillDisplay();
    const apiModal = $('api-modal');
    if (apiModal && !apiModal.classList.contains('hidden')) {
      renderApiModal();
    }
  }

  function renderInitOverlay(h) {
    const overlay = $('init-overlay');
    if (!overlay) return;
    if (state.initUi.restarting) {
      $('init-overlay-title').textContent = t('restartingTitle');
      const badge = $('init-stage-badge');
      badge.className = 'badge badge-warn';
      badge.textContent = t('configRestarting');
      $('init-waiting-hint').textContent = t('restartingDetailFmt', { url: state.initUi.targetUrl || getApiBaseUrl() });
      $('init-detail-text').textContent = '';
      $('init-modality-pills').innerHTML = '';
      return;
    }
    if (!h) return;
    $('init-overlay-title').textContent = t('initOverlayTitle');
    const stage = h.init_stage || 'starting';
    const stageKey = 'initStage_' + stage;
    const stageLabel = t(stageKey) === stageKey ? stage : t(stageKey);
    const badge = $('init-stage-badge');
    badge.className = 'badge ' + (stage === 'failed' ? 'badge-err' : stage === 'ready' ? 'badge-ok' : 'badge-warn');
    badge.textContent = stageLabel;
    $('init-waiting-hint').textContent = t('initWaitingHint');
    $('init-detail-text').textContent = h.init_detail ? String(h.init_detail) : '';

    const planned = h.planned_modalities || {};
    const readyMods = h.modalities || {};
    const modOrder = ['llm', 'asr', 'align', 'tts', 'yolo'];
    const pillsHtml = modOrder
      .filter((m) => planned[m])
      .map((m) => {
        const isDone = Boolean(readyMods[m]);
        const isLoading = !isDone && stage === ('loading_' + m);
        const cls = isDone ? 'badge-ok' : isLoading ? 'badge-warn' : '';
        const stLabel = t(isDone ? 'initModReady' : isLoading ? 'initModLoading' : 'initModPending');
        return '<span class="badge ' + cls + '">' + esc(m.toUpperCase()) + ': ' + esc(stLabel) + '</span>';
      })
      .join('');
    $('init-modality-pills').innerHTML = pillsHtml;
  }

  function clearInitLogPollTimer() {
    if (state.initUi.logTimer) {
      clearTimeout(state.initUi.logTimer);
      state.initUi.logTimer = null;
    }
  }

  function abortInitLogPoll() {
    if (state.initUi.logAbortController) {
      try {
        state.initUi.logAbortController.abort();
      } catch { /* ignore abort errors */ }
      state.initUi.logAbortController = null;
    }
    state.initUi.logInFlight = false;
  }

  function resetInitLogState() {
    state.initUi.logLatestSeq = 0;
    state.initUi.logEntries = [];
    state.initUi.logHasRendered = false;
  }

  function shouldPollInitLogs() {
    return Boolean(state.initUi.active && !state.initUi.restarting && !document.hidden);
  }

  function scheduleInitLogPoll() {
    clearInitLogPollTimer();
    if (!shouldPollInitLogs() || state.initUi.logInFlight) return;
    state.initUi.logTimer = setTimeout(() => {
      state.initUi.logTimer = null;
      if (!shouldPollInitLogs()) return;
      pollInitLogs();
    }, 800);
  }

  async function pollInitLogs() {
    const box = $('init-logs-box');
    if (!box || !shouldPollInitLogs() || state.initUi.logInFlight) return;
    state.initUi.logInFlight = true;
    clearInitLogPollTimer();
    const requestToken = (state.initUi.logRequestSeq || 0) + 1;
    state.initUi.logRequestSeq = requestToken;
    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    state.initUi.logAbortController = controller;
    try {
      const since = Number(state.initUi.logLatestSeq) || 0;
      const fetchInit = { skipAuthPrompt: true };
      if (controller) fetchInit.signal = controller.signal;
      const resp = await apiFetch('/api/logs?since=' + encodeURIComponent(String(since)) + '&limit=25', fetchInit);
      if (state.initUi.logRequestSeq !== requestToken || !shouldPollInitLogs()) return;
      if (!resp.ok) return;
      const data = await resp.json();
      if (state.initUi.logRequestSeq !== requestToken || !shouldPollInitLogs()) return;
      if (!Array.isArray(state.initUi.logEntries)) state.initUi.logEntries = [];
      let seqReset = false;
      if (typeof data.latest_seq === 'number') {
        if (data.latest_seq < since) {
          state.initUi.logEntries = [];
          seqReset = true;
        }
        state.initUi.logLatestSeq = data.latest_seq;
      }
      const newEntries = Array.isArray(data.entries) ? data.entries : [];
      if (newEntries.length > 0) {
        for (const entry of newEntries) {
          state.initUi.logEntries.push(entry);
        }
        if (state.initUi.logEntries.length > 25) {
          state.initUi.logEntries.splice(0, state.initUi.logEntries.length - 25);
        }
      }
      if (
        (!state.initUi.logHasRendered || seqReset || newEntries.length > 0) &&
        window.AilaExtras &&
        typeof window.AilaExtras.renderLogLinesHtml === 'function'
      ) {
        box.innerHTML = state.initUi.logEntries.length
          ? window.AilaExtras.renderLogLinesHtml(state.initUi.logEntries)
          : '<div class="muted" style="padding:8px;">' + esc(t('logsEmpty')) + '</div>';
        box.scrollTop = box.scrollHeight;
        state.initUi.logHasRendered = true;
      }
    } catch { /* ignore transient or aborted poll errors */ }
    finally {
      if (state.initUi.logRequestSeq === requestToken) {
        state.initUi.logAbortController = null;
        state.initUi.logInFlight = false;
        scheduleInitLogPoll();
      }
    }
  }

  function handleInitLogVisibilityChange() {
    if (document.hidden) {
      clearInitLogPollTimer();
      abortInitLogPoll();
    } else if (state.initUi.active && !state.initUi.restarting) {
      pollInitLogs();
    }
  }

  function showInitOverlay(show, opts = {}) {
    const overlay = $('init-overlay');
    if (!overlay) return;
    const wasActive = Boolean(state.initUi.active);
    const wasRestarting = Boolean(state.initUi.restarting);
    const nextActive = Boolean(show);
    const nextRestarting = Boolean(opts.restarting);
    state.initUi.active = nextActive;
    state.initUi.restarting = nextRestarting;
    if (opts.targetUrl !== undefined) state.initUi.targetUrl = opts.targetUrl;
    overlay.classList.toggle('hidden', !nextActive);
    clearInitLogPollTimer();
    if (!nextActive || nextRestarting) {
      abortInitLogPoll();
      resetInitLogState();
    }
    if (nextActive) {
      renderInitOverlay(state.lastHealth);
      if (!nextRestarting) {
        const isFreshSession = !wasActive || wasRestarting;
        if (isFreshSession) {
          abortInitLogPoll();
          resetInitLogState();
        }
        if (!document.hidden) {
          pollInitLogs();
        }
      }
    }
  }

  function applyHealthSnapshot(data, ok) {
    const prevTts = Boolean(state.modalities.tts);
    const prevAsr = Boolean(state.modalities.asr);
    const prevLlm = Boolean(state.modalities.llm);
    state.lastHealth = data;
    state.healthReachable = Boolean(ok || data);
    if (data) {
      state.server.status = data.status || 'ok';
      if (data.model) state.server.modelId = data.model;
      if (data.backend) state.server.backend = data.backend;
      if (data.kv_type) state.server.kvType = data.kv_type;
      if (data.host) state.server.host = data.host;
      if (data.port) state.server.port = Number(data.port) || state.server.port;
      if (data.context_tokens) state.server.contextLength = Number(data.context_tokens) || state.server.contextLength;
      if (data.max_new_tokens) state.server.maxCompletionTokens = Number(data.max_new_tokens) || state.server.maxCompletionTokens;
      if (data.prefill_chunk_size) state.server.prefillChunkSize = Number(data.prefill_chunk_size) || state.server.prefillChunkSize;
      if (data.default_temperature !== undefined) state.server.defaultTemperature = Number(data.default_temperature);
      if (data.max_sessions) state.server.maxSessions = Number(data.max_sessions) || state.server.maxSessions;
      if (data.max_decode_batch_size) state.server.maxDecodeBatchSize = Number(data.max_decode_batch_size) || 1;
      if (data.prefix_cache && data.prefix_cache.enabled !== undefined) {
        state.server.reuseSessions = Boolean(data.prefix_cache.enabled);
      }
      if (data.modalities) {
        state.modalities = {
          llm: Boolean(data.modalities.llm),
          vision: Boolean(data.modalities.vision),
          asr: Boolean(data.modalities.asr),
          align: Boolean(data.modalities.align),
          tts: Boolean(data.modalities.tts),
          yolo: Boolean(data.modalities.yolo),
        };
      }
      state.server.activeRequests = Number(data.active_requests_total ?? data.active_requests) || 0;
      state.server.restartPending = Boolean(data.restart_pending);
      state.server.authRequired = Boolean(data.auth_required);
      if (data.reasoning_effort_supported !== undefined) {
        state.server.reasoningEffortSupported = Boolean(data.reasoning_effort_supported);
      }
      if (Array.isArray(data.reasoning_effort_levels)) {
        state.server.reasoningEffortLevels = data.reasoning_effort_levels.map(String);
      }
      if (typeof data.default_reasoning_effort === 'string') {
        state.server.defaultReasoningEffort = data.default_reasoning_effort;
      }
      if (data.dflash2 && data.dflash2.enabled !== undefined) {
        state.server.dflash2Enabled = Boolean(data.dflash2.enabled);
        state.server.dflash2BlockSize = Number(data.dflash2.block_size) || 0;
      }
      if (typeof data.model_state === 'string') {
        state.server.modelState = data.model_state;
      }
      if (data.queued_requests !== undefined) {
        state.server.queuedRequests = Number(data.queued_requests) || 0;
      }
      if (data.decode_tok_per_s !== undefined) {
        state.server.decodeTokPerS = Number(data.decode_tok_per_s) || 0;
      }
      syncReasoningEffortControl();
      syncDflash2TemperatureHint();
      updateAuthUi();
      if (window.AilaExtras) window.AilaExtras.onHealthUpdate(data);
      if (!state.initUi.restarting) {
        const isInit = data.status === 'initializing' || data.initializing === true;
        if (isInit) {
          if (!state.initUi.active) showInitOverlay(true);
          else renderInitOverlay(data);
        } else if (state.initUi.active) {
          showInitOverlay(false);
          loadModelInfo(true);
          loadServerConfig(false, true);
        }
      }
      if (
        state.server.authRequired &&
        !state.apiKey &&
        !state.authPromptDismissed &&
        !state.initUi.active &&
        !state.initUi.restarting &&
        $('auth-modal') &&
        $('auth-modal').classList.contains('hidden')
      ) {
        openAuthModal(true, { reason: 'required' });
      }
      if (prevTts !== state.modalities.tts || prevAsr !== state.modalities.asr || prevLlm !== state.modalities.llm) {
        if (state.viewMode === 'single') renderSingleMessages(true);
        else renderConcurrentGrid();
      }
      if (!state.autoOpenedMediaOnly && !state.initUi.active && !state.initUi.restarting && isMediaOnlyMode()) {
        state.autoOpenedMediaOnly = true;
        const firstTab = ['asr', 'align', 'tts', 'yolo'].find((m) => Boolean(state.modalities[m]));
        if (firstTab && window.AilaExtras && typeof window.AilaExtras.openMediaTab === 'function') {
          window.AilaExtras.openMediaTab(firstTab);
        }
      }
    }
  }

  function clearHealthPollTimer() {
    if (state.healthTimer) {
      clearTimeout(state.healthTimer);
      state.healthTimer = null;
    }
  }

  function shouldPollHealth() {
    if (state.initUi.restarting) return false;
    if (document.hidden) return false;
    if (state.workspace === 'monitor') {
      const modalEl = $('health-modal');
      const modalOpen = Boolean(modalEl && !modalEl.classList.contains('hidden'));
      const telemetryFallback = Boolean(
        window.AilaMonitor &&
        typeof window.AilaMonitor.isFallback === 'function' &&
        window.AilaMonitor.isFallback()
      );
      if (!modalOpen && !state.initUi.active && !telemetryFallback) {
        return false;
      }
    }
    return true;
  }

  function getHealthPollIntervalMs() {
    const modalEl = $('health-modal');
    const modalOpen = Boolean(modalEl && !modalEl.classList.contains('hidden'));
    const streaming = anyStreaming();
    const initializing = state.initUi.active;
    return initializing ? 500 : (modalOpen || streaming) ? 1000 : 4000;
  }

  async function refreshHealth() {
    if (state.healthInFlight) return;
    state.healthInFlight = true;
    clearHealthPollTimer();
    try {
      const resp = await apiFetch('/health', { skipAuthPrompt: true });
      if (resp.status === 401) {
        state.healthReachable = true;
        state.server.authRequired = true;
        let isInit = false;
        try {
          const zResp = await fetch('/healthz', { cache: 'no-store' });
          const zData = await zResp.json().catch(() => null);
          if (zData && (zData.initializing === true || zData.status === 'initializing')) {
            isInit = true;
            state.server.status = 'initializing';
            state.lastHealth = zData;
            if (!state.initUi.restarting && !state.initUi.active) showInitOverlay(true);
            else if (state.initUi.active) renderInitOverlay(zData);
          }
        } catch { /* ignore /healthz probe errors */ }
        if (!isInit) {
          if (state.initUi.active && !state.initUi.restarting) showInitOverlay(false);
          state.server.status = 'auth_required';
          updateAuthUi();
          if (
            !state.authPromptDismissed &&
            !state.initUi.restarting &&
            $('auth-modal') &&
            $('auth-modal').classList.contains('hidden')
          ) {
            openAuthModal(true, { reason: state.apiKey ? 'unauthorized' : 'required' });
          }
        }
        updateModelUi();
        return;
      }
      const data = await resp.json();
      applyHealthSnapshot(data, resp.ok && data.status === 'ok');
      updateModelUi();
      if (!$('health-modal').classList.contains('hidden')) {
        $('health-updated-at').textContent = t('healthUpdatedFmt', { time: new Date().toLocaleTimeString() });
        renderHealthModal(data);
      }
    } catch {
      state.healthReachable = false;
      state.lastHealth = null;
      state.server.status = 'offline';
      updateModelUi();
      if (!$('health-modal').classList.contains('hidden')) renderHealthModal(null);
    } finally {
      state.healthInFlight = false;
      scheduleHealthPoll();
    }
  }

  function scheduleHealthPoll() {
    clearHealthPollTimer();
    if (!shouldPollHealth() || state.healthInFlight) return;
    const intervalMs = getHealthPollIntervalMs();
    state.healthTimer = setTimeout(() => {
      state.healthTimer = null;
      if (!shouldPollHealth()) return;
      refreshHealth();
    }, intervalMs);
  }

  async function loadModelInfo(skipAuthPrompt = false) {
    try {
      const resp = await apiFetch('/v1/models', { skipAuthPrompt });
      if (!resp.ok) return;
      const data = await resp.json();
      const list = data && Array.isArray(data.data) ? data.data : [];
      state.server.models = list;
      const primary = list.find((m) => m && m.modality === 'llm') || list[0] || null;
      if (primary) {
        if (primary.id) state.server.modelId = primary.id;
        if (primary.backend) state.server.backend = primary.backend;
        if (primary.context_length) {
          state.server.contextLength = Number(primary.context_length) || state.server.contextLength;
        }
        if (primary.max_completion_tokens) {
          state.server.maxCompletionTokens = Number(primary.max_completion_tokens) || state.server.maxCompletionTokens;
        }
        if (primary.modality === 'llm' && primary.vision !== undefined) {
          state.modalities.vision = Boolean(primary.vision);
        }
        if (primary.reasoning_effort_supported !== undefined) {
          state.server.reasoningEffortSupported = Boolean(primary.reasoning_effort_supported);
        }
        if (Array.isArray(primary.reasoning_effort_levels)) {
          state.server.reasoningEffortLevels = primary.reasoning_effort_levels.map(String);
        }
        if (typeof primary.default_reasoning_effort === 'string') {
          state.server.defaultReasoningEffort = primary.default_reasoning_effort;
        }
        syncReasoningEffortControl();
      }
    } catch { /* fallback defaults */ }
    updateModelUi();
  }

  function openHealthModal(open) {
    const modal = $('health-modal');
    modal.classList.toggle('hidden', !open);
    if (open) refreshHealth();
    scheduleHealthPoll();
  }

  function applyConfigSnapshot(cfg) {
    if (!cfg || !cfg.active) return;
    state.configData = cfg;
    const imm = cfg.active.immediate || {};
    const rr = cfg.active.restart_required || {};
    const hasHealth = Boolean(state.lastHealth);
    if (imm.model_id) state.server.modelId = imm.model_id;
    if (cfg.limits && cfg.limits.effective_max_new_tokens) {
      state.server.maxCompletionTokens = Number(cfg.limits.effective_max_new_tokens) || state.server.maxCompletionTokens;
    } else if (imm.max_new_tokens) {
      state.server.maxCompletionTokens = Number(imm.max_new_tokens) || state.server.maxCompletionTokens;
    }
    if (imm.default_temperature !== undefined) state.server.defaultTemperature = Number(imm.default_temperature);
    if (!hasHealth) {
      if (rr.backend && rr.backend !== 'auto') state.server.backend = rr.backend;
      if (rr.context) state.server.contextLength = Number(rr.context) || state.server.contextLength;
      if (rr.sessions) state.server.maxSessions = Number(rr.sessions) || state.server.maxSessions;
      if (rr.decode_batch_size) state.server.maxDecodeBatchSize = Number(rr.decode_batch_size) || 1;
      if (rr.reuse_sessions !== undefined) state.server.reuseSessions = Boolean(rr.reuse_sessions);
      if (rr.prefill_chunk_size) state.server.prefillChunkSize = Number(rr.prefill_chunk_size) || state.server.prefillChunkSize;
    }
    if (cfg.limits && cfg.limits.max_new_tokens_ceiling) {
      state.server.maxNewTokensCeiling = Number(cfg.limits.max_new_tokens_ceiling) || state.server.maxNewTokensCeiling;
    }
    if (cfg.limits && cfg.limits.max_vision_images) {
      state.server.maxVisionImages = Number(cfg.limits.max_vision_images) || state.server.maxVisionImages;
    }
    state.server.restartPending = Boolean(cfg.restart_pending);
    updateModelUi();
  }

  function showConfigBanner(kind, message) {
    const banner = $('config-banner');
    if (!message) {
      banner.className = 'config-banner hidden';
      banner.innerHTML = '';
      return;
    }
    banner.className = 'config-banner ' + kind;
    if (
      kind === 'err' &&
      typeof message === 'object' &&
      window.AilaExtras &&
      typeof window.AilaExtras.renderFriendlyErrorHtml === 'function'
    ) {
      banner.innerHTML = window.AilaExtras.renderFriendlyErrorHtml(message);
    } else {
      banner.textContent = String(message);
    }
  }

  function cfgInputField(section, key, type, labelKey, hintText, activeVal, savedVal, attrs = {}) {
    const isDiff = savedVal !== activeVal;
    const isRestart = section === 'restart_required';
    const isPending = isDiff && isRestart;
    const id = 'cfg-' + section + '-' + key;
    let control = '';
    if (type === 'bool') {
      control = '<label class="config-check-row"><span>' + esc(t(labelKey)) + '</span>' +
        '<input id="' + id + '" data-section="' + section + '" data-key="' + key + '" data-type="bool" type="checkbox"' +
        (savedVal ? ' checked' : '') + '></label>';
    } else if (type === 'select') {
      const opts = (attrs.options || []).map((opt) =>
        '<option value="' + esc(opt) + '"' + (String(savedVal) === opt ? ' selected' : '') + '>' + esc(opt) + '</option>'
      ).join('');
      control = '<select id="' + id + '" data-section="' + section + '" data-key="' + key + '" data-type="text">' + opts + '</select>';
    } else {
      const attrParts = [];
      if (attrs.min !== undefined) attrParts.push('min="' + attrs.min + '"');
      if (attrs.max !== undefined) attrParts.push('max="' + attrs.max + '"');
      if (attrs.step !== undefined) attrParts.push('step="' + attrs.step + '"');
      control = '<input id="' + id + '" data-section="' + section + '" data-key="' + key + '" data-type="' + type + '" type="' +
        (type === 'int' || type === 'float' ? 'number' : 'text') + '" value="' + esc(String(savedVal ?? '')) + '" ' + attrParts.join(' ') + '>';
    }

    const diffTag = isPending
      ? '<span class="config-pending-tag">' + esc(t('cfgPendingTag')) + '</span>'
      : (isDiff ? '<span class="badge">' + esc(t('cfgImmediateDiffTag')) + '</span>' : '');
    return '<div class="config-field' + (isPending ? ' is-pending' : '') + '">' +
      '<div class="config-field-head"><span>' + esc(t(labelKey)) + '</span>' +
      diffTag +
      '</div>' +
      control +
      '<div class="config-field-hint">' + esc(hintText) +
      (isDiff ? ' · <strong>' + esc(t('cfgActiveValFmt', { val: String(activeVal) })) + '</strong>' : '') +
      '</div></div>';
  }

  function captureConfigFormDraft() {
    const bodyEl = $('config-form-body');
    if (!bodyEl) return null;
    const fields = [];
    const inputs = typeof bodyEl.querySelectorAll === 'function'
      ? bodyEl.querySelectorAll('[data-section][data-key]')
      : [];
    for (const input of inputs) {
      const section = input.dataset && input.dataset.section;
      const key = input.dataset && input.dataset.key;
      if (!section || !key) continue;
      const kind = (input.dataset && input.dataset.type) || input.type || 'text';
      fields.push({
        id: input.id || ('cfg-' + section + '-' + key),
        section,
        key,
        kind,
        checked: kind === 'bool' ? Boolean(input.checked) : undefined,
        value: kind === 'bool' ? undefined : input.value,
      });
    }
    const apiKeyInput = $('cfg-restart_required-api_key');
    const apiKey = apiKeyInput ? {
      value: apiKeyInput.value || '',
      clear: (apiKeyInput.dataset && apiKeyInput.dataset.clear) || '0',
    } : null;
    const customKeyEl = $('env-custom-key-input');
    const customValEl = $('env-custom-val-input');
    const customEnv = {
      key: customKeyEl ? customKeyEl.value : '',
      val: customValEl ? customValEl.value : '',
    };
    return { fields, apiKey, customEnv };
  }

  function restoreConfigFormDraft(draft) {
    if (!draft) return;
    const bodyEl = $('config-form-body');
    if (!bodyEl) return;
    for (const item of (draft.fields || [])) {
      const el = $(item.id) || (typeof bodyEl.querySelector === 'function'
        ? bodyEl.querySelector('[data-section="' + item.section + '"][data-key="' + item.key + '"]')
        : null);
      if (!el) continue;
      if (item.kind === 'bool') {
        el.checked = Boolean(item.checked);
      } else if (item.value !== undefined) {
        el.value = item.value;
      }
    }
    if (draft.apiKey) {
      const apiKeyInput = $('cfg-restart_required-api_key');
      if (apiKeyInput) {
        apiKeyInput.value = draft.apiKey.value || '';
        if (!apiKeyInput.dataset) apiKeyInput.dataset = {};
        apiKeyInput.dataset.clear = draft.apiKey.clear === '1' ? '1' : '0';
        const statusBadge = $('cfg-api-key-status');
        if (statusBadge) {
          if (draft.apiKey.clear === '1') {
            statusBadge.className = 'badge badge-warn';
            statusBadge.textContent = t('cfgApiKeyWillClear');
          } else if ((draft.apiKey.value || '').length > 0) {
            statusBadge.className = 'badge badge-warn';
            statusBadge.textContent = t('cfgPendingTag');
          }
        }
      }
    }
    if (draft.customEnv) {
      const customKeyEl = $('env-custom-key-input');
      const customValEl = $('env-custom-val-input');
      if (customKeyEl) customKeyEl.value = draft.customEnv.key || '';
      if (customValEl) customValEl.value = draft.customEnv.val || '';
    }
  }

  function renderConfigModal() {
    const cfg = state.configData;
    if (!cfg) return;
    const actImm = (cfg.active && cfg.active.immediate) || {};
    const savImm = (cfg.saved && cfg.saved.immediate) || actImm;
    const actRr = (cfg.active && cfg.active.restart_required) || {};
    const savRr = (cfg.saved && cfg.saved.restart_required) || actRr;
    const ceiling = (cfg.limits && cfg.limits.max_new_tokens_ceiling) || state.server.maxNewTokensCeiling || 1024;
    const bodyBytesCeiling = (cfg.limits && cfg.limits.max_body_bytes_ceiling) || 33554432;
    const outputBytesCeiling = (cfg.limits && cfg.limits.max_output_bytes_ceiling) || 67108864;
    const minStreamStallMs = (cfg.limits && cfg.limits.min_stream_stall_ms) || 100;
    const maxStreamStallMs = (cfg.limits && cfg.limits.max_stream_stall_ms) || 300000;
    const minStreamBufferBytes = (cfg.limits && cfg.limits.min_stream_buffer_bytes) || 32768;
    const maxStreamBufferBytes = (cfg.limits && cfg.limits.max_stream_buffer_bytes) || 16777216;

    $('config-path-line').textContent = t('configPathFmt', {
      path: cfg.config_path || '',
      loaded: t(cfg.persistent_loaded ? 'configLoadedYes' : 'configLoadedNo'),
    });
    $('config-restart-badge').classList.toggle('hidden', !cfg.restart_pending);

    let html = '<section class="config-section">' +
      '<div class="config-section-head"><div><h3>' + esc(t('cfgImmediateTitle')) + '</h3>' +
      '<div class="muted">' + esc(t('cfgImmediateDesc')) + '</div></div>' +
      '<span class="badge badge-ok">' + esc(t('cfgImmediateBadge')) + '</span></div>' +
      '<div class="config-grid">' +
      cfgInputField('immediate', 'model_id', 'text', 'cfgModelId', t('cfgModelIdHint'), actImm.model_id, savImm.model_id) +
      cfgInputField('immediate', 'log_level', 'select', 'cfgLogLevel', t('cfgLogLevelHint'), actImm.log_level || 'info', savImm.log_level || 'info', { options: ['verbose', 'debug', 'info', 'warning', 'error'] }) +
      cfgInputField('immediate', 'default_temperature', 'float', 'cfgDefaultTemp', t('cfgDefaultTempHint'), actImm.default_temperature, savImm.default_temperature, { min: 0, max: 2, step: 0.05 }) +
      cfgInputField('immediate', 'max_new_tokens', 'int', 'cfgMaxNewTokens', t('cfgMaxNewTokensHint', { ceiling }), actImm.max_new_tokens, savImm.max_new_tokens, { min: 0, max: ceiling, step: 1 }) +
      cfgInputField('immediate', 'max_body_bytes', 'int', 'cfgMaxBodyBytes', t('cfgMaxBodyBytesHint'), actImm.max_body_bytes, savImm.max_body_bytes, { min: 0, max: bodyBytesCeiling, step: 1024 }) +
      cfgInputField('immediate', 'max_output_bytes', 'int', 'cfgMaxOutputBytes', t('cfgMaxOutputBytesHint'), actImm.max_output_bytes, savImm.max_output_bytes, { min: 0, max: outputBytesCeiling, step: 1024 }) +
      cfgInputField('immediate', 'request_timeout_ms', 'int', 'cfgRequestTimeoutMs', t('cfgRequestTimeoutMsHint'), actImm.request_timeout_ms, savImm.request_timeout_ms, { min: 0, max: 86400000, step: 1000 }) +
      cfgInputField('immediate', 'stream_stall_ms', 'int', 'cfgStreamStallMs', t('cfgStreamStallMsHint'), actImm.stream_stall_ms, savImm.stream_stall_ms, { min: minStreamStallMs, max: maxStreamStallMs, step: 100 }) +
      cfgInputField('immediate', 'stream_buffer_bytes', 'int', 'cfgStreamBufferBytes', t('cfgStreamBufferBytesHint'), actImm.stream_buffer_bytes, savImm.stream_buffer_bytes, { min: minStreamBufferBytes, max: maxStreamBufferBytes, step: 1024 }) +
      '</div></section>';

    html += '<section class="config-section">' +
      '<div class="config-section-head"><div><h3>' + esc(t('cfgRestartTitle')) + '</h3>' +
      '<div class="muted">' + esc(t('cfgRestartDesc')) + '</div></div>' +
      '<span class="badge badge-warn">' + esc(t('cfgRestartBadge')) + '</span></div>' +
      '<div class="config-grid">' +
      cfgInputField('restart_required', 'model', 'text', 'cfgModelDir', t('cfgModelDirHint'), actRr.model, savRr.model) +
      cfgInputField('restart_required', 'backend', 'select', 'cfgBackend', t('cfgBackendHint'), actRr.backend, savRr.backend, { options: getBackendSelectOptions(cfg, actRr.backend, savRr.backend) }) +
      cfgInputField('restart_required', 'kv_type', 'select', 'cfgKvType', t('cfgKvTypeHint'), actRr.kv_type, savRr.kv_type, { options: ['auto', 'bf16', 'int8'] }) +
      cfgInputField('restart_required', 'llm_device_selector', 'text', 'cfgLlmDeviceSelector', t('cfgLlmDeviceSelectorHint'), actRr.llm_device_selector || '', savRr.llm_device_selector || '') +
      cfgInputField('restart_required', 'media_device_selector', 'text', 'cfgMediaDeviceSelector', t('cfgMediaDeviceSelectorHint'), actRr.media_device_selector || '', savRr.media_device_selector || '') +
      cfgInputField('restart_required', 'host', 'text', 'cfgHost', t('cfgHostHint'), actRr.host, savRr.host) +
      cfgInputField('restart_required', 'port', 'int', 'cfgPort', t('cfgPortHint'), actRr.port, savRr.port, { min: 1, max: 65535, step: 1 }) +
      cfgInputField('restart_required', 'cors_origin', 'text', 'cfgCorsOrigin', t('cfgCorsOriginHint'), actRr.cors_origin ?? 'none', savRr.cors_origin ?? 'none') +
      (() => {
        const actConf = Boolean(actRr.api_key_configured);
        const savConf = Boolean(savRr.api_key_configured);
        const pending = savConf !== actConf;
        const badgeCls = savConf ? 'badge-ok' : '';
        const badgeLbl = t(savConf ? 'cfgApiKeyConfigured' : 'cfgApiKeyUnset');
        const ph = t(savConf ? 'cfgApiKeyKeepPlaceholder' : 'cfgApiKeyNewPlaceholder');
        return '<div class="config-field' + (pending ? ' is-pending' : '') + '">' +
          '<div class="config-field-head"><span>' + esc(t('cfgApiKey')) + '</span>' +
          '<div style="display:flex;align-items:center;gap:6px;">' +
          '<span id="cfg-api-key-status" class="badge ' + badgeCls + '">' + esc(badgeLbl) + '</span>' +
          (pending ? '<span class="config-pending-tag">' + esc(t('cfgPendingTag')) + '</span>' : '') +
          '</div></div>' +
          '<div class="cfg-secret-row">' +
          '<input id="cfg-restart_required-api_key" type="password" autocomplete="new-password" data-configured="' + (savConf ? '1' : '0') + '" data-clear="0" placeholder="' + esc(ph) + '">' +
          '<button id="cfg-api-key-clear-btn" class="btn btn-ghost btn-xs" type="button">' + esc(t('cfgApiKeyClearBtn')) + '</button>' +
          '</div>' +
          '<div id="cfg-api-key-hint" class="config-field-hint">' + esc(t('cfgApiKeyHint')) + '</div></div>';
      })() +
      cfgInputField('restart_required', 'enable_webui', 'bool', 'cfgEnableWebUi', t('cfgEnableWebUiHint'), actRr.enable_webui, savRr.enable_webui) +
      cfgInputField('restart_required', 'log_file', 'text', 'cfgLogFile', t('cfgLogFileHint'), actRr.log_file || '', savRr.log_file || '') +
      cfgInputField('restart_required', 'asr_model', 'text', 'cfgAsrModel', t('cfgAsrModelHint'), actRr.asr_model || '', savRr.asr_model || '') +
      cfgInputField('restart_required', 'align_model', 'text', 'cfgAlignModel', t('cfgAlignModelHint'), actRr.align_model || '', savRr.align_model || '') +
      cfgInputField('restart_required', 'tts_model', 'text', 'cfgTtsModel', t('cfgTtsModelHint'), actRr.tts_model || '', savRr.tts_model || '') +
      cfgInputField('restart_required', 'yolo_model', 'text', 'cfgYoloModel', t('cfgYoloModelHint'), actRr.yolo_model || '', savRr.yolo_model || '') +
      cfgInputField('restart_required', 'asr_max_seq', 'int', 'cfgAsrMaxSeq', t('cfgAsrMaxSeqHint'), actRr.asr_max_seq ?? 4096, savRr.asr_max_seq ?? 4096, { min: 32, max: 262144, step: 64 }) +
      cfgInputField('restart_required', 'align_max_seq', 'int', 'cfgAlignMaxSeq', t('cfgAlignMaxSeqHint'), actRr.align_max_seq ?? 4096, savRr.align_max_seq ?? 4096, { min: 32, max: 262144, step: 64 }) +
      cfgInputField('restart_required', 'tts_max_seq', 'int', 'cfgTtsMaxSeq', t('cfgTtsMaxSeqHint'), actRr.tts_max_seq ?? 4096, savRr.tts_max_seq ?? 4096, { min: 32, max: 262144, step: 64 }) +
      cfgInputField('restart_required', 'context', 'int', 'cfgContext', t('cfgContextHint'), actRr.context, savRr.context, { min: 32, max: 1048576, step: 64 }) +
      cfgInputField('restart_required', 'prefill_chunk_size', 'int', 'cfgPrefillChunk', t('cfgPrefillChunkHint'), actRr.prefill_chunk_size, savRr.prefill_chunk_size, { min: 1, max: 8192, step: 64 }) +
      cfgInputField('restart_required', 'sessions', 'int', 'cfgSessions', t('cfgSessionsHint'), actRr.sessions, savRr.sessions, { min: 1, max: 8, step: 1 }) +
      cfgInputField('restart_required', 'decode_batch_size', 'int', 'cfgDecodeBatch', t('cfgDecodeBatchHint'), actRr.decode_batch_size, savRr.decode_batch_size, { min: 1, max: 4, step: 1 }) +
      cfgInputField('restart_required', 'reuse_sessions', 'bool', 'cfgReuseSessions', t('cfgReuseSessionsHint'), actRr.reuse_sessions, savRr.reuse_sessions) +
      cfgInputField('restart_required', 'mtp', 'select', 'cfgMtp', t('cfgMtpHint'), actRr.mtp, savRr.mtp, { options: ['auto', 'on', 'off'] }) +
      cfgInputField('restart_required', 'mtp_max_context', 'int', 'cfgMtpMaxContext', t('cfgMtpMaxContextHint'), actRr.mtp_max_context, savRr.mtp_max_context, { min: 2, max: 1048576, step: 1024 }) +
      cfgInputField('restart_required', 'warmup', 'bool', 'cfgWarmup', t('cfgWarmupHint'), actRr.warmup, savRr.warmup) +
      cfgInputField('restart_required', 'memory_sample_ms', 'int', 'cfgMemorySampleMs', t('cfgMemorySampleMsHint'), actRr.memory_sample_ms, savRr.memory_sample_ms, { min: 0, max: 60000, step: 100 }) +
      cfgInputField('restart_required', 'max_device_bytes', 'int', 'cfgMaxDeviceBytes', t('cfgMaxDeviceBytesHint'), actRr.max_device_bytes, savRr.max_device_bytes, { min: 0, step: 1048576 }) +
      cfgInputField('restart_required', 'max_pinned_host_bytes', 'int', 'cfgMaxPinnedHostBytes', t('cfgMaxPinnedHostBytesHint'), actRr.max_pinned_host_bytes, savRr.max_pinned_host_bytes, { min: 0, step: 1048576 }) +
      cfgInputField('restart_required', 'max_session_host_bytes', 'int', 'cfgMaxSessionHostBytes', t('cfgMaxSessionHostBytesHint'), actRr.max_session_host_bytes, savRr.max_session_host_bytes, { min: 0, step: 1048576 }) +
      '</div></section>';

    if (window.AilaExtras) {
      html += window.AilaExtras.renderConfigExtraHtml(cfg);
    }

    $('config-form-body').innerHTML = html;
  }

  async function loadServerConfig(showErrors = false, skipAuthPrompt = false) {
    try {
      const resp = await apiFetch('/api/config', { skipAuthPrompt });
      if (!resp.ok) {
        if (window.AilaExtras && typeof window.AilaExtras.buildErrorFromResponse === 'function') {
          throw await window.AilaExtras.buildErrorFromResponse(resp, 'config');
        }
        const errData = await resp.json().catch(() => null);
        throw new Error((errData && errData.error && errData.error.message) || ('HTTP ' + resp.status));
      }
      const data = await resp.json();
      applyConfigSnapshot(data);
      if (window.AilaExtras) window.AilaExtras.onConfigLoaded(data);
      if (!$('config-modal').classList.contains('hidden')) {
        renderConfigModal();
      }
      return true;
    } catch (err) {
      if (showErrors) {
        if (window.AilaExtras && typeof window.AilaExtras.errorToInfo === 'function') {
          showConfigBanner('err', window.AilaExtras.errorToInfo(err, 'config'));
        } else {
          showConfigBanner('err', t('configLoadFailed', { err: err.message || String(err) }));
        }
      }
      return false;
    }
  }

  function openConfigModal(open, opts = {}) {
    const modal = $('config-modal');
    modal.classList.toggle('hidden', !open);
    if (open) {
      showConfigBanner(null, '');
      if (!opts || opts.reload !== false) {
        loadServerConfig(true);
      }
    }
  }

  function collectConfigPayload() {
    const bodyEl = $('config-form-body');
    const payload = { immediate: {}, restart_required: {} };
    for (const input of bodyEl.querySelectorAll('[data-section][data-key]')) {
      const section = input.dataset.section;
      const key = input.dataset.key;
      const kind = input.dataset.type;
      if (kind === 'bool') {
        payload[section][key] = Boolean(input.checked);
      } else if (kind === 'int') {
        const raw = input.value.trim();
        if (!/^\d+$/.test(raw)) {
          showConfigBanner('err', t('configValidationErr', { field: key, msg: 'must be a non-negative integer' }));
          return null;
        }
        payload[section][key] = Number(raw);
      } else if (kind === 'float') {
        const num = Number(input.value);
        if (!Number.isFinite(num)) {
          showConfigBanner('err', t('configValidationErr', { field: key, msg: 'must be a finite number' }));
          return null;
        }
        payload[section][key] = num;
      } else {
        payload[section][key] = input.value;
      }
    }
    const apiKeyInput = $('cfg-restart_required-api_key');
    if (apiKeyInput) {
      if (apiKeyInput.value.length > 0) {
        payload.restart_required.api_key = apiKeyInput.value;
      } else if (apiKeyInput.dataset.clear === '1') {
        payload.restart_required.api_key = '';
      }
    }
    if (window.AilaExtras) window.AilaExtras.collectConfigExtra(payload);
    return payload;
  }

  async function saveServerConfig() {
    const payload = collectConfigPayload();
    if (!payload) return;

    const saveBtn = $('config-save-btn');
    saveBtn.disabled = true;
    saveBtn.textContent = t('configSaving');
    try {
      const resp = await apiFetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        if (window.AilaExtras && typeof window.AilaExtras.buildErrorFromResponse === 'function') {
          throw await window.AilaExtras.buildErrorFromResponse(resp, 'config');
        }
        const errData = await resp.json().catch(() => null);
        throw new Error((errData && errData.error && errData.error.message) || ('HTTP ' + resp.status));
      }
      const data = await resp.json();
      applyConfigSnapshot(data);
      if (window.AilaExtras) window.AilaExtras.onConfigLoaded(data);
      renderConfigModal();
      await refreshHealth();
      showConfigBanner(
        data.restart_pending ? 'warn' : 'ok',
        t(data.restart_pending ? 'configSavedRestart' : 'configSavedImmediate')
      );
      showToast(
        t(data.restart_pending ? 'configSavedRestart' : 'configSavedImmediate'),
        data.restart_pending ? 'warn' : 'ok',
        3200
      );
    } catch (err) {
      if (window.AilaExtras && typeof window.AilaExtras.errorToInfo === 'function') {
        showConfigBanner('err', window.AilaExtras.errorToInfo(err, 'config'));
      } else {
        showConfigBanner('err', t('configSaveFailed', { err: err.message || String(err) }));
      }
    } finally {
      saveBtn.disabled = false;
      saveBtn.textContent = t('configSave');
    }
  }

  async function saveAndRestartServer() {
    const payload = collectConfigPayload();
    if (!payload) return;
    if (!window.confirm(t('confirmRestartServer'))) return;

    const saveBtn = $('config-save-btn');
    const restartBtn = $('config-save-restart-btn');
    saveBtn.disabled = true;
    restartBtn.disabled = true;
    restartBtn.textContent = t('configRestarting');
    try {
      const resp = await apiFetch('/api/restart', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        if (window.AilaExtras && typeof window.AilaExtras.buildErrorFromResponse === 'function') {
          throw await window.AilaExtras.buildErrorFromResponse(resp, 'config');
        }
        const errData = await resp.json().catch(() => null);
        throw new Error((errData && errData.error && errData.error.message) || ('HTTP ' + resp.status));
      }
      const data = await resp.json().catch(() => null);
      if (!data || !data.restarting) {
        throw new Error('Invalid restart response');
      }
      const targetPort = Number(data.port) || state.server.port || 8080;
      const targetUrl = window.location.protocol + '//' + window.location.hostname + ':' + targetPort;
      const currentPort = Number(window.location.port || (window.location.protocol === 'https:' ? 443 : 80));
      const sameOrigin = targetPort === currentPort;

      openConfigModal(false);
      showInitOverlay(true, { restarting: true, targetUrl });
      clearHealthPollTimer();

      // Allow old server process time to close sockets and unbind port before polling.
      await new Promise((resolve) => setTimeout(resolve, 900));
      const deadline = Date.now() + 60000;
      while (Date.now() < deadline) {
        try {
          if (sameOrigin) {
            const hResp = await fetch('/healthz', { cache: 'no-store' });
            const hData = await hResp.json().catch(() => null);
            if (hData && (hResp.ok || hData.initializing === true || hData.status === 'initializing' || hData.status === 'ok')) {
              window.location.reload();
              return;
            }
          } else {
            await fetch(targetUrl + '/healthz', { mode: 'no-cors', cache: 'no-store' });
            window.location.href = targetUrl + '/';
            return;
          }
        } catch { /* server not yet bound; keep polling */ }
        await new Promise((resolve) => setTimeout(resolve, 500));
      }
      showInitOverlay(false);
      scheduleHealthPoll();
      openConfigModal(true, { reload: false });
      showConfigBanner('err', t('restartTimeoutErr', { url: targetUrl }));
    } catch (err) {
      if (state.initUi.restarting) {
        showInitOverlay(false);
        scheduleHealthPoll();
        openConfigModal(true, { reload: false });
      }
      if (window.AilaExtras && typeof window.AilaExtras.errorToInfo === 'function') {
        showConfigBanner('err', window.AilaExtras.errorToInfo(err, 'config'));
      } else {
        showConfigBanner('err', t('configSaveFailed', { err: err.message || String(err) }));
      }
    } finally {
      saveBtn.disabled = false;
      restartBtn.disabled = false;
      restartBtn.textContent = t('configSaveRestart');
    }
  }

  function getApiBaseUrl() {
    const origin = (typeof window !== 'undefined' && window.location && window.location.origin) ? window.location.origin : '';
    if (origin && origin !== 'null' && /^https?:\/\//i.test(origin)) {
      return origin.replace(/\/+$/, '');
    }
    const host = (state.server.host === '0.0.0.0' || !state.server.host) ? '127.0.0.1' : state.server.host;
    return 'http://' + host + ':' + (state.server.port || 8080);
  }

  function buildApiExamples(baseUrl) {
    clampSettings();
    const model = state.server.modelId || 'qwen3';
    const sys = (state.settings.systemPrompt || '').trim();
    const messages = [];
    if (sys) messages.push({ role: 'system', content: sys });
    messages.push({ role: 'user', content: 'Explain SYCL subgroup GEMV in 3 bullet points.' });

    const commonBody = {
      model,
      messages,
      temperature: state.settings.temperature,
      top_p: state.settings.topP,
      top_k: state.settings.topK,
      repetition_penalty: state.settings.repetitionPenalty,
      enable_thinking: Boolean(state.settings.enableThinking),
    };
    if (state.settings.maxTokens > 0) {
      commonBody.max_tokens = state.settings.maxTokens;
    }
    if (state.settings.enableThinking && state.settings.maxThinkingTokens > 0) {
      commonBody.max_thinking_tokens = state.settings.maxThinkingTokens;
    }
    if (state.settings.enableThinking && state.server.reasoningEffortSupported && state.settings.reasoningEffort) {
      commonBody.reasoning_effort = state.settings.reasoningEffort;
    }

    const nonStreamJson = JSON.stringify({ ...commonBody, stream: false }, null, 2);
    const streamJson = JSON.stringify({ ...commonBody, stream: true, stream_options: { include_usage: true } }, null, 2);

    const authReq = Boolean(state.server.authRequired);
    const curlAuth = authReq ? '  -H "Authorization: Bearer YOUR_API_KEY" \\\n' : '';

    const curlCode =
      '# 1. Health & telemetry check\n' +
      'curl -s "' + baseUrl + '/health"' + (authReq ? ' \\\n' + curlAuth.trimEnd() : '') + '\n\n' +
      '# 2. Non-streaming chat completion\n' +
      'curl -s "' + baseUrl + '/v1/chat/completions" \\\n' +
      curlAuth +
      '  -H "Content-Type: application/json" \\\n' +
      '  -d \'' + nonStreamJson.replace(/'/g, "'\\''") + '\'\n\n' +
      '# 3. Streaming SSE chat completion\n' +
      'curl -N "' + baseUrl + '/v1/chat/completions" \\\n' +
      curlAuth +
      '  -H "Content-Type: application/json" \\\n' +
      '  -d \'' + streamJson.replace(/'/g, "'\\''") + '\'';

    const pyExtra = {
      enable_thinking: Boolean(state.settings.enableThinking),
      top_k: state.settings.topK,
      repetition_penalty: state.settings.repetitionPenalty,
    };
    if (state.settings.enableThinking && state.settings.maxThinkingTokens > 0) {
      pyExtra.max_thinking_tokens = state.settings.maxThinkingTokens;
    }
    if (state.settings.enableThinking && state.server.reasoningEffortSupported && state.settings.reasoningEffort) {
      pyExtra.reasoning_effort = state.settings.reasoningEffort;
    }

    const pyCode =
      'from openai import OpenAI\n\n' +
      'client = OpenAI(\n' +
      '    base_url=' + JSON.stringify(baseUrl + '/v1') + ',\n' +
      '    api_key=' + JSON.stringify(authReq ? 'YOUR_API_KEY' : 'aila-local') + ',\n' +
      ')\n\n' +
      'stream = client.chat.completions.create(\n' +
      '    model=' + JSON.stringify(model) + ',\n' +
      '    messages=' + JSON.stringify(messages, null, 4).replace(/\n/g, '\n    ') + ',\n' +
      (state.settings.maxTokens > 0 ? ('    max_tokens=' + state.settings.maxTokens + ',\n') : '') +
      '    temperature=' + state.settings.temperature + ',\n' +
      '    top_p=' + state.settings.topP + ',\n' +
      '    stream=True,\n' +
      '    stream_options={"include_usage": True},\n' +
      '    extra_body=' + JSON.stringify(pyExtra, null, 4)
        .replace(/: true\b/g, ': True')
        .replace(/: false\b/g, ': False')
        .replace(/\n/g, '\n    ') + ',\n' +
      ')\n\n' +
      'for chunk in stream:\n' +
      '    if chunk.choices:\n' +
      '        delta = chunk.choices[0].delta\n' +
      '        reasoning = getattr(delta, "reasoning_content", None)\n' +
      '        if reasoning:\n' +
      '            print(reasoning, end="", flush=True)\n' +
      '        if delta.content:\n' +
      '            print(delta.content, end="", flush=True)\n' +
      '    if chunk.usage:\n' +
      '        print("\\nUsage:", chunk.usage)\n';

    const jsHeaders = authReq
      ? '{ "Content-Type": "application/json", "Authorization": "Bearer YOUR_API_KEY" }'
      : '{ "Content-Type": "application/json" }';

    const jsCode =
      'const resp = await fetch(' + JSON.stringify(baseUrl + '/v1/chat/completions') + ', {\n' +
      '  method: "POST",\n' +
      '  headers: ' + jsHeaders + ',\n' +
      '  body: JSON.stringify(' + streamJson.replace(/\n/g, '\n  ') + '),\n' +
      '});\n' +
      'if (!resp.ok) throw new Error(await resp.text());\n\n' +
      'const reader = resp.body.getReader();\n' +
      'const decoder = new TextDecoder("utf-8");\n' +
      'let buffer = "";\n\n' +
      'while (true) {\n' +
      '  const { value, done } = await reader.read();\n' +
      '  if (done) break;\n' +
      '  buffer += decoder.decode(value, { stream: true });\n' +
      '  const lines = buffer.split(/\\r?\\n/);\n' +
      '  buffer = lines.pop() || "";\n' +
      '  for (const raw of lines) {\n' +
      '    const line = raw.trim();\n' +
      '    if (!line.startsWith("data:")) continue;\n' +
      '    const data = line.slice(5).trim();\n' +
      '    if (data === "[DONE]") break;\n' +
      '    const chunk = JSON.parse(data);\n' +
      '    const delta = chunk.choices?.[0]?.delta;\n' +
      '    if (delta?.reasoning_content) process.stdout?.write?.(delta.reasoning_content);\n' +
      '    if (delta?.content) console.log(delta.content);\n' +
      '    if (chunk.usage) console.log("Usage:", chunk.usage);\n' +
      '  }\n' +
      '}\n';

    const mm = window.AilaExtras ? window.AilaExtras.buildMultimodalExamples(baseUrl, authReq) : { curl: '', python: '', js: '' };
    return { curl: curlCode + mm.curl, python: pyCode + mm.python, js: jsCode + mm.js };
  }

  function renderApiModal() {
    const bodyEl = $('api-body');
    if (!bodyEl) return;
    const baseUrl = getApiBaseUrl();
    const openaiBase = baseUrl + '/v1';
    const host = state.server.host || '127.0.0.1';
    const port = state.server.port || 8080;
    const addr = host + ':' + port;
    const lang = (window.AilaI18n && window.AilaI18n.getLang) ? window.AilaI18n.getLang() : 'en';
    const key = JSON.stringify([
      lang,
      state.apiTab,
      baseUrl,
      addr,
      state.server.modelId,
      state.server.contextLength,
      state.server.maxCompletionTokens,
      state.server.authRequired,
      state.settings,
    ]);
    if (bodyEl._apiRenderKey === key) return;
    bodyEl._apiRenderKey = key;

    const isLoopback = host === '127.0.0.1' || host === 'localhost' || host === '::1';
    const examples = buildApiExamples(baseUrl);
    const activeCode = examples[state.apiTab] || examples.curl;
    const activeLangLabel = state.apiTab === 'python' ? 'python' : (state.apiTab === 'js' ? 'javascript' : 'bash');

    let html = '';
    html += '<section class="api-section">' +
      '<div class="api-url-bar">' +
      '<div class="api-url-main">' +
      '<span class="muted">' + esc(t('apiBaseUrlLabel')) + ' · ' + esc(t('apiListenLabel')) + ': <span class="mono">' + esc(addr) + '</span></span>' +
      '<span class="api-url-code" id="api-openai-base-url">' + esc(openaiBase) + '</span>' +
      '</div>' +
      '<button id="api-copy-base-btn" class="btn btn-primary btn-sm" type="button" data-copy-text="' + esc(openaiBase) + '">' + esc(t('apiCopyBaseUrl')) + '</button>' +
      '</div>' +
      '<div class="api-bind-note' + (isLoopback ? '' : ' ok') + '">' +
      esc(isLoopback ? t('apiBindLoopbackNote', { addr, port }) : t('apiBindPublicNote', { addr, port })) +
      '</div>' +
      (state.server.authRequired
        ? '<div class="api-url-bar" style="margin-top:4px;">' +
          '<span style="font-size:12px;">' + esc(t('apiAuthRequiredNote')) + '</span>' +
          '<button id="api-open-auth-btn" class="btn btn-sm" type="button">' + esc(t('apiAuthOpenBtn')) + '</button>' +
          '</div>'
        : '') +
      '</section>';

    html += '<section class="api-section">' +
      '<h3>' + esc(t('apiEndpointsTitle')) + '</h3>' +
      '<div class="api-endpoints">' +
      '<div class="api-ep-row"><span class="api-ep-method">GET</span><span class="api-ep-path">/health</span><span class="muted">' + esc(t('apiEpHealthDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">GET</span><span class="api-ep-path">/healthz</span><span class="muted">' + esc(t('apiEpHealthzDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">GET</span><span class="api-ep-path">/v1/models</span><span class="muted">' + esc(t('apiEpModelsDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">POST</span><span class="api-ep-path">/v1/chat/completions</span><span class="muted">' + esc(t('apiEpChatDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">POST</span><span class="api-ep-path">/v1/completions</span><span class="muted">' + esc(t('apiEpCompletionsDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">POST</span><span class="api-ep-path">/v1/audio/transcriptions</span><span class="muted">' + esc(t('apiEpAsrDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">POST</span><span class="api-ep-path">/v1/audio/alignments</span><span class="muted">' + esc(t('apiEpAlignDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">POST</span><span class="api-ep-path">/v1/audio/speech</span><span class="muted">' + esc(t('apiEpTtsDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">POST</span><span class="api-ep-path">/v1/vision/detections</span><span class="muted">' + esc(t('apiEpYoloDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">GET / POST</span><span class="api-ep-path">/api/config</span><span class="muted">' + esc(t('apiEpConfigDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">GET</span><span class="api-ep-path">/api/telemetry</span><span class="muted">' + esc(t('apiEpTelemetryDesc')) + '</span></div>' +
      '<div class="api-ep-row"><span class="api-ep-method">GET</span><span class="api-ep-path">/api/logs</span><span class="muted">' + esc(t('apiEpLogsDesc')) + '</span></div>' +
      '</div>' +
      '</section>';

    html += '<section class="api-section">' +
      '<h3>' + esc(t('apiExamplesTitle')) + '</h3>' +
      '<div class="api-tabs" role="tablist">' +
      '<button class="btn btn-sm api-tab-btn' + (state.apiTab === 'curl' ? ' btn-active' : '') + '" type="button" data-api-tab="curl">' + esc(t('apiTabCurl')) + '</button>' +
      '<button class="btn btn-sm api-tab-btn' + (state.apiTab === 'python' ? ' btn-active' : '') + '" type="button" data-api-tab="python">' + esc(t('apiTabPython')) + '</button>' +
      '<button class="btn btn-sm api-tab-btn' + (state.apiTab === 'js' ? ' btn-active' : '') + '" type="button" data-api-tab="js">' + esc(t('apiTabJs')) + '</button>' +
      '</div>' +
      '<div class="code-block"><div class="code-header"><span>' + esc(activeLangLabel) +
      '</span><button class="btn btn-ghost btn-xs copy-code-btn" type="button">' + esc(t('copy')) + '</button></div>' +
      '<pre><code>' + window.AilaMarkdown.highlightCode(activeCode) + '</code></pre></div>' +
      '</section>';

    html += '<section class="api-section">' +
      '<h3>' + esc(t('apiCompatTitle')) + '</h3>' +
      '<ul class="api-compat-list">' +
      '<li>' + esc(t('apiCompatThinking')) + '</li>' +
      '<li>' + esc(t('apiCompatSampling')) + '</li>' +
      '<li>' + esc(t('apiCompatLimits', { maxGen: state.server.maxCompletionTokens, ctx: state.server.contextLength })) + '</li>' +
      (state.modalities && state.modalities.vision ? '<li>' + esc(t('apiCompatVision')) + '</li>' : '') +
      '<li>' + esc(t('apiCompatStrict')) + '</li>' +
      '</ul>' +
      '</section>';

    bodyEl.innerHTML = html;
  }

  function openImagePreviewModal(open, opts = {}) {
    const modal = $('image-preview-modal');
    const img = $('image-preview-img');
    if (!modal || !img) return false;
    if (!open) {
      modal.classList.add('hidden');
      if (typeof img.removeAttribute === 'function') img.removeAttribute('src');
      else img.src = '';
      img.alt = '';
      const returnFocus = state.imagePreviewReturnFocus;
      state.imagePreviewReturnFocus = null;
      if (
        returnFocus &&
        returnFocus.isConnected !== false &&
        typeof returnFocus.focus === 'function'
      ) {
        returnFocus.focus();
      }
      return true;
    }
    const src = String(opts.src || '').trim();
    if (!/^data:image\//i.test(src)) return false;
    const fallbackFocus =
      document.activeElement && document.activeElement !== document.body
        ? document.activeElement
        : null;
    state.imagePreviewReturnFocus = opts.triggerEl || fallbackFocus;
    img.src = src;
    img.alt = String(opts.alt || '').trim() || t('imagePreviewAlt');
    modal.classList.remove('hidden');
    const closeBtn = $('image-preview-close-btn');
    if (closeBtn && typeof closeBtn.focus === 'function') {
      closeBtn.focus();
    }
    return true;
  }

  function openImagePreviewFromTarget(target) {
    const btn = target && typeof target.closest === 'function' ? target.closest('.msg-img-btn') : null;
    const thumb =
      (target && typeof target.closest === 'function' ? target.closest('.msg-img-thumb') : null) ||
      (btn && typeof btn.querySelector === 'function' ? btn.querySelector('.msg-img-thumb') : null);
    if (!thumb) return false;
    const src = String(
      (typeof thumb.getAttribute === 'function' ? thumb.getAttribute('src') : '') ||
      thumb.src ||
      ''
    ).trim();
    if (/^data:image\//i.test(src)) {
      const alt = (typeof thumb.getAttribute === 'function' ? thumb.getAttribute('alt') : '') || '';
      openImagePreviewModal(true, { src, alt, triggerEl: btn || thumb });
    }
    return true;
  }

  function canAcceptSingleChatImagePaste() {
    if (!state.modalities || !state.modalities.vision || isMediaOnlyMode()) return false;
    if (state.workspace !== 'chat' || state.viewMode !== 'single') return false;
    if (document.querySelector('.modal:not(.hidden)')) return false;
    return true;
  }

  function openApiModal(open) {
    const modal = $('api-modal');
    modal.classList.toggle('hidden', !open);
    if (open) {
      renderApiModal();
    }
  }

  async function toggleChatMic() {
    if (!window.AilaExtras || typeof window.AilaExtras.createAudioRecorder !== 'function') return;
    if (state.micBusy || state.micStarting) return;
    if (state.micRecorder && state.micRecorder.isRecording()) {
      state.micRecording = false;
      state.micBusy = true;
      updateComposerMicUi();
      try {
        const res = await state.micRecorder.stop();
        if (res && res.file) {
          const fd = new FormData();
          fd.append('file', res.file, res.file.name || 'mic-recording.wav');
          const resp = await apiFetch('/v1/audio/transcriptions', { method: 'POST', body: fd });
          if (!resp.ok) {
            if (window.AilaExtras && typeof window.AilaExtras.buildErrorFromResponse === 'function') {
              throw await window.AilaExtras.buildErrorFromResponse(resp, 'asr');
            }
            const errData = await resp.json().catch(() => null);
            throw new Error((errData && errData.error && errData.error.message) || ('HTTP ' + resp.status));
          }
          const data = await resp.json().catch(() => null);
          const recognized = String((data && data.text) || '').trim();
          if (recognized) {
            const input = $('prompt-input');
            const cur = input.value;
            input.value = cur ? (cur.trimEnd() + ' ' + recognized) : recognized;
            autoResizeInput();
            input.focus();
            showToast(t('toastMicInserted'), 'ok');
          }
        }
      } catch (err) {
        if (window.AilaExtras && typeof window.AilaExtras.formatFriendlyError === 'function') {
          const f = window.AilaExtras.formatFriendlyError(window.AilaExtras.errorToInfo(err, 'asr'));
          showToast(f.summary + (f.hint ? ' — ' + f.hint : ''), 'err', 4500);
        } else {
          window.alert(t('micPermissionErr', { err: err.message || String(err) }));
        }
      } finally {
        state.micBusy = false;
        updateComposerMicUi();
      }
      return;
    }

    const recorder = window.AilaExtras.createAudioRecorder({
      onTick(_ms, clockStr) {
        const lbl = $('mic-btn-label');
        if (lbl && state.micRecording && state.micRecorder === recorder) {
          lbl.textContent = clockStr;
          lbl.classList.remove('hidden');
        }
      },
    });
    state.micRecorder = recorder;
    state.micStarting = true;
    updateComposerMicUi();
    try {
      const started = await recorder.start();
      if (state.micRecorder !== recorder || !started || !recorder.isRecording()) {
        if (recorder.isRecording()) recorder.cancel();
        return;
      }
      state.micRecording = true;
    } catch (err) {
      if (state.micRecorder === recorder) {
        state.micRecorder = null;
        state.micRecording = false;
        window.alert(t('micPermissionErr', { err: err.message || String(err) }));
      }
    } finally {
      if (state.micRecorder === recorder || state.micStarting) {
        state.micStarting = false;
      }
      updateComposerMicUi();
    }
  }

  async function toggleMessageTts(session, idx) {
    const msg = session && session.messages[idx];
    if (!msg || !msg.id) return;
    const existing = state.ttsRuntime.get(msg.id);
    if (existing && existing.loading) return;
    if (existing && existing.url) {
      existing.open = !existing.open;
      existing.error = '';
      if (!existing.open) {
        if (state.viewMode === 'single') {
          if (session.id === state.activeId) {
            const container = $('chat-messages');
            const audio = container && container.querySelector('.msg[data-idx="' + idx + '"] .msg-tts-bar audio');
            if (audio) audio.pause();
          }
        } else {
          const grid = $('concurrent-grid');
          const panes = grid ? grid.querySelectorAll('.concurrent-pane') : [];
          for (const pane of panes) {
            if (pane.dataset.sessionId !== session.id) continue;
            const audio = pane.querySelector('.msg[data-idx="' + idx + '"] .msg-tts-bar audio');
            if (audio) audio.pause();
          }
        }
      }
      updateAssistantDomForSession(session.id, false, idx);
      return;
    }
    const text = cleanTextForTts(msg.content || '');
    if (!text) return;
    const abortController = typeof AbortController === 'function' ? new AbortController() : null;
    const runtimeEntry = {
      url: '',
      loading: true,
      open: true,
      error: '',
      abortController,
    };
    const isTtsRequestLive = () => {
      if (abortController && abortController.signal && abortController.signal.aborted) return false;
      if (state.ttsRuntime.get(msg.id) !== runtimeEntry) return false;
      const liveSession = getSessionById(session.id);
      if (!liveSession || !Array.isArray(liveSession.messages)) return false;
      return liveSession.messages.some((m) => m && m.id === msg.id);
    };
    const cleanupStaleEntry = () => {
      if (state.ttsRuntime.get(msg.id) === runtimeEntry) {
        state.ttsRuntime.delete(msg.id);
      }
    };
    state.ttsRuntime.set(msg.id, runtimeEntry);
    updateAssistantDomForSession(session.id, false, idx);
    try {
      const fetchInit = {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input: text, response_format: 'wav' }),
      };
      if (abortController) {
        fetchInit.signal = abortController.signal;
      }
      const resp = await apiFetch('/v1/audio/speech', fetchInit);
      if (!isTtsRequestLive()) {
        cleanupStaleEntry();
        return;
      }
      if (!resp.ok) {
        if (window.AilaExtras && typeof window.AilaExtras.buildErrorFromResponse === 'function') {
          throw await window.AilaExtras.buildErrorFromResponse(resp, 'tts');
        }
        const errData = await resp.json().catch(() => null);
        throw new Error((errData && errData.error && errData.error.message) || ('HTTP ' + resp.status));
      }
      const blob = await resp.blob();
      if (!isTtsRequestLive()) {
        cleanupStaleEntry();
        return;
      }
      const url = URL.createObjectURL(blob);
      state.ttsRuntime.set(msg.id, { url, loading: false, open: true, error: '', abortController: null });
    } catch (err) {
      if ((err && err.name === 'AbortError') || !isTtsRequestLive()) {
        cleanupStaleEntry();
        return;
      }
      let errText = t('ttsMsgErrorFmt', { err: err.message || String(err) });
      if (window.AilaExtras && typeof window.AilaExtras.formatFriendlyError === 'function') {
        const f = window.AilaExtras.formatFriendlyError(window.AilaExtras.errorToInfo(err, 'tts'));
        errText = f.summary + (f.hint ? ' — ' + f.hint : '');
      }
      state.ttsRuntime.set(msg.id, {
        url: '',
        loading: false,
        open: true,
        error: errText,
        abortController: null,
      });
    }
    updateAssistantDomForSession(session.id, false, idx);
  }

  async function handleMessageClick(e, session) {
    const thinkBtn = e.target.closest('.thinking-toggle');
    if (thinkBtn) {
      const box = thinkBtn.closest('.thinking-box');
      const idx = Number(box.dataset.msgIdx);
      const body = box.querySelector('.thinking-body');
      const hidden = body.classList.toggle('hidden');
      if (session && session.messages[idx]) {
        session.messages[idx].thinkExpanded = !hidden;
        saveSessions();
      }
      thinkBtn.lastElementChild.textContent = t(hidden ? 'show' : 'hide');
      return true;
    }

    const copyCodeBtn = e.target.closest('.copy-code-btn');
    if (copyCodeBtn) {
      const code = copyCodeBtn.closest('.code-block').querySelector('code').textContent;
      const ok = await copyTextToClipboard(code);
      if (ok) {
        copyCodeBtn.textContent = t('copied');
        showToast(t('toastCopiedCode'), 'ok');
        setTimeout(() => { copyCodeBtn.textContent = t('copy'); }, 1200);
      } else {
        showToast(t('toastCopyFailed'), 'err');
      }
      return true;
    }

    const copyMsgBtn = e.target.closest('.copy-msg-btn');
    if (copyMsgBtn) {
      const msg = session && session.messages[Number(copyMsgBtn.dataset.idx)];
      if (msg) {
        const parts = getMessageParts(msg, false);
        const ok = await copyTextToClipboard(parts.content || parts.reasoning || '');
        if (ok) {
          copyMsgBtn.textContent = t('copied');
          showToast(t('toastCopiedMessage'), 'ok');
          setTimeout(() => { copyMsgBtn.textContent = t('copy'); }, 1200);
        } else {
          showToast(t('toastCopyFailed'), 'err');
        }
      }
      return true;
    }

    const ttsMsgBtn = e.target.closest('.tts-msg-btn');
    if (ttsMsgBtn) {
      if (session) await toggleMessageTts(session, Number(ttsMsgBtn.dataset.idx));
      return true;
    }

    const regenBtn = e.target.closest('.regen-btn');
    if (regenBtn) {
      if (session) await regenerateAt(session, Number(regenBtn.dataset.idx));
      return true;
    }

    const forkMsgBtn = e.target.closest('.fork-msg-btn');
    if (forkMsgBtn) {
      if (session) forkSession(session, Number(forkMsgBtn.dataset.idx));
      return true;
    }

    return false;
  }

  function switchLanguage(nextLang) {
    window.AilaI18n.setLang(nextLang);
    updateHealthPillDisplay();
    syncDflash2TemperatureHint();
    updateModelUi();
    renderAll();
    if (!$('health-modal').classList.contains('hidden') && state.lastHealth) {
      renderHealthModal(state.lastHealth);
    }
    if (!$('config-modal').classList.contains('hidden') && state.configData) {
      const configDraft = captureConfigFormDraft();
      renderConfigModal();
      restoreConfigFormDraft(configDraft);
    }
    if (!$('api-modal').classList.contains('hidden')) {
      renderApiModal();
    }
    if (window.AilaExtras) window.AilaExtras.onLangChange();
    if (window.AilaMonitor && typeof window.AilaMonitor.onLangChange === 'function') {
      window.AilaMonitor.onLangChange();
    }
  }

  const narrowDrawerQuery = typeof window.matchMedia === 'function'
    ? window.matchMedia('(max-width: 960px)')
    : null;
  let wasNarrowViewport = false;

  function isNarrowViewport() {
    return narrowDrawerQuery ? narrowDrawerQuery.matches : window.innerWidth <= 960;
  }

  function isMonitorMode() {
    const appEl = $('app');
    return state.workspace === 'monitor' || Boolean(appEl && appEl.classList.contains('is-monitor-mode'));
  }

  function isFocusableVisible(el) {
    if (!el || el.disabled || el.classList.contains('hidden')) return false;
    if (el.closest && el.closest('.hidden, [inert]')) return false;
    if (typeof window.getComputedStyle === 'function') {
      const style = window.getComputedStyle(el);
      if (style && (style.display === 'none' || style.visibility === 'hidden')) return false;
    }
    if (typeof el.getClientRects === 'function' && el.getClientRects().length === 0) {
      return false;
    }
    return true;
  }

  function getDrawerElements(which) {
    if (which === 'params') {
      return { drawer: $('params-drawer'), toggle: $('params-toggle'), other: 'sidebar' };
    }
    return { drawer: $('sidebar'), toggle: $('sidebar-toggle'), other: 'params' };
  }

  function syncDrawerA11y() {
    const pairs = [
      [$('sidebar'), $('sidebar-toggle')],
      [$('params-drawer'), $('params-toggle')],
    ];
    for (const [drawer, toggle] of pairs) {
      if (!drawer) continue;
      const isOpen = !drawer.classList.contains('collapsed');
      drawer.inert = !isOpen;
      if (toggle) {
        toggle.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
      }
    }
  }

  function updateBackdrop() {
    const backdrop = $('backdrop');
    if (!backdrop) return;
    const sidebar = $('sidebar');
    const paramsDrawer = $('params-drawer');
    const hasOpenDrawer = Boolean(
      (sidebar && !sidebar.classList.contains('collapsed')) ||
      (paramsDrawer && !paramsDrawer.classList.contains('collapsed'))
    );
    const showBackdrop = !isMonitorMode() && isNarrowViewport() && hasOpenDrawer;
    backdrop.classList.toggle('hidden', !showBackdrop);
  }

  function restoreDrawerFocus(preferredDrawer) {
    const candidates = preferredDrawer === 'params'
      ? [$('params-toggle'), $('sidebar-toggle'), $('nav-chat-btn')]
      : [$('sidebar-toggle'), $('params-toggle'), $('nav-chat-btn')];
    for (const el of candidates) {
      if (isFocusableVisible(el) && typeof el.focus === 'function') {
        el.focus();
        return el;
      }
    }
    return null;
  }

  function setDrawerOpen(which, open, { restoreFocus = false } = {}) {
    const { drawer, other } = getDrawerElements(which);
    if (!drawer) return;
    if (open) {
      if (isNarrowViewport()) {
        const otherDrawer = getDrawerElements(other).drawer;
        if (otherDrawer && !otherDrawer.classList.contains('collapsed')) {
          otherDrawer.classList.add('collapsed');
        }
      }
      drawer.classList.remove('collapsed');
    } else {
      if (restoreFocus && document.activeElement && drawer.contains(document.activeElement)) {
        restoreDrawerFocus(which);
      }
      drawer.classList.add('collapsed');
    }
    syncDrawerA11y();
    updateBackdrop();
  }

  function collapseAllDrawers({ restoreFocus = true, fallbackToOpenDrawer = false } = {}) {
    const sidebar = $('sidebar');
    const paramsDrawer = $('params-drawer');
    const sidebarOpen = Boolean(sidebar && !sidebar.classList.contains('collapsed'));
    const paramsOpen = Boolean(paramsDrawer && !paramsDrawer.classList.contains('collapsed'));

    if (restoreFocus) {
      const activeEl = document.activeElement;
      if (sidebar && activeEl && sidebar.contains(activeEl)) {
        restoreDrawerFocus('sidebar');
      } else if (paramsDrawer && activeEl && paramsDrawer.contains(activeEl)) {
        restoreDrawerFocus('params');
      } else if (fallbackToOpenDrawer && (sidebarOpen || paramsOpen)) {
        restoreDrawerFocus(sidebarOpen ? 'sidebar' : 'params');
      }
    }

    if (sidebar) sidebar.classList.add('collapsed');
    if (paramsDrawer) paramsDrawer.classList.add('collapsed');
    syncDrawerA11y();
    updateBackdrop();
  }

  function handleDrawerBreakpointChange() {
    const isNarrow = isNarrowViewport();
    if (isNarrow && !wasNarrowViewport) {
      collapseAllDrawers({ restoreFocus: true });
    } else {
      updateBackdrop();
    }
    wasNarrowViewport = isNarrow;
  }

  function bindEvents() {
    $('sidebar-toggle').addEventListener('click', () => {
      const nextOpen = $('sidebar').classList.contains('collapsed');
      setDrawerOpen('sidebar', nextOpen, { restoreFocus: false });
    });
    $('params-toggle').addEventListener('click', () => {
      const nextOpen = $('params-drawer').classList.contains('collapsed');
      setDrawerOpen('params', nextOpen, { restoreFocus: false });
    });
    $('backdrop').addEventListener('click', () => {
      collapseAllDrawers({ restoreFocus: true, fallbackToOpenDrawer: true });
    });

    wasNarrowViewport = isNarrowViewport();
    if (wasNarrowViewport) {
      collapseAllDrawers({ restoreFocus: false });
    } else {
      syncDrawerA11y();
      updateBackdrop();
    }
    if (narrowDrawerQuery) {
      if (typeof narrowDrawerQuery.addEventListener === 'function') {
        narrowDrawerQuery.addEventListener('change', handleDrawerBreakpointChange);
      } else if (typeof narrowDrawerQuery.addListener === 'function') {
        narrowDrawerQuery.addListener(handleDrawerBreakpointChange);
      }
    }

    const closeTopbarMoreMenu = () => {
      const menu = $('topbar-more-menu');
      const btn = $('topbar-more-btn');
      if (menu) menu.classList.remove('is-open');
      if (btn) btn.setAttribute('aria-expanded', 'false');
    };

    if ($('topbar-more-btn')) {
      $('topbar-more-btn').addEventListener('click', (e) => {
        e.stopPropagation();
        const menu = $('topbar-more-menu');
        if (!menu) return;
        const nextOpen = !menu.classList.contains('is-open');
        menu.classList.toggle('is-open', nextOpen);
        $('topbar-more-btn').setAttribute('aria-expanded', nextOpen ? 'true' : 'false');
      });
    }
    if ($('topbar-more-menu')) {
      $('topbar-more-menu').addEventListener('click', (e) => {
        if (e.target.closest('button')) closeTopbarMoreMenu();
      });
    }
    document.addEventListener('click', (e) => {
      const wrap = $('topbar-more-wrap');
      if (wrap && !wrap.contains(e.target)) {
        closeTopbarMoreMenu();
      }
    });
    window.addEventListener('resize', () => {
      closeTopbarMoreMenu();
      handleDrawerBreakpointChange();
    });

    $('theme-btn').addEventListener('click', () => {
      const cur = document.documentElement.getAttribute('data-theme');
      applyTheme(cur === 'dark' ? 'light' : 'dark');
    });

    $('lang-btn').addEventListener('click', () => {
      const next = window.AilaI18n.getLang() === 'zh' ? 'en' : 'zh';
      switchLanguage(next);
    });

    $('view-mode-btn').addEventListener('click', () => {
      state.viewMode = state.viewMode === 'single' ? 'grid' : 'single';
      if (state.viewMode === 'grid') {
        cancelChatMicRecording();
        ensurePaneSessions();
      }
      saveUiState();
      renderAll();
    });

    for (const btn of document.querySelectorAll('.slot-count-btn')) {
      btn.addEventListener('click', () => {
        state.gridCount = Math.min(4, Math.max(2, Number(btn.dataset.slots) || 2));
        ensurePaneSessions();
        saveUiState();
        renderConcurrentGrid();
      });
    }

    $('broadcast-send-btn').addEventListener('click', broadcastToGrid);
    $('broadcast-stop-btn').addEventListener('click', stopAllStreams);
    $('broadcast-input').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.isComposing) {
        e.preventDefault();
        broadcastToGrid();
      }
    });

    const submitPaneInput = (pane, paneIdx, session) => {
      const input = pane.querySelector('.pane-input');
      if (!input || !session || isSessionStreaming(session.id)) return;
      const val = input.value;
      const isEditing = state.paneEditIndex.has(paneIdx);
      const editImages = isEditing ? (state.paneEditImages.get(paneIdx) || []).slice() : [];
      if (!val.trim() && !editImages.length) return;
      if (isEditing) {
        const editIdx = state.paneEditIndex.get(paneIdx);
        if (!checkVisionImageLimit(session.messages, editImages.length, editIdx)) return;
        clearPaneEditState(paneIdx);
        revokeTtsForMessages(session.messages.slice(editIdx));
        session.messages = session.messages.slice(0, editIdx);
        const banner = pane.querySelector('.pane-edit-banner');
        if (banner) banner.classList.add('hidden');
      }
      input.value = '';
      autoResizePaneInput(input);
      sendToSession(session, val, editImages);
    };

    function assignPaneSession(paneIdx, nextSid) {
      if (!Number.isInteger(paneIdx) || paneIdx < 0 || paneIdx >= state.gridCount) return;
      if (!nextSid || !getSessionById(nextSid)) return;
      const prevSid = state.paneSessionIds[paneIdx];
      if (nextSid === prevSid) return;
      let otherIdx = -1;
      for (let i = 0; i < state.gridCount; i++) {
        if (i !== paneIdx && state.paneSessionIds[i] === nextSid) {
          otherIdx = i;
          break;
        }
      }
      clearPaneEditState(paneIdx);
      state.paneSessionIds[paneIdx] = nextSid;
      if (otherIdx !== -1) {
        clearPaneEditState(otherIdx);
        state.paneSessionIds[otherIdx] = prevSid || null;
        if (!prevSid || !getSessionById(prevSid)) ensurePaneSessions();
      }
      saveUiState();
      syncConcurrentPane(paneIdx, { clearInput: true });
      if (otherIdx !== -1) {
        syncConcurrentPane(otherIdx, { clearInput: true });
      }
    }

    function clearConcurrentPaneSession(sid) {
      const session = getSessionById(sid);
      if (!session || isSessionStreaming(sid)) return false;
      revokeTtsForSession(session);
      for (const [pIdx, pSid] of state.paneSessionIds.entries()) {
        if (pSid === sid) clearPaneEditState(pIdx);
      }
      session.messages = [];
      saveSessions();
      renderConcurrentPaneBySession(sid);
      renderSessions();
      updateModelUi();
      return true;
    }

    $('concurrent-grid').addEventListener('change', (e) => {
      const sel = e.target.closest('.pane-select');
      if (!sel) return;
      assignPaneSession(Number(sel.dataset.paneIdx), sel.value);
    });

    $('concurrent-grid').addEventListener('input', (e) => {
      const input = e.target.closest('.pane-input');
      if (input) autoResizePaneInput(input);
    });

    $('concurrent-grid').addEventListener('click', async (e) => {
      if (openImagePreviewFromTarget(e.target)) return;
      const pane = e.target.closest('.concurrent-pane');
      if (!pane) return;
      const paneIdx = Number(pane.dataset.paneIdx);
      const sid = pane.dataset.sessionId;
      const session = getSessionById(sid);
      const editBtn = e.target.closest('.edit-msg-btn');
      if (editBtn) {
        setPaneEditMode(paneIdx, session, Number(editBtn.dataset.idx));
        return;
      }
      if (e.target.closest('.pane-cancel-edit-btn')) {
        cancelPaneEdit(paneIdx);
        return;
      }
      if (e.target.closest('.pane-clear-btn')) {
        clearConcurrentPaneSession(sid);
        return;
      }
      if (e.target.closest('.pane-send-btn')) {
        submitPaneInput(pane, paneIdx, session);
        return;
      }
      if (e.target.closest('.pane-stop-btn')) {
        stopSessionStream(sid);
        return;
      }
      await handleMessageClick(e, session);
    });

    $('concurrent-grid').addEventListener('keydown', (e) => {
      const input = e.target.closest('.pane-input');
      if (!input || !isSendKeyEvent(e)) return;
      e.preventDefault();
      const pane = input.closest('.concurrent-pane');
      if (!pane) return;
      const paneIdx = Number(pane.dataset.paneIdx);
      const session = getSessionById(pane.dataset.sessionId);
      submitPaneInput(pane, paneIdx, session);
    });

    $('new-chat-btn').addEventListener('click', () => {
      if (state.viewMode === 'grid') {
        state.viewMode = 'single';
      }
      createSession(true);
    });

    if ($('export-md-btn')) {
      $('export-md-btn').addEventListener('click', exportActiveSessionMarkdown);
    }
    if ($('export-json-btn')) {
      $('export-json-btn').addEventListener('click', exportAllSessionsJson);
    }
    if ($('import-json-btn') && $('import-json-file')) {
      $('import-json-btn').addEventListener('click', () => $('import-json-file').click());
      $('import-json-file').addEventListener('change', async (e) => {
        const file = e.target.files && e.target.files[0];
        try {
          if (file) await importSessionsFromFile(file);
        } finally {
          e.target.value = '';
        }
      });
    }

    function restoreFocusAfterDelete(source, deletedIndex) {
      const focusNewChat = () => {
        const newChatBtn = $('new-chat-btn');
        if (newChatBtn && !newChatBtn.disabled) newChatBtn.focus();
      };
      if (source === 'sidebar') {
        const list = $('session-list');
        const items = list ? Array.from(list.querySelectorAll('.session-item')) : [];
        if (items.length > 0) {
          const idx = deletedIndex >= 0 ? Math.min(deletedIndex, items.length - 1) : 0;
          const targetBtn = items[idx] && items[idx].querySelector('.delete-session-btn');
          if (targetBtn && !targetBtn.disabled) {
            targetBtn.focus();
            return;
          }
        }
        focusNewChat();
        return;
      }
      if (source === 'topbar') {
        const promptInput = $('prompt-input');
        if (promptInput && !promptInput.disabled && promptInput.getClientRects().length > 0) {
          promptInput.focus();
          return;
        }
        focusNewChat();
      }
    }

    function deleteSessionById(id, options = {}) {
      const targetSession = getSessionById(id);
      if (!targetSession) return;
      const source = options && options.source ? options.source : null;
      let deletedIndex = -1;
      if (source === 'sidebar') {
        const list = $('session-list');
        if (list) {
          deletedIndex = Array.from(list.querySelectorAll('.session-item'))
            .findIndex((el) => el.dataset.id === id);
        }
      }
      const title = isDefaultTitle(targetSession.title) ? t('newChatSessionTitle') : targetSession.title;
      const live = isSessionStreaming(id);
      if (live) {
        if (!window.confirm(t('confirmDeleteStreamingSession', { title }))) return;
        const streamCtx = state.activeStreams.get(id);
        if (streamCtx && streamCtx.abortController) {
          try { streamCtx.abortController.abort(); } catch { /* ignore */ }
        }
        state.activeStreams.delete(id);
      } else if (Array.isArray(targetSession.messages) && targetSession.messages.length > 0) {
        if (!window.confirm(t('confirmDeleteSession', { title }))) return;
      }
      revokeTtsForSession(targetSession);
      const wasActive = state.activeId === id;
      state.sessions = state.sessions.filter((s) => s.id !== id);
      state.paneSessionIds = state.paneSessionIds.map((pid) => (pid === id ? null : pid));
      if (wasActive) {
        resetSingleEditState();
        state.activeId = state.sessions[0] ? state.sessions[0].id : null;
      }
      if (!state.sessions.length) {
        resetSingleEditState();
        clearAllPaneEdits();
        createSession(true);
      } else if (state.viewMode === 'grid') {
        ensurePaneSessions();
        saveSessions();
        saveUiState();
        renderSessions();
        for (const pane of $('concurrent-grid').querySelectorAll('.concurrent-pane')) {
          const pIdx = Number(pane.dataset.paneIdx);
          if (pane.dataset.sessionId !== state.paneSessionIds[pIdx]) {
            clearPaneEditState(pIdx);
            syncConcurrentPane(pIdx, { clearInput: true });
          }
        }
        refreshPaneSelectOptions();
        updateModelUi();
      } else if (wasActive) {
        saveSessions();
        saveUiState();
        renderAll();
      } else {
        saveSessions();
        saveUiState();
        renderSessions();
        updateSingleSessionHeader();
        renderComposerState();
        updateModelUi();
      }
      restoreFocusAfterDelete(source, deletedIndex);
      showToast(t('toastDeletedSession', { title }), 'info');
    }

    const topbarDelBtn = $('delete-current-session-btn');
    if (topbarDelBtn) {
      topbarDelBtn.addEventListener('click', () => {
        const cur = getActiveSession();
        if (cur) deleteSessionById(cur.id, { source: 'topbar' });
      });
    }

    $('clear-sessions-btn').addEventListener('click', () => {
      if (anyStreaming()) return;
      if (!window.confirm(t('confirmClearAllSessions'))) return;
      revokeAllTts();
      resetSingleEditState();
      state.sessions = [];
      state.paneSessionIds = [];
      clearAllPaneEdits();
      createSession(true);
      showToast(t('toastClearedAllSessions'), 'info');
    });

    $('session-search-input').addEventListener('input', (e) => {
      state.searchQuery = e.target.value;
      renderSessions();
    });
    $('session-search-clear').addEventListener('click', () => {
      state.searchQuery = '';
      $('session-search-input').value = '';
      renderSessions();
      $('session-search-input').focus();
    });

    $('session-list').addEventListener('click', (e) => {
      const item = e.target.closest('.session-item');
      if (!item) return;
      const id = item.dataset.id;
      if (e.target.closest('.fork-session-btn')) {
        const s = getSessionById(id);
        if (s) forkSession(s);
        return;
      }
      if (e.target.closest('.delete-session-btn')) {
        deleteSessionById(id, { source: 'sidebar' });
        return;
      }
      if (e.target.closest('.rename-session-btn')) {
        const s = getSessionById(id);
        if (!s) return;
        const name = window.prompt(t('renamePrompt'), s.title);
        if (name !== null && name.trim()) {
          s.title = name.trim().slice(0, 80);
          saveSessions();
          if (state.viewMode === 'grid') {
            renderSessions();
            refreshPaneSelectOptions();
          } else {
            renderSessions();
            updateSingleSessionHeader();
          }
          showToast(t('toastSessionRenamed'), 'ok');
        }
        return;
      }
      if (state.activeId !== id) {
        resetSingleEditState();
      } else {
        state.editIndex = null;
      }
      state.activeId = id;
      if (state.viewMode === 'grid') state.viewMode = 'single';
      saveUiState();
      renderAll();
    });

    $('chat-messages').addEventListener('click', async (e) => {
      if (openImagePreviewFromTarget(e.target)) return;
      const session = getActiveSession();
      if (await handleMessageClick(e, session)) return;
      const editBtn = e.target.closest('.edit-msg-btn');
      if (editBtn) { setEditMode(Number(editBtn.dataset.idx)); }
    });
    if ($('image-preview-close-btn')) {
      $('image-preview-close-btn').addEventListener('click', () => openImagePreviewModal(false));
    }
    if ($('image-preview-modal')) {
      $('image-preview-modal').addEventListener('click', (e) => {
        if (e.target === $('image-preview-modal')) openImagePreviewModal(false);
      });
    }

    if ($('attach-img-btn') && $('chat-img-file')) {
      $('attach-img-btn').addEventListener('click', () => $('chat-img-file').click());
      $('chat-img-file').addEventListener('change', async (e) => {
        try {
          if (e.target.files && e.target.files.length) {
            await addPendingImageFiles(e.target.files);
          }
        } finally {
          e.target.value = '';
        }
      });
    }
    if ($('composer-images')) {
      $('composer-images').addEventListener('click', (e) => {
        const rm = e.target.closest('.composer-img-remove');
        if (!rm) return;
        const idx = Number(rm.dataset.imgIdx);
        if (Number.isInteger(idx) && idx >= 0 && idx < state.pendingImages.length) {
          state.pendingImages.splice(idx, 1);
          renderPendingImages();
        }
      });
    }
    const composerBox = document.querySelector('.composer');
    if (composerBox) {
      composerBox.addEventListener('dragover', (e) => {
        if (!state.modalities || !state.modalities.vision || isMediaOnlyMode()) return;
        e.preventDefault();
        composerBox.classList.add('is-dragover');
      });
      composerBox.addEventListener('dragleave', () => {
        composerBox.classList.remove('is-dragover');
      });
      composerBox.addEventListener('drop', async (e) => {
        composerBox.classList.remove('is-dragover');
        if (!state.modalities || !state.modalities.vision || isMediaOnlyMode()) return;
        const files = e.dataTransfer && e.dataTransfer.files;
        if (files && files.length) {
          e.preventDefault();
          await addPendingImageFiles(files);
        }
      });
    }
    document.addEventListener('paste', async (e) => {
      if (!canAcceptSingleChatImagePaste()) return;
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      const files = [];
      for (const item of items) {
        if (item.kind === 'file' && String(item.type || '').startsWith('image/')) {
          const f = item.getAsFile();
          if (f) files.push(f);
        }
      }
      if (files.length) {
        e.preventDefault();
        await addPendingImageFiles(files);
      }
    });

    $('empty-state').addEventListener('click', (e) => {
      const mediaBtn = e.target.closest('.empty-open-media-btn');
      if (mediaBtn && window.AilaExtras && typeof window.AilaExtras.openMediaTab === 'function') {
        window.AilaExtras.openMediaTab(mediaBtn.dataset.mediaTab);
        return;
      }
      const chip = e.target.closest('.starter-chip');
      if (chip) sendMessage(chip.dataset.prompt);
    });

    if ($('mic-btn')) $('mic-btn').addEventListener('click', toggleChatMic);
    $('send-btn').addEventListener('click', () => sendMessage());
    $('stop-btn').addEventListener('click', () => stopSessionStream(state.activeId));
    $('cancel-edit-btn').addEventListener('click', cancelEdit);

    $('prompt-input').addEventListener('input', autoResizeInput);
    $('prompt-input').addEventListener('keydown', (e) => {
      if (!isSendKeyEvent(e)) return;
      e.preventDefault();
      sendMessage();
    });

    for (const id of ['param-system', 'param-thinking', 'param-reasoning-effort', 'param-thinking-budget', 'param-max-tokens',
      'param-temperature', 'param-top-p', 'param-top-k', 'param-rep-penalty']) {
      if (!$(id)) continue;
      $(id).addEventListener('input', readSettingsFromInputs);
      $(id).addEventListener('change', readSettingsFromInputs);
    }
    if ($('param-send-mode')) {
      $('param-send-mode').addEventListener('change', (e) => {
        state.sendKeyMode = e.target.value === 'ctrl-enter' ? 'ctrl-enter' : 'enter';
        try { localStorage.setItem(STORAGE_SEND_MODE, state.sendKeyMode); } catch { /* ignore */ }
        updateSendModeUi();
      });
    }
    $('reset-params-btn').addEventListener('click', () => {
      const defTemp = Number.isFinite(state.server.defaultTemperature) ? state.server.defaultTemperature : DEFAULT_SETTINGS.temperature;
      state.settings = {
        ...DEFAULT_SETTINGS,
        temperature: defTemp,
        maxTokens: 0,
      };
      syncSettingsInputs();
      saveSettings();
      updateModelUi();
    });

    if ($('nav-chat-btn')) {
      $('nav-chat-btn').addEventListener('click', () => setWorkspace('chat'));
    }
    if ($('nav-monitor-btn')) {
      $('nav-monitor-btn').addEventListener('click', () => setWorkspace('monitor'));
    }

    $('health-pill').addEventListener('click', () => setWorkspace('monitor'));
    $('health-close-btn').addEventListener('click', () => openHealthModal(false));
    $('health-refresh-btn').addEventListener('click', refreshHealth);
    $('health-modal').addEventListener('click', (e) => {
      if (e.target === $('health-modal')) openHealthModal(false);
    });

    $('api-btn').addEventListener('click', () => openApiModal(true));
    $('api-close-btn').addEventListener('click', () => openApiModal(false));
    $('api-modal').addEventListener('click', (e) => {
      if (e.target === $('api-modal')) openApiModal(false);
    });
    $('api-body').addEventListener('click', async (e) => {
      const tabBtn = e.target.closest('.api-tab-btn');
      if (tabBtn) {
        state.apiTab = tabBtn.dataset.apiTab || 'curl';
        renderApiModal();
        return;
      }
      const copyBaseBtn = e.target.closest('#api-copy-base-btn');
      if (copyBaseBtn) {
        const ok = await copyTextToClipboard(copyBaseBtn.dataset.copyText || '');
        if (ok) {
          copyBaseBtn.textContent = t('copied');
          showToast(t('toastCopiedBaseUrl'), 'ok');
          setTimeout(() => { copyBaseBtn.textContent = t('apiCopyBaseUrl'); }, 1200);
        } else {
          showToast(t('toastCopyFailed'), 'err');
        }
        return;
      }
      if (e.target.closest('#api-open-auth-btn')) {
        openAuthModal(true, { reason: state.server.authRequired ? 'required' : 'manual' });
        return;
      }
      const copyCodeBtn = e.target.closest('.copy-code-btn');
      if (copyCodeBtn) {
        const code = copyCodeBtn.closest('.code-block').querySelector('code').textContent;
        const ok = await copyTextToClipboard(code);
        if (ok) {
          copyCodeBtn.textContent = t('copied');
          showToast(t('toastCopiedCode'), 'ok');
          setTimeout(() => { copyCodeBtn.textContent = t('copy'); }, 1200);
        } else {
          showToast(t('toastCopyFailed'), 'err');
        }
      }
    });

    $('config-btn').addEventListener('click', () => openConfigModal(true));
    $('config-close-btn').addEventListener('click', () => openConfigModal(false));
    $('config-reload-btn').addEventListener('click', () => {
      showConfigBanner(null, '');
      loadServerConfig(true);
    });
    $('config-save-btn').addEventListener('click', saveServerConfig);
    if ($('config-save-restart-btn')) $('config-save-restart-btn').addEventListener('click', saveAndRestartServer);
    $('config-modal').addEventListener('click', (e) => {
      if (e.target === $('config-modal')) { openConfigModal(false); return; }
      if (e.target.closest('#cfg-api-key-clear-btn')) {
        const inp = $('cfg-restart_required-api_key');
        if (inp) {
          inp.value = '';
          inp.dataset.clear = '1';
          const statusBadge = $('cfg-api-key-status');
          if (statusBadge) {
            statusBadge.className = 'badge badge-warn';
            statusBadge.textContent = t('cfgApiKeyWillClear');
          }
        }
      }
    });
    $('config-modal').addEventListener('input', (e) => {
      if (e.target && e.target.id === 'cfg-restart_required-api_key' && e.target.value.length > 0) {
        e.target.dataset.clear = '0';
        const statusBadge = $('cfg-api-key-status');
        if (statusBadge) {
          statusBadge.className = 'badge badge-warn';
          statusBadge.textContent = t('cfgPendingTag');
        }
      }
    });

    if ($('auth-btn')) {
      $('auth-btn').addEventListener('click', () => openAuthModal(true, { reason: state.server.authRequired ? 'required' : 'manual' }));
    }
    if ($('auth-close-btn')) {
      $('auth-close-btn').addEventListener('click', () => openAuthModal(false, { dismissed: true }));
    }
    if ($('auth-modal')) {
      $('auth-modal').addEventListener('click', (e) => {
        if (e.target === $('auth-modal')) openAuthModal(false, { dismissed: true });
      });
    }
    const submitAuthKey = async () => {
      const inp = $('auth-key-input');
      const nextKey = (inp ? inp.value : '').trim();
      state.apiKey = nextKey;
      state.authPromptDismissed = false;
      try {
        if (nextKey) localStorage.setItem(STORAGE_API_KEY, nextKey);
        else localStorage.removeItem(STORAGE_API_KEY);
      } catch { /* ignore */ }
      openAuthModal(false);
      updateAuthUi();
      showToast(t(nextKey ? 'authSavedToast' : 'authClearedToast'), nextKey ? 'ok' : 'info');
      await refreshHealth();
      if (!state.initUi.active) {
        await loadServerConfig(!$('config-modal').classList.contains('hidden'), true);
        await loadModelInfo(true);
      }
      if (!$('api-modal').classList.contains('hidden')) renderApiModal();
      if (window.AilaExtras && $('logs-modal') && !$('logs-modal').classList.contains('hidden')) {
        window.AilaExtras.openLogsModal(true);
      }
      if (window.AilaMonitor && typeof window.AilaMonitor.onAuthUpdated === 'function') {
        window.AilaMonitor.onAuthUpdated();
      }
    };
    if ($('auth-save-btn')) $('auth-save-btn').addEventListener('click', submitAuthKey);
    if ($('auth-clear-btn')) {
      $('auth-clear-btn').addEventListener('click', () => {
        state.apiKey = '';
        if ($('auth-key-input')) $('auth-key-input').value = '';
        try { localStorage.removeItem(STORAGE_API_KEY); } catch { /* ignore */ }
        updateAuthUi();
        if (!$('api-modal').classList.contains('hidden')) renderApiModal();
        showToast(t('authClearedToast'), 'info');
      });
    }
    if ($('auth-key-input')) {
      $('auth-key-input').addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.isComposing) {
          e.preventDefault();
          submitAuthKey();
        }
      });
    }

    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape' || e.isComposing) return;
      const initOverlay = $('init-overlay');
      const restartOverlay = $('restart-overlay');
      if (
        state.initUi.active ||
        state.initUi.restarting ||
        (initOverlay && !initOverlay.classList.contains('hidden')) ||
        (restartOverlay && !restartOverlay.classList.contains('hidden'))
      ) {
        return;
      }
      const openModals = [
        { id: 'auth-modal', close: () => openAuthModal(false, { dismissed: true }) },
        { id: 'image-preview-modal', close: () => openImagePreviewModal(false) },
        { id: 'media-modal', close: () => window.AilaExtras && window.AilaExtras.openMediaModal(false) },
        { id: 'logs-modal', close: () => window.AilaExtras && window.AilaExtras.openLogsModal(false) },
        { id: 'api-modal', close: () => openApiModal(false) },
        { id: 'config-modal', close: () => openConfigModal(false) },
        { id: 'health-modal', close: () => openHealthModal(false) },
      ];
      for (const m of openModals) {
        const el = $(m.id);
        if (el && !el.classList.contains('hidden')) {
          e.preventDefault();
          m.close();
          return;
        }
      }
      const moreMenu = $('topbar-more-menu');
      if (moreMenu && moreMenu.classList.contains('is-open')) {
        e.preventDefault();
        closeTopbarMoreMenu();
        return;
      }
      const backdrop = $('backdrop');
      if (backdrop && !backdrop.classList.contains('hidden')) {
        e.preventDefault();
        collapseAllDrawers({ restoreFocus: true });
        return;
      }
      if (state.editIndex !== null && document.activeElement === $('prompt-input')) {
        e.preventDefault();
        cancelEdit();
      }
    });

    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        clearHealthPollTimer();
      } else if (shouldPollHealth()) {
        refreshHealth();
      }
      handleInitLogVisibilityChange();
    });
    window.addEventListener('focus', () => {
      if (shouldPollHealth()) refreshHealth();
    });
  }

  async function init() {
    initTheme();
    window.AilaI18n.applyDomTranslations();
    const savedSessions = loadJson(STORAGE_SESSIONS, []);
    state.sessions = Array.isArray(savedSessions) ? savedSessions : [];
    const savedActive = localStorage.getItem(STORAGE_ACTIVE);
    state.activeId = state.sessions.some((s) => s.id === savedActive) ? savedActive : (state.sessions[0] ? state.sessions[0].id : null);
    const savedSettings = loadJson(STORAGE_SETTINGS, null);
    if (savedSettings && typeof savedSettings === 'object') {
      state.settings = { ...DEFAULT_SETTINGS, ...savedSettings };
    }
    const savedView = localStorage.getItem(STORAGE_VIEW);
    if (savedView === 'grid' || savedView === 'single') state.viewMode = savedView;
    const savedGrid = Number(localStorage.getItem(STORAGE_GRID_COUNT));
    if (savedGrid >= 2 && savedGrid <= 4) state.gridCount = savedGrid;
    try {
      const savedSendMode = localStorage.getItem(STORAGE_SEND_MODE);
      if (savedSendMode === 'enter' || savedSendMode === 'ctrl-enter') state.sendKeyMode = savedSendMode;
      const savedApiKey = localStorage.getItem(STORAGE_API_KEY);
      if (savedApiKey) state.apiKey = savedApiKey;
    } catch { /* ignore */ }

    if (!state.sessions.length) createSession(true);
    bindEvents();
    if (window.AilaExtras) {
      window.AilaExtras.init({
        getConfigData: () => state.configData,
        showConfigBanner,
        apiFetch,
      });
    }
    syncSettingsInputs();
    updateAuthUi();
    updateHealthPillDisplay();
    renderAll();
    await refreshHealth();
    await loadServerConfig(false, true);
    if (!state.initUi.active) {
      await loadModelInfo(true);
    }
    if (!savedSettings) {
      const defTemp = Number.isFinite(state.server.defaultTemperature) ? state.server.defaultTemperature : DEFAULT_SETTINGS.temperature;
      state.settings.temperature = defTemp;
      state.settings.maxTokens = 0;
    } else {
      const rawSavedMax = Number(savedSettings.maxTokens);
      if (state.server.contextLength > 512 && Number.isFinite(rawSavedMax) &&
          rawSavedMax >= state.server.contextLength - 256) {
        // Auto-migrate legacy default (contextLength - 128) that caused turn-2 context_length_exceeded.
        state.settings.maxTokens = 0;
        saveSettings();
      } else if (Number.isFinite(rawSavedMax) && rawSavedMax > 0) {
        // Restore user-chosen value that was clamped before server maxCompletionTokens was known.
        state.settings.maxTokens = rawSavedMax;
      }
    }
    updateModelUi();
    scheduleHealthPoll();
    if (window.AilaMonitor && typeof window.AilaMonitor.init === 'function') {
      window.AilaMonitor.init({
        onTelemetryUpdate(data) {
          state.lastTelemetry = data;
          if (data && data.engine && data.engine.dflash2_enabled !== undefined) {
            state.server.dflash2Enabled = Boolean(data.engine.dflash2_enabled);
            state.server.dflash2BlockSize = Number(data.engine.dflash2_block_size) || 0;
            syncDflash2TemperatureHint();
          }
          updateHealthPillDisplay();
        },
        onFallbackChange(isFallback) {
          if (isFallback && shouldPollHealth()) {
            refreshHealth();
          } else {
            scheduleHealthPoll();
          }
        },
        openLogsModal(open) {
          if (window.AilaExtras && typeof window.AilaExtras.openLogsModal === 'function') {
            window.AilaExtras.openLogsModal(open);
          }
        },
        openHealthModal,
        showToast,
        getLastHealth: () => (state.healthReachable && state.server.status !== 'auth_required' ? state.lastHealth : null),
        isStreaming: anyStreaming,
      });
    }
    if (state.viewMode === 'grid') renderConcurrentGrid();
  }

  init();
})();
