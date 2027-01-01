(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const esc = (s) => (window.AilaMarkdown ? window.AilaMarkdown.escapeHtml(String(s ?? '')) : String(s ?? ''));
  const t = (k, vars) => (window.AilaI18n ? window.AilaI18n.t(k, vars) : k);

  let hostCtx = null;

  function doFetch(url, init) {
    if (hostCtx && typeof hostCtx.apiFetch === 'function') {
      return hostCtx.apiFetch(url, init);
    }
    if (window.AilaAuth && typeof window.AilaAuth.apiFetch === 'function') {
      return window.AilaAuth.apiFetch(url, init);
    }
    return fetch(url, init);
  }

  // ---------- Modal Focus Preservation Helper ----------
  const FOCUS_DATA_ATTRS = [
    'data-env-tier',
    'data-env-group',
    'data-env-key',
    'data-env-clear',
    'data-tts-voice',
    'data-tts-lang',
    'data-align-lang',
    'data-align-idx',
  ];

  const TEXT_SELECTION_INPUT_TYPES = new Set(['text', 'search', 'url', 'tel', 'password']);
  const NATIVELY_FOCUSABLE_TAGS = new Set(['BUTTON', 'INPUT', 'SELECT', 'TEXTAREA', 'A', 'SUMMARY', 'AREA']);

  function escapeCssValue(value) {
    const str = String(value ?? '');
    if (typeof CSS !== 'undefined' && typeof CSS.escape === 'function') {
      return CSS.escape(str);
    }
    return str.replace(/([\\"])/g, '\\$1').replace(/\r?\n/g, '\\a ');
  }

  function isElementFocusable(el) {
    if (!el || typeof el.focus !== 'function' || !el.isConnected) return false;
    if (el.disabled || (typeof el.hasAttribute === 'function' && el.hasAttribute('disabled'))) return false;
    if (typeof el.getAttribute === 'function' && el.getAttribute('aria-disabled') === 'true') return false;
    if (el.hidden || (el.classList && el.classList.contains('hidden'))) return false;
    if (typeof el.closest === 'function' && el.closest('[hidden], .hidden')) return false;
    if (typeof window !== 'undefined' && typeof window.getComputedStyle === 'function') {
      const style = window.getComputedStyle(el);
      if (style && (style.display === 'none' || style.visibility === 'hidden')) return false;
    }
    return true;
  }

  function focusWithoutScroll(el, allowTabIndexFallback = false) {
    if (!el || typeof el.focus !== 'function') return false;
    if (allowTabIndexFallback &&
        !NATIVELY_FOCUSABLE_TAGS.has(el.tagName) &&
        typeof el.hasAttribute === 'function' &&
        !el.hasAttribute('tabindex')) {
      el.setAttribute('tabindex', '-1');
    }
    try {
      el.focus({ preventScroll: true });
    } catch {
      el.focus();
    }
    return document.activeElement === el;
  }

  function supportsTextSelection(el) {
    if (!el) return false;
    if (el.tagName === 'TEXTAREA') return true;
    if (el.tagName === 'INPUT') {
      return TEXT_SELECTION_INPUT_TYPES.has(String(el.type || 'text').toLowerCase());
    }
    return false;
  }

  function captureFocusDescriptor(active) {
    const descriptor = {
      id: active.id || '',
      attr: '',
      value: '',
      envClearKey: '',
      hasSelection: false,
      selectionStart: 0,
      selectionEnd: 0,
      selectionDirection: 'none',
    };

    if (typeof active.getAttribute === 'function') {
      const clearVal = active.getAttribute('data-env-clear');
      if (clearVal !== null) descriptor.envClearKey = clearVal;
      if (!descriptor.id) {
        for (const attr of FOCUS_DATA_ATTRS) {
          const val = active.getAttribute(attr);
          if (val !== null) {
            descriptor.attr = attr;
            descriptor.value = val;
            break;
          }
        }
      }
    }

    if (supportsTextSelection(active)) {
      try {
        if (typeof active.selectionStart === 'number' && typeof active.selectionEnd === 'number') {
          descriptor.hasSelection = true;
          descriptor.selectionStart = active.selectionStart;
          descriptor.selectionEnd = active.selectionEnd;
          descriptor.selectionDirection = active.selectionDirection || 'none';
        }
      } catch { /* ignore unsupported selection reads */ }
    }

    return descriptor;
  }

  function findFocusMatch(container, descriptor) {
    if (!container || !descriptor) return null;
    if (descriptor.id) {
      const byId = container.querySelector('[id="' + escapeCssValue(descriptor.id) + '"]');
      if (byId) return byId;
    }
    if (descriptor.attr) {
      return container.querySelector('[' + descriptor.attr + '="' + escapeCssValue(descriptor.value) + '"]');
    }
    return null;
  }

  function restoreTextSelection(el, descriptor) {
    if (!descriptor || !descriptor.hasSelection || !supportsTextSelection(el)) return;
    if (typeof el.setSelectionRange !== 'function') return;
    try {
      const len = typeof el.value === 'string' ? el.value.length : descriptor.selectionEnd;
      const start = Math.max(0, Math.min(descriptor.selectionStart, len));
      const end = Math.max(start, Math.min(descriptor.selectionEnd, len));
      el.setSelectionRange(start, end, descriptor.selectionDirection || 'none');
    } catch { /* ignore unsupported selection writes */ }
  }

  function collectFallbackCandidates(fallbackTarget, descriptor, container) {
    if (!fallbackTarget) return [];
    const raw = typeof fallbackTarget === 'function'
      ? fallbackTarget(descriptor, container)
      : fallbackTarget;
    if (!raw) return [];
    const list = Array.isArray(raw) ? raw : [raw];
    const resolved = [];
    for (const item of list) {
      if (!item) continue;
      if (typeof item === 'string') {
        const found = (container && container.querySelector(item)) || document.querySelector(item);
        if (found) resolved.push(found);
      } else if (typeof item === 'function') {
        const fnRes = item(descriptor, container);
        if (Array.isArray(fnRes)) {
          for (const sub of fnRes) {
            if (sub) resolved.push(sub);
          }
        } else if (fnRes) {
          resolved.push(fnRes);
        }
      } else {
        resolved.push(item);
      }
    }
    return resolved;
  }

  function preserveFocusDuringRender(container, renderFn, fallbackTarget) {
    if (typeof renderFn !== 'function') return;
    const active = document.activeElement;
    if (!container || !active || !container.contains(active)) {
      renderFn();
      return;
    }

    const descriptor = captureFocusDescriptor(active);
    renderFn();

    const match = findFocusMatch(container, descriptor);
    if (match && isElementFocusable(match) && focusWithoutScroll(match, false)) {
      restoreTextSelection(match, descriptor);
      return;
    }

    const candidates = collectFallbackCandidates(fallbackTarget, descriptor, container);
    for (const candidate of candidates) {
      if (isElementFocusable(candidate) && focusWithoutScroll(candidate, true)) {
        return;
      }
    }
  }

  // ---------- Friendly Actionable Error Mapping ----------
  function formatFriendlyError(input) {
    const info = (input && typeof input === 'object')
      ? input
      : { message: String(input || '') };
    const status = Number(info.status ?? info.httpStatus ?? 0) || 0;
    const code = String(info.code || info.apiCode || '').trim();
    const message = String(info.message || info.rawMessage || '').trim();
    const context = String(info.context || info.errorContext || '').trim().toLowerCase();
    const lcCode = code.toLowerCase();
    const lcMsg = message.toLowerCase();

    const rawParts = [];
    if (status > 0) rawParts.push('HTTP ' + status);
    if (code) rawParts.push(code);
    const rawPrefix = rawParts.length ? ('[' + rawParts.join(' / ') + '] ') : '';
    const raw = rawPrefix + (message || (status > 0 ? ('HTTP ' + status) : 'Unknown error'));

    let summary = '';
    let hint = '';

    if (status === 401 || lcCode === 'invalid_api_key' || lcMsg.includes('invalid or missing api key')) {
      summary = t('err401Summary');
      hint = t('err401Hint');
    } else if (
      status === 413 ||
      lcCode === 'payload_too_large' ||
      lcCode === 'request_too_large' ||
      lcCode === 'prompt_too_large' ||
      /max_body_bytes|byte limit|exceeds maximum allowed size|too large|body exceeds/.test(lcMsg)
    ) {
      summary = t('err413Summary');
      hint = t('err413Hint');
    } else if (
      lcCode === 'context_length_exceeded' ||
      lcCode === 'context_overflow' ||
      /context_overflow|exceeds.*context|do not fit.*context|exceeds the session capacity/.test(lcMsg)
    ) {
      summary = t('errCtxSummary');
      hint = t('errCtxHint');
    } else if (status === 429 || lcCode === 'server_busy') {
      summary = t('err429Summary');
      hint = t('err429Hint');
    } else if (lcCode === 'server_initializing' || (status === 503 && /still loading|initializing/.test(lcMsg))) {
      summary = t('errInitSummary');
      hint = t('errInitHint');
    } else if (lcCode === 'model_not_loaded' || (status === 503 && /not loaded|no .* model is loaded/.test(lcMsg))) {
      let mod = 'LLM';
      let field = 'model';
      let flag = '--model';
      if (context === 'asr' || lcMsg.includes('asr') || lcMsg.includes('--asr-model')) {
        mod = 'ASR'; field = 'asr_model'; flag = '--asr-model';
      } else if (context === 'align' || lcMsg.includes('align') || lcMsg.includes('--align-model')) {
        mod = 'ForcedAligner'; field = 'align_model'; flag = '--align-model';
      } else if (context === 'tts' || lcMsg.includes('tts') || lcMsg.includes('--tts-model')) {
        mod = 'TTS'; field = 'tts_model'; flag = '--tts-model';
      } else if (context === 'yolo' || lcMsg.includes('yolo') || lcMsg.includes('--yolo-model')) {
        mod = 'YOLO'; field = 'yolo_model'; flag = '--yolo-model';
      }
      summary = t('errModelNotLoadedSummary', { modality: mod });
      hint = t('errModelNotLoadedHint', { field, flag });
    } else if (
      status === 504 ||
      lcCode === 'inference_timeout' ||
      /timeout|timed out|stream_stall|stall/.test(lcMsg)
    ) {
      summary = t('errTimeoutSummary');
      hint = t('errTimeoutHint');
    } else if (
      status === 415 ||
      lcCode === 'unsupported_media_type' ||
      /load_audio|decode|unsupported.*(media|audio|image|format)|invalid.*(wav|audio|image)/.test(lcMsg)
    ) {
      summary = t('errMediaFmtSummary');
      hint = t('errMediaFmtHint');
    } else if (
      status === 0 && (
        lcCode === 'network_error' ||
        /failed to fetch|networkerror|network error|load failed|err_connection|econnrefused|fetch/.test(lcMsg)
      )
    ) {
      summary = t('errNetworkSummary');
      hint = t('errNetworkHint');
    } else {
      summary = message || t('errUnknownSummary');
      hint = t('errUnknownHint');
    }

    return { summary, hint, raw };
  }

  function renderFriendlyErrorHtml(input) {
    const formatted = formatFriendlyError(input);
    const showRaw = Boolean(formatted.raw && formatted.raw !== formatted.summary);
    return '<div class="friendly-err">' +
      '<div class="friendly-err-summary">' + esc(formatted.summary) + '</div>' +
      (formatted.hint ? '<div class="friendly-err-hint">' + esc(formatted.hint) + '</div>' : '') +
      (showRaw
        ? '<details class="friendly-err-raw"><summary>' + esc(t('errRawToggle')) + '</summary><pre class="mono">' + esc(formatted.raw) + '</pre></details>'
        : '') +
      '</div>';
  }

  async function buildErrorFromResponse(resp, context) {
    let code = '';
    let message = 'HTTP ' + resp.status;
    try {
      const text = await resp.text();
      if (text) {
        try {
          const data = JSON.parse(text);
          if (data && data.error) {
            if (data.error.code) code = String(data.error.code);
            if (data.error.message) message = String(data.error.message);
          } else {
            message = text.slice(0, 300);
          }
        } catch {
          message = text.slice(0, 300);
        }
      }
    } catch { /* ignore body read failure */ }
    const err = new Error(message);
    err.httpStatus = resp.status;
    err.apiCode = code;
    err.rawMessage = message;
    err.errorContext = context || '';
    return err;
  }

  function errorToInfo(err, context) {
    if (err && typeof err === 'object' && !(err instanceof Error) && (err.status !== undefined || err.code !== undefined || err.message !== undefined)) {
      return { ...err, context: err.context || context || '' };
    }
    if (err && typeof err === 'object') {
      return {
        status: Number(err.httpStatus ?? err.status ?? 0) || 0,
        code: String(err.apiCode ?? err.code ?? ''),
        message: String(err.rawMessage ?? err.message ?? err),
        context: String(err.errorContext ?? err.context ?? context ?? ''),
      };
    }
    return { status: 0, code: '', message: String(err || ''), context: context || '' };
  }

  // ---------- Global Toast System ----------
  function showToast(message, kind = 'info', durationMs = 2400) {
    const container = $('toast-container');
    if (!container || !message) return;
    const allowed = kind === 'ok' || kind === 'warn' || kind === 'err' ? kind : 'info';
    while (container.children.length >= 4) {
      container.firstElementChild.remove();
    }
    const toast = document.createElement('div');
    toast.className = 'toast toast-' + allowed;
    toast.setAttribute('role', 'status');
    const dot = document.createElement('span');
    dot.className = 'toast-dot';
    const text = document.createElement('span');
    text.textContent = String(message);
    toast.appendChild(dot);
    toast.appendChild(text);
    container.appendChild(toast);

    let removed = false;
    const dismiss = () => {
      if (removed) return;
      removed = true;
      toast.classList.remove('is-visible');
      setTimeout(() => { if (toast.parentNode) toast.remove(); }, 200);
    };
    toast.addEventListener('click', dismiss);
    void toast.offsetWidth;
    toast.classList.add('is-visible');
    const ms = Math.max(800, Number(durationMs) || 2400);
    setTimeout(dismiss, ms);
  }

  window.AilaToast = { show: showToast };

  async function copyTextToClipboard(text) {
    const value = text == null ? '' : String(text);
    if (typeof navigator !== 'undefined' && navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      try {
        await navigator.clipboard.writeText(value);
        return true;
      } catch (_) {
        // Fall through to execCommand fallback
      }
    }
    if (
      typeof document === 'undefined' ||
      !document.body ||
      typeof document.createElement !== 'function' ||
      typeof document.execCommand !== 'function'
    ) {
      return false;
    }
    const prevActive = document.activeElement;
    const textarea = document.createElement('textarea');
    textarea.value = value;
    if (typeof textarea.setAttribute === 'function') {
      textarea.setAttribute('readonly', '');
      textarea.setAttribute('aria-hidden', 'true');
    } else {
      textarea.readOnly = true;
    }
    textarea.tabIndex = -1;
    if (textarea.style) {
      textarea.style.position = 'fixed';
      textarea.style.top = '-9999px';
      textarea.style.left = '-9999px';
      textarea.style.opacity = '0';
      textarea.style.pointerEvents = 'none';
    }
    let copied = false;
    try {
      document.body.appendChild(textarea);
      if (typeof textarea.focus === 'function') {
        try { textarea.focus({ preventScroll: true }); } catch (_) { textarea.focus(); }
      }
      if (typeof textarea.select === 'function') {
        textarea.select();
      }
      if (typeof textarea.setSelectionRange === 'function') {
        textarea.setSelectionRange(0, value.length);
      }
      copied = Boolean(document.execCommand('copy'));
    } catch (_) {
      copied = false;
    } finally {
      if (textarea.parentNode && typeof textarea.parentNode.removeChild === 'function') {
        textarea.parentNode.removeChild(textarea);
      } else if (typeof textarea.remove === 'function') {
        textarea.remove();
      }
      if (prevActive && prevActive !== textarea && typeof prevActive.focus === 'function') {
        try {
          prevActive.focus({ preventScroll: true });
        } catch (_) {
          try { prevActive.focus(); } catch (__) {}
        }
      }
    }
    return copied;
  }

  // ---------- Session Export / Import & Media-Only Helpers ----------
  function sanitizeFilename(name, fallback = 'aila-session') {
    const cleaned = String(name || '')
      .replace(/[\\/:*?"<>|\x00-\x1f]+/g, '_')
      .replace(/\s+/g, ' ')
      .trim()
      .replace(/^\.+|\.+$/g, '');
    return (cleaned || fallback).slice(0, 64);
  }

  function downloadTextFile(filename, content, mimeType = 'text/plain;charset=utf-8') {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function buildBackupFilename() {
    const d = new Date();
    const yyyy = String(d.getFullYear());
    const mm = String(d.getMonth() + 1).padStart(2, '0');
    const dd = String(d.getDate()).padStart(2, '0');
    return 'aila-sessions-backup-' + yyyy + mm + dd + '.json';
  }

  function buildSessionMarkdown(session, opts = {}) {
    const title = opts.title || (session && session.title) || 'Aila Chat';
    const ts = new Date((session && (session.updatedAt || session.createdAt)) || Date.now()).toISOString();
    const msgs = (session && Array.isArray(session.messages)) ? session.messages : [];
    const lastModel = msgs.slice().reverse().find((m) => m && m.model)?.model || opts.modelId || '';
    const lines = [
      '# ' + title,
      '',
      '- **Exported / Updated:** ' + ts,
    ];
    if (lastModel) lines.push('- **Model:** `' + lastModel + '`');
    lines.push('', '---', '');

    for (const m of msgs) {
      if (!m) continue;
      if (m.role === 'user') {
        lines.push('## User', '', String(m.content || ''), '');
      } else if (m.role === 'assistant') {
        lines.push('## Assistant', '');
        const parts = typeof opts.getParts === 'function'
          ? opts.getParts(m)
          : { reasoning: m.reasoning || '', content: m.content || '' };
        const reasoning = String(parts.reasoning || '').trim();
        if (reasoning) {
          const quoted = reasoning.split(/\r?\n/).map((ln) => '> ' + ln).join('\n');
          lines.push('<details>', '<summary>Thinking</summary>', '', quoted, '', '</details>', '');
        }
        const answer = String(parts.content || '');
        if (answer) lines.push(answer, '');
        if (m.error) lines.push('> **Error:** ' + String(m.error), '');
      }
    }
    return lines.join('\n');
  }

  function renderMediaOnlyCardsHtml(mods) {
    const defs = [
      { key: 'asr', titleKey: 'openAsrLab', descKey: 'mediaCapAsrDesc', ep: '/v1/audio/transcriptions' },
      { key: 'align', titleKey: 'openAlignLab', descKey: 'mediaCapAlignDesc', ep: '/v1/audio/alignments' },
      { key: 'tts', titleKey: 'openTtsLab', descKey: 'mediaCapTtsDesc', ep: '/v1/audio/speech' },
      { key: 'yolo', titleKey: 'openYoloLab', descKey: 'mediaCapYoloDesc', ep: '/v1/vision/detections' },
    ];
    const loadedCards = [];
    const unloadedNames = [];
    for (const d of defs) {
      if (mods && mods[d.key]) {
        loadedCards.push(
          '<button class="media-cap-card empty-open-media-btn" type="button" data-media-tab="' + esc(d.key) + '">' +
          '<div class="media-cap-head">' +
          '<span class="media-cap-title">' + esc(t(d.titleKey)) + '</span>' +
          '<span class="badge badge-ok">' + esc(t('mediaLoaded')) + '</span>' +
          '</div>' +
          '<div class="media-cap-endpoint">' + esc(d.ep) + '</div>' +
          '<div class="media-cap-desc">' + esc(t(d.descKey)) + '</div>' +
          '</button>'
        );
      } else {
        unloadedNames.push(d.key.toUpperCase());
      }
    }
    return {
      cardsHtml: loadedCards.join(''),
      unloadedText: !loadedCards.length
        ? t('mediaOnlyNoneLoaded')
        : (unloadedNames.length ? t('mediaOnlyUnloadedFmt', { mods: unloadedNames.join(', ') }) : ''),
    };
  }

  // ---------- Env Config Editor State ----------
  const envState = {
    draftEnv: null, // Map<string, string> of saved/edited restart_required.env
    activeEnv: {},
    effectiveEnv: {},
    catalog: [],
    tier: 'standard', // 'standard' | 'experimental' | 'test' | 'all'
    group: 'ALL',
    search: '',
    customKey: '',
    customVal: '',
  };

  function itemTier(item) {
    const raw = (item && typeof item.tier === 'string') ? item.tier.toLowerCase() : 'experimental';
    return (raw === 'standard' || raw === 'experimental' || raw === 'test') ? raw : 'experimental';
  }

  function syncEnvStateFromConfig(cfg) {
    const actRr = (cfg && cfg.active && cfg.active.restart_required) || {};
    const savRr = (cfg && cfg.saved && cfg.saved.restart_required) || actRr;
    envState.catalog = Array.isArray(cfg && cfg.env_catalog) ? cfg.env_catalog : [];
    envState.activeEnv = (actRr.env && typeof actRr.env === 'object') ? { ...actRr.env } : {};
    envState.effectiveEnv = (cfg && cfg.active_env_effective && typeof cfg.active_env_effective === 'object')
      ? { ...cfg.active_env_effective } : {};
    envState.draftEnv = { ...(savRr.env && typeof savRr.env === 'object' ? savRr.env : {}) };
    envState.customKey = '';
    envState.customVal = '';
  }

  function renderEnvSectionHtml(cfg) {
    if (!envState.draftEnv || cfg._envResetDraft) {
      syncEnvStateFromConfig(cfg);
      cfg._envResetDraft = false;
    }

    const needle = envState.search.trim().toLowerCase();
    const hasOverride = (item) => (
      Object.prototype.hasOwnProperty.call(envState.draftEnv, item.key) ||
      Object.prototype.hasOwnProperty.call(envState.activeEnv, item.key)
    );
    const matchesSearch = (item) => {
      if (!needle) return true;
      return String(item.key || '').toLowerCase().includes(needle) ||
        String(item.group || '').toLowerCase().includes(needle) ||
        String(item.description || '').toLowerCase().includes(needle) ||
        Boolean(item.canonical_key && String(item.canonical_key).toLowerCase().includes(needle));
    };

    const tierCounts = { standard: 0, experimental: 0, test: 0, all: envState.catalog.length };
    const matchedCounts = { standard: 0, experimental: 0, test: 0, all: 0 };
    for (const item of envState.catalog) {
      const itTier = itemTier(item);
      const overrideInStandard = itTier !== 'standard' && hasOverride(item);
      tierCounts[itTier] += 1;
      if (overrideInStandard) tierCounts.standard += 1;
      if (needle && matchesSearch(item)) {
        matchedCounts.all += 1;
        matchedCounts[itTier] += 1;
        if (overrideInStandard) matchedCounts.standard += 1;
      }
    }

    const tierFiltered = envState.catalog.filter((item) => {
      if (envState.tier === 'all') return true;
      const itTier = itemTier(item);
      if (itTier === envState.tier) return true;
      // Keep active/draft non-standard overrides visible under Standard so users never miss them.
      if (envState.tier === 'standard' && hasOverride(item)) return true;
      return false;
    });

    const groups = ['ALL'];
    for (const item of tierFiltered) {
      if (item.group && !groups.includes(item.group)) groups.push(item.group);
    }
    if (envState.group !== 'ALL' && !groups.includes(envState.group)) {
      envState.group = 'ALL';
    }
    const catalogKeys = new Set(envState.catalog.map((x) => x.key));

    const filtered = tierFiltered.filter((item) => {
      if (envState.group !== 'ALL' && item.group !== envState.group) return false;
      return matchesSearch(item);
    });

    const tierNameMap = {
      standard: t('cfgEnvTierStandard'),
      experimental: t('cfgEnvTierExperimental'),
      test: t('cfgEnvTierTest'),
      all: t('cfgEnvTierAll'),
    };
    const formatTierCount = (tierId) => (
      needle ? (matchedCounts[tierId] + '/' + tierCounts[tierId]) : String(tierCounts[tierId])
    );
    const tierDefs = [
      { id: 'standard', label: tierNameMap.standard + ' (' + formatTierCount('standard') + ')' },
      { id: 'experimental', label: tierNameMap.experimental + ' (' + formatTierCount('experimental') + ')' },
      { id: 'test', label: tierNameMap.test + ' (' + formatTierCount('test') + ')' },
      { id: 'all', label: tierNameMap.all + ' (' + formatTierCount('all') + ')' },
    ];
    const tierTabsHtml = tierDefs.map((td) => {
      const isSelected = envState.tier === td.id;
      return '<button type="button" id="env-tier-tab-' + esc(td.id) + '" role="tab" aria-selected="' +
        (isSelected ? 'true' : 'false') + '" aria-controls="env-tier-panel" tabindex="' +
        (isSelected ? '0' : '-1') + '" class="btn btn-xs env-tier-tab' +
        (isSelected ? ' btn-active' : '') + '" data-env-tier="' + esc(td.id) + '">' + esc(td.label) + '</button>';
    }).join('');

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
        (itemTier(item) === 'experimental' ? '<span class="badge env-badge-exp">' + esc(t('cfgEnvTierBadgeExp')) + '</span>' : '') +
        (itemTier(item) === 'test' ? '<span class="badge env-badge-test">' + esc(t('cfgEnvTierBadgeTest')) + '</span>' : '') +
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
        (item.canonical_key ? '<div class="env-alias-note">' + esc(t('cfgEnvAliasPreferFmt', { key: item.canonical_key })) + '</div>' : '') +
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

    let emptyHtml = '<div class="muted env-empty-hint" role="status" aria-live="polite">' + esc(t('cfgEnvEmptyTierHint')) + '</div>';
    if (!cardsHtml && needle && envState.tier !== 'all') {
      const otherMatchingTiers = ['standard', 'experimental', 'test'].filter(
        (tid) => tid !== envState.tier && matchedCounts[tid] > 0
      );
      if (otherMatchingTiers.length === 1) {
        const targetTier = otherMatchingTiers[0];
        const targetLabel = tierNameMap[targetTier];
        emptyHtml = '<div class="muted env-empty-hint" role="status" aria-live="polite">' +
          '<span>' + esc(t('cfgEnvEmptyOtherTierFmt', { count: matchedCounts[targetTier], tier: targetLabel })) + '</span>' +
          '<button type="button" class="btn btn-xs env-tier-switch-btn" data-env-tier="' + esc(targetTier) + '">' +
          esc(t('cfgEnvSwitchTierBtnFmt', { tier: targetLabel })) + '</button>' +
          '</div>';
      } else if (otherMatchingTiers.length > 1) {
        const targetLabel = tierNameMap.all;
        emptyHtml = '<div class="muted env-empty-hint" role="status" aria-live="polite">' +
          '<span>' + esc(t('cfgEnvEmptyMultiTierFmt', { count: matchedCounts.all })) + '</span>' +
          '<button type="button" class="btn btn-xs env-tier-switch-btn" data-env-tier="all">' +
          esc(t('cfgEnvSwitchTierBtnFmt', { tier: targetLabel })) + '</button>' +
          '</div>';
      }
    }

    return '<section class="config-section" id="cfg-env-section">' +
      '<div class="config-section-head"><div><h3>' + esc(t('cfgEnvTitle')) + '</h3>' +
      '<div class="muted">' + esc(t('cfgEnvDesc')) + '</div></div>' +
      '<span class="badge badge-warn">' + esc(t('cfgRestartBadge')) + '</span></div>' +
      '<div class="env-controls-bar">' +
      '<input id="env-search-input" type="search" value="' + esc(envState.search) + '" placeholder="' + esc(t('cfgEnvSearchPlaceholder')) + '">' +
      '</div>' +
      '<div class="env-tier-tabs" role="tablist" aria-label="' + esc(t('cfgEnvTierTabsLabel')) + '">' + tierTabsHtml + '</div>' +
      '<div id="env-tier-panel" class="env-tier-panel" role="tabpanel" aria-labelledby="env-tier-tab-' + esc(envState.tier) + '">' +
      '<div class="env-group-tabs">' + tabsHtml + '</div>' +
      '<div class="config-grid env-grid">' +
      (cardsHtml || emptyHtml) +
      '</div>' +
      '</div>' +
      '<div class="env-custom-box">' +
      '<div class="env-custom-title">' + esc(t('cfgEnvCustomTitle')) + '</div>' +
      '<div class="env-custom-add">' +
      '<input id="env-custom-key-input" type="text" value="' + esc(envState.customKey) + '" placeholder="' + esc(t('cfgEnvKeyPlaceholder')) + '">' +
      '<input id="env-custom-val-input" type="text" value="' + esc(envState.customVal) + '" placeholder="' + esc(t('cfgEnvValPlaceholder')) + '">' +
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
    const container = $('config-form-body') || sec.parentElement || $('config-modal');
    preserveFocusDuringRender(
      container,
      () => {
        const wrapper = document.createElement('div');
        wrapper.innerHTML = renderEnvSectionHtml(cfg);
        sec.replaceWith(wrapper.firstElementChild);
      },
      (descriptor, root) => {
        const fallbacks = [];
        if (descriptor && descriptor.envClearKey && root) {
          const matchingInput = root.querySelector('.env-input[data-env-key="' + escapeCssValue(descriptor.envClearKey) + '"]');
          if (matchingInput) fallbacks.push(matchingInput);
        }
        fallbacks.push($('env-custom-key-input'));
        fallbacks.push($('config-modal'));
        return fallbacks;
      }
    );
  }

  function bindConfigEnvEvents() {
    const formBody = $('config-form-body');
    if (!formBody || formBody._ailaEnvBound) return;
    formBody._ailaEnvBound = true;

    formBody.addEventListener('keydown', (e) => {
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const tierBtn = e.target.closest('.env-tier-tab');
      if (!tierBtn) return;
      const tablist = tierBtn.closest('.env-tier-tabs');
      if (!tablist) return;
      const tabs = Array.from(tablist.querySelectorAll('.env-tier-tab'));
      const idx = tabs.indexOf(tierBtn);
      if (idx < 0 || !tabs.length) return;

      let nextIdx = -1;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') nextIdx = 0;
      else if (e.key === 'End') nextIdx = tabs.length - 1;
      if (nextIdx < 0) return;

      e.preventDefault();
      const targetTab = tabs[nextIdx];
      const nextTier = targetTab.dataset.envTier || 'standard';
      focusWithoutScroll(targetTab, false);
      if (envState.tier !== nextTier) {
        envState.tier = nextTier;
        envState.group = 'ALL';
        refreshEnvSectionInModal();
      }
    });

    formBody.addEventListener('click', (e) => {
      const tierBtn = e.target.closest('[data-env-tier]');
      if (tierBtn) {
        const nextTier = tierBtn.dataset.envTier || 'standard';
        if (nextTier !== envState.tier) {
          envState.tier = nextTier;
          envState.group = 'ALL';
        }
        refreshEnvSectionInModal();
        return;
      }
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
        const key = (keyEl ? keyEl.value : envState.customKey).trim();
        const val = valEl ? valEl.value : envState.customVal;
        if (!key || /[\s=]/.test(key)) {
          if (hostCtx) hostCtx.showConfigBanner('err', 'Invalid environment variable name: ' + (key || '(empty)'));
          return;
        }
        if (!envState.draftEnv) envState.draftEnv = {};
        envState.draftEnv[key] = val;
        envState.customKey = '';
        envState.customVal = '';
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
      if (e.target.id === 'env-custom-key-input') {
        envState.customKey = e.target.value;
        return;
      }
      if (e.target.id === 'env-custom-val-input') {
        envState.customVal = e.target.value;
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
    inFlight: false,
    autoScroll: true,
    hasRendered: false,
    lastFilterKey: null,
    lastClearedBeforeSeq: 0,
    lastRenderedSeq: 0,
    lastRenderedCount: 0,
    showingEmpty: false,
    pendingFullRender: false,
  };

  function isLogsModalOpen() {
    const m = $('logs-modal');
    return Boolean(m && !m.classList.contains('hidden'));
  }

  function hasActiveLogSelection(body) {
    if (!body || typeof window === 'undefined' || typeof window.getSelection !== 'function') {
      return false;
    }
    try {
      const sel = window.getSelection();
      if (!sel || sel.isCollapsed) return false;
      if (typeof sel.rangeCount === 'number' && sel.rangeCount === 0) return false;
      const anchor = sel.anchorNode;
      const focus = sel.focusNode;
      if (typeof body.contains === 'function') {
        if ((anchor && body.contains(anchor)) || (focus && body.contains(focus))) return true;
      }
      if (typeof sel.getRangeAt === 'function' && (!('rangeCount' in sel) || sel.rangeCount > 0)) {
        const range = sel.getRangeAt(0);
        const common = range && range.commonAncestorContainer;
        if (common && (common === body || (typeof body.contains === 'function' && body.contains(common)))) {
          return true;
        }
      }
      if (anchor === body || focus === body) return true;
      return false;
    } catch {
      return false;
    }
  }

  function createLogLineElement(e) {
    const line = document.createElement('div');
    const levelClass = String(e.level || '').replace(/[^a-zA-Z0-9_-]/g, '');
    line.className = 'log-line log-lv-' + levelClass;
    const ts = document.createElement('span');
    ts.className = 'log-ts';
    ts.textContent = e.timestamp == null ? '' : String(e.timestamp);
    const lvl = document.createElement('span');
    lvl.className = 'log-lvl';
    lvl.textContent = '[' + String(e.level || '').toUpperCase() + ']';
    const src = document.createElement('span');
    src.className = 'log-src';
    src.textContent = '[' + (e.source == null ? '' : String(e.source)) + ']';
    const msg = document.createElement('span');
    msg.className = 'log-msg';
    msg.textContent = e.message == null ? '' : String(e.message);
    line.appendChild(ts);
    line.appendChild(lvl);
    line.appendChild(src);
    line.appendChild(msg);
    return line;
  }

  function trimLeadingLogLines(body, count) {
    let removed = 0;
    if (typeof body.removeChild === 'function') {
      while (removed < count) {
        const first = body.firstElementChild || (body.children && body.children[0]);
        if (!first) break;
        body.removeChild(first);
        removed++;
      }
      return removed === count;
    }
    return false;
  }

  function renderLogsModal(options) {
    const body = $('logs-body');
    const meta = $('logs-meta-line');
    if (!body) return;
    const forceFull = Boolean(options && options.forceFull === true);
    const fromPoll = Boolean(options && options.fromPoll === true);
    const minLevel = ($('logs-level-filter') && $('logs-level-filter').value) || 'info';
    const srcFilter = ($('logs-source-filter') && $('logs-source-filter').value) || '';
    const search = ($('logs-search-input') ? $('logs-search-input').value : '').trim().toLowerCase();
    const filterKey = minLevel + '\0' + srcFilter + '\0' + search;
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

    const selectionActive = hasActiveLogSelection(body);
    const filterChanged = !logState.hasRendered ||
      logState.lastFilterKey !== filterKey ||
      logState.lastClearedBeforeSeq !== logState.clearedBeforeSeq;
    const canAppendDom = typeof document.createElement === 'function' && typeof body.appendChild === 'function';
    const canIncremental = logState.hasRendered &&
      !forceFull &&
      !filterChanged &&
      !logState.pendingFullRender &&
      canAppendDom;

    if (canIncremental) {
      if (!visible.length) {
        if (logState.showingEmpty) return;
      } else {
        const newEntries = visible.filter((e) => e.seq > logState.lastRenderedSeq);
        const trimmedCount = (logState.lastRenderedCount + newEntries.length) - visible.length;
        if (trimmedCount >= 0) {
          let trimOk = true;
          if (trimmedCount > 0) {
            if (selectionActive) {
              logState.pendingFullRender = true;
            } else {
              trimOk = trimLeadingLogLines(body, trimmedCount);
            }
          }
          if (trimOk) {
            if (newEntries.length) {
              if (logState.showingEmpty) {
                body.innerHTML = '';
                logState.showingEmpty = false;
              }
              const frag = typeof document.createDocumentFragment === 'function'
                ? document.createDocumentFragment()
                : null;
              for (const entry of newEntries) {
                const node = createLogLineElement(entry);
                if (frag) frag.appendChild(node);
                else body.appendChild(node);
              }
              if (frag) body.appendChild(frag);
              logState.lastRenderedSeq = visible[visible.length - 1].seq;
              logState.lastRenderedCount = selectionActive && trimmedCount > 0
                ? logState.lastRenderedCount + newEntries.length
                : visible.length;
              if (logState.autoScroll && !selectionActive) {
                body.scrollTop = body.scrollHeight;
              }
            } else if (trimmedCount > 0 && !selectionActive) {
              logState.lastRenderedCount = visible.length;
            }
            return;
          }
        }
      }
    }

    if (fromPoll && selectionActive && logState.hasRendered) {
      logState.pendingFullRender = true;
      return;
    }

    logState.hasRendered = true;
    logState.lastFilterKey = filterKey;
    logState.lastClearedBeforeSeq = logState.clearedBeforeSeq;
    logState.pendingFullRender = false;

    if (!visible.length) {
      body.innerHTML = '<div class="muted" style="padding:12px;">' + esc(t('logsEmpty')) + '</div>';
      logState.showingEmpty = true;
      logState.lastRenderedSeq = 0;
      logState.lastRenderedCount = 0;
      return;
    }

    body.innerHTML = visible.map((e) =>
      '<div class="log-line log-lv-' + esc(e.level) + '">' +
      '<span class="log-ts">' + esc(e.timestamp) + '</span>' +
      '<span class="log-lvl">[' + esc(String(e.level || '').toUpperCase()) + ']</span>' +
      '<span class="log-src">[' + esc(e.source) + ']</span>' +
      '<span class="log-msg">' + esc(e.message) + '</span>' +
      '</div>'
    ).join('');
    logState.showingEmpty = false;
    logState.lastRenderedSeq = visible[visible.length - 1].seq;
    logState.lastRenderedCount = visible.length;
    if (logState.autoScroll && !selectionActive) {
      body.scrollTop = body.scrollHeight;
    }
  }

  function clearLogPollTimer() {
    if (logState.timer) {
      clearTimeout(logState.timer);
      logState.timer = null;
    }
  }

  function shouldPollLogs() {
    if (document.hidden) return false;
    const autoOn = $('logs-auto-checkbox') ? $('logs-auto-checkbox').checked : true;
    return isLogsModalOpen() && autoOn;
  }

  async function pollLogs() {
    if (logState.inFlight) return;
    logState.inFlight = true;
    clearLogPollTimer();
    try {
      const prevLatestSeq = logState.latestSeq;
      const prevServerLevel = logState.serverLevel;
      let seqReset = false;
      const resp = await doFetch('/api/logs?since=' + encodeURIComponent(String(logState.latestSeq)) + '&limit=500');
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.level) logState.serverLevel = data.level;
      if (typeof data.latest_seq === 'number') {
        if (data.latest_seq < logState.latestSeq) {
          logState.entries = [];
          logState.clearedBeforeSeq = 0;
          seqReset = true;
        }
        logState.latestSeq = data.latest_seq;
      }
      const hasNewEntries = Array.isArray(data.entries) && data.entries.length > 0;
      if (hasNewEntries) {
        for (const entry of data.entries) {
          logState.entries.push(entry);
        }
        if (logState.entries.length > 500) {
          logState.entries.splice(0, logState.entries.length - 500);
        }
      }
      const metaChanged = logState.latestSeq !== prevLatestSeq || logState.serverLevel !== prevServerLevel;
      if (isLogsModalOpen() && (!logState.hasRendered || seqReset || hasNewEntries || metaChanged || logState.pendingFullRender)) {
        renderLogsModal({ forceFull: seqReset, fromPoll: true });
      }
    } catch { /* ignore transient poll errors */ }
    finally {
      logState.inFlight = false;
      scheduleLogPoll();
    }
  }

  function scheduleLogPoll() {
    clearLogPollTimer();
    if (!shouldPollLogs() || logState.inFlight) return;
    logState.timer = setTimeout(() => {
      logState.timer = null;
      if (!shouldPollLogs()) return;
      pollLogs();
    }, 1000);
  }

  function openLogsModal(open) {
    const modal = $('logs-modal');
    if (!modal) return;
    modal.classList.toggle('hidden', !open);
    if (open) {
      if (!document.hidden) {
        pollLogs();
      } else {
        clearLogPollTimer();
      }
    } else {
      clearLogPollTimer();
    }
  }

  // ---------- 16kHz Mono PCM16 WAV Recorder Helper ----------
  function formatClockSec(ms) {
    const totalSec = Math.max(0, Math.floor((Number(ms) || 0) / 1000));
    const mm = String(Math.floor(totalSec / 60)).padStart(2, '0');
    const ss = String(totalSec % 60).padStart(2, '0');
    return mm + ':' + ss;
  }

  function encodeWavPcm16(float32Samples, sampleRate = 16000) {
    const len = float32Samples.length;
    const buffer = new ArrayBuffer(44 + len * 2);
    const view = new DataView(buffer);
    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
    };
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + len * 2, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, len * 2, true);
    let offset = 44;
    for (let i = 0; i < len; i++) {
      const s = Math.max(-1, Math.min(1, float32Samples[i] || 0));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
    return new Blob([buffer], { type: 'audio/wav' });
  }

  async function decodeAndResampleTo16kWav(blob) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) throw new Error('Web Audio API is not supported in this browser');
    const ctx = new AudioCtx();
    let audioBuf;
    try {
      const arr = await blob.arrayBuffer();
      audioBuf = await ctx.decodeAudioData(arr);
    } finally {
      await ctx.close().catch(() => {});
    }
    const targetRate = 16000;
    const frameCount = Math.max(1, Math.ceil(audioBuf.duration * targetRate));
    const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!OfflineCtx) throw new Error('OfflineAudioContext is not supported in this browser');
    const offline = new OfflineCtx(1, frameCount, targetRate);
    const src = offline.createBufferSource();
    src.buffer = audioBuf;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return encodeWavPcm16(rendered.getChannelData(0), targetRate);
  }

  function createAudioRecorder(opts = {}) {
    let stream = null;
    let recorder = null;
    let chunks = [];
    let timer = null;
    let startedAt = 0;
    let active = false;
    let starting = false;
    let startSeq = 0;

    const stopTracks = (targetStream) => {
      if (!targetStream) return;
      targetStream.getTracks().forEach((tr) => { try { tr.stop(); } catch { /* ignore */ } });
    };

    const cleanupStream = () => {
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      if (stream) {
        stopTracks(stream);
        stream = null;
      }
      active = false;
    };

    return {
      isRecording: () => active,
      async start() {
        if (active || starting) return false;
        if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
          throw new Error(t('micUnavailableHint'));
        }
        if (typeof MediaRecorder !== 'function') {
          throw new Error('MediaRecorder is not supported in this browser');
        }
        const token = ++startSeq;
        starting = true;
        try {
          const acquiredStream = await navigator.mediaDevices.getUserMedia({ audio: true });
          if (token !== startSeq) {
            stopTracks(acquiredStream);
            return false;
          }
          stream = acquiredStream;
          chunks = [];
          recorder = new MediaRecorder(stream);
          recorder.ondataavailable = (ev) => {
            if (ev.data && ev.data.size > 0) chunks.push(ev.data);
          };
          startedAt = performance.now();
          recorder.start();
          active = true;
          if (typeof opts.onTick === 'function') {
            opts.onTick(0, '00:00');
            timer = setInterval(() => {
              if (!active) return;
              const elapsed = performance.now() - startedAt;
              opts.onTick(elapsed, formatClockSec(elapsed));
            }, 250);
          }
          return true;
        } catch (err) {
          if (token === startSeq) {
            cleanupStream();
            recorder = null;
            chunks = [];
            throw err;
          }
          return false;
        } finally {
          if (token === startSeq) {
            starting = false;
          }
        }
      },
      async stop() {
        if (!active || !recorder) return null;
        const durationMs = Math.max(0, performance.now() - startedAt);
        const rawBlob = await new Promise((resolve, reject) => {
          recorder.onstop = () => {
            const mime = (recorder && recorder.mimeType) || 'audio/webm';
            resolve(new Blob(chunks, { type: mime }));
          };
          recorder.onerror = (ev) => reject((ev && ev.error) || new Error('MediaRecorder failed'));
          try {
            recorder.stop();
          } catch (err) {
            reject(err);
          }
        }).finally(() => {
          cleanupStream();
          recorder = null;
          chunks = [];
        });
        const wavBlob = await decodeAndResampleTo16kWav(rawBlob);
        const file = new File([wavBlob], 'mic-recording.wav', { type: 'audio/wav' });
        return { blob: wavBlob, file, durationMs };
      },
      cancel() {
        startSeq++;
        starting = false;
        if (recorder) {
          recorder.ondataavailable = null;
          if (recorder.state !== 'inactive') {
            try { recorder.stop(); } catch { /* ignore */ }
          }
        }
        cleanupStream();
        recorder = null;
        chunks = [];
      },
    };
  }

  // ---------- Multimodal Lab State ----------
  const TTS_SPEAKER_PRESETS = ['vivian', 'serena', 'uncle_fu', 'ryan', 'aiden', 'ono_anna', 'sohee', 'eric', 'dylan'];
  const TTS_LANG_PRESETS = ['Chinese', 'English', 'Japanese', 'Korean', 'German', 'French', 'Spanish', 'Russian', 'Italian', 'Portuguese'];
  const ALIGN_LANG_PRESETS = ['Chinese', 'English', 'Japanese', 'Korean', 'Cantonese', 'French', 'German', 'Spanish'];

  const mediaState = {
    tab: 'asr',
    modalities: { llm: false, asr: false, align: false, tts: false, yolo: false },
    asrFile: null,
    asrLang: '',
    asrPrompt: '',
    asrSeg: '0',
    asrPastCond: true,
    asrRecording: false,
    asrRecClock: '00:00',
    asrRecorder: null,
    asrResult: null,
    asrError: '',
    asrBusy: false,
    alignFile: null,
    alignAudioUrl: '',
    alignText: '',
    alignLang: 'Chinese',
    alignRecording: false,
    alignRecClock: '00:00',
    alignRecorder: null,
    alignResult: null,
    alignActiveIdx: -1,
    alignError: '',
    alignBusy: false,
    alignReqSeq: 0,
    alignAbortCtrl: null,
    ttsText: '',
    ttsVoice: '',
    ttsInstruct: '',
    ttsLang: '',
    ttsFormat: 'wav',
    ttsOutputFormat: 'wav',
    ttsCloneMode: '0',
    ttsRefText: '',
    ttsRefFile: null,
    ttsRefAudioUrl: '',
    ttsSeed: '',
    ttsTimesteps: '',
    ttsCfg: '',
    ttsMaxPatches: '',
    ttsEngine: 'qwen3_tts',
    ttsTemp: '',
    ttsTopP: '',
    ttsTopK: '',
    ttsRepPenalty: '',
    ttsMaxTokens: '',
    ttsAudioUrl: '',
    ttsDurationMs: 0,
    ttsError: '',
    ttsBusy: false,
    yoloFile: null,
    yoloConf: '0.25',
    yoloMaxDet: '100',
    yoloImageUrl: '',
    yoloDetections: null,
    yoloDurationMs: 0,
    yoloError: '',
    yoloBusy: false,
    yoloReqSeq: 0,
    yoloAbortCtrl: null,
  };

  function captureMediaInputsBeforeRender() {
    if ($('media-asr-lang')) mediaState.asrLang = $('media-asr-lang').value;
    if ($('media-asr-prompt')) mediaState.asrPrompt = $('media-asr-prompt').value;
    if ($('media-asr-seg')) mediaState.asrSeg = $('media-asr-seg').value;
    if ($('media-asr-past')) mediaState.asrPastCond = Boolean($('media-asr-past').checked);
    if ($('media-align-text')) mediaState.alignText = $('media-align-text').value;
    if ($('media-align-lang')) mediaState.alignLang = $('media-align-lang').value;
    if ($('media-tts-text')) mediaState.ttsText = $('media-tts-text').value;
    if ($('media-tts-voice')) mediaState.ttsVoice = $('media-tts-voice').value;
    if ($('media-tts-instruct')) mediaState.ttsInstruct = $('media-tts-instruct').value;
    if ($('media-tts-lang')) mediaState.ttsLang = $('media-tts-lang').value;
    if ($('media-tts-format')) mediaState.ttsFormat = $('media-tts-format').value || 'wav';
    if ($('media-tts-clone-mode')) mediaState.ttsCloneMode = $('media-tts-clone-mode').value || '0';
    if ($('media-tts-ref-text')) mediaState.ttsRefText = $('media-tts-ref-text').value;
    if ($('media-tts-temp')) mediaState.ttsTemp = $('media-tts-temp').value;
    if ($('media-tts-top-p')) mediaState.ttsTopP = $('media-tts-top-p').value;
    if ($('media-tts-top-k')) mediaState.ttsTopK = $('media-tts-top-k').value;
    if ($('media-tts-rep')) mediaState.ttsRepPenalty = $('media-tts-rep').value;
    if ($('media-tts-max-tokens')) mediaState.ttsMaxTokens = $('media-tts-max-tokens').value;
    if ($('media-tts-seed')) mediaState.ttsSeed = $('media-tts-seed').value;
    if ($('media-tts-timesteps')) mediaState.ttsTimesteps = $('media-tts-timesteps').value;
    if ($('media-tts-cfg')) mediaState.ttsCfg = $('media-tts-cfg').value;
    if ($('media-tts-max-patches')) mediaState.ttsMaxPatches = $('media-tts-max-patches').value;
    if ($('media-yolo-conf')) mediaState.yoloConf = $('media-yolo-conf').value;
    if ($('media-yolo-max')) mediaState.yoloMaxDet = $('media-yolo-max').value;
  }

  function updateMediaStatusPills() {
    const mods = mediaState.modalities || {};
    const pills = $('media-status-pills');
    if (pills) {
      pills.innerHTML = ['asr', 'align', 'tts', 'yolo'].map((m) => {
        const ok = Boolean(mods[m]);
        return '<span class="badge ' + (ok ? 'badge-ok' : '') + '">' +
          esc(m.toUpperCase()) + ': ' + esc(t(ok ? 'mediaLoaded' : 'mediaNotLoaded')) + '</span>';
      }).join('');
    }
    for (const btn of document.querySelectorAll('.media-quick-btn[data-media-tab]')) {
      const m = btn.dataset.mediaTab;
      const ok = Boolean(mods[m]);
      btn.classList.toggle('is-loaded', ok);
    }
  }

  function formatYoloCanvasLabel(detections) {
    if (!Array.isArray(detections)) {
      return t('yoloCanvasLabel');
    }
    if (!detections.length) {
      return t('yoloCanvasLabelEmpty');
    }
    return t('yoloCanvasLabelCount', { count: detections.length });
  }

  function renderYoloCanvas(imgUrl, detections) {
    const canvas = $('yolo-preview-canvas');
    if (!canvas || !imgUrl) return;
    const canvasLabel = formatYoloCanvasLabel(detections);
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', canvasLabel);
    canvas.textContent = canvasLabel;
    const img = new Image();
    img.onload = () => {
      canvas.width = img.naturalWidth || img.width;
      canvas.height = img.naturalHeight || img.height;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const colors = ['#ffa858', '#ffd45d'];
      const lineW = Math.max(2, Math.round(Math.min(canvas.width, canvas.height) / 250));
      const fontSize = Math.max(12, Math.round(Math.min(canvas.width, canvas.height) / 36));
      ctx.font = 'bold ' + fontSize + 'px sans-serif';
      (detections || []).forEach((d, idx) => {
        const style = (d.class_id ?? idx) % colors.length;
        const color = colors[style];
        const w = Math.max(1, d.x2 - d.x1);
        const h = Math.max(1, d.y2 - d.y1);
        // Dark underlay keeps both warm strokes legible on bright images.
        ctx.setLineDash([]);
        ctx.strokeStyle = '#111';
        ctx.lineWidth = lineW + 2;
        ctx.strokeRect(d.x1, d.y1, w, h);
        ctx.setLineDash(style ? [lineW * 3, lineW * 2] : []);
        ctx.strokeStyle = color;
        ctx.lineWidth = lineW;
        ctx.strokeRect(d.x1, d.y1, w, h);
        const label = (d.class_name || ('cls_' + d.class_id)) + ' ' + Math.round((d.confidence || 0) * 100) + '%';
        const tw = ctx.measureText(label).width + 8;
        const th = fontSize + 6;
        const ty = d.y1 - th >= 0 ? d.y1 - th : d.y1;
        ctx.fillStyle = color;
        ctx.fillRect(d.x1, ty, tw, th);
        ctx.fillStyle = '#111';
        ctx.fillText(label, d.x1 + 4, ty + fontSize);
      });
    };
    img.src = imgUrl;
  }

  function mediaDeckStart() {
    return '<div class="media-panel">' +
      '<section class="media-deck media-deck-input" aria-labelledby="media-input-heading">' +
      '<h3 id="media-input-heading" class="console-kicker"><span aria-hidden="true">01 / </span>' +
      esc(t('mediaInputHeading')) + '</h3>';
  }

  function isVoxCpmTts() {
    return mediaState.ttsEngine === 'voxcpm2';
  }

  function mediaDeckOutput(hasContent) {
    return '</section><section class="media-deck media-deck-output" aria-labelledby="media-output-heading">' +
      '<h3 id="media-output-heading" class="console-kicker"><span aria-hidden="true">02 / </span>' +
      esc(t('mediaOutputHeading')) + '</h3>' +
      (!hasContent ? '<p class="media-output-empty muted">' + esc(t('mediaOutputEmpty')) + '</p>' : '');
  }

  function syncMediaLabReadinessInPlace() {
    const body = $('media-lab-body');
    if (!body) return;
    const mods = mediaState.modalities || {};
    const tabConfigs = {
      asr: {
        loaded: Boolean(mods.asr),
        busy: Boolean(mediaState.asrBusy),
        hintKey: 'asrNotLoadedHint',
        buttonIds: ['media-asr-run', 'media-asr-mic-btn'],
      },
      align: {
        loaded: Boolean(mods.align),
        busy: Boolean(mediaState.alignBusy),
        hintKey: 'alignNotLoadedHint',
        buttonIds: ['media-align-run', 'media-align-mic-btn'],
      },
      tts: {
        loaded: Boolean(mods.tts),
        busy: Boolean(mediaState.ttsBusy),
        hintKey: 'ttsNotLoadedHint',
        buttonIds: ['media-tts-run'],
      },
      yolo: {
        loaded: Boolean(mods.yolo),
        busy: Boolean(mediaState.yoloBusy),
        hintKey: 'yoloNotLoadedHint',
        buttonIds: ['media-yolo-run'],
      },
    };
    const cfg = tabConfigs[mediaState.tab] || tabConfigs.yolo;
    const shouldDisable = cfg.busy || !cfg.loaded;

    for (const id of cfg.buttonIds) {
      const btn = $(id);
      if (!btn) continue;
      btn.disabled = shouldDisable;
      if (shouldDisable) {
        if (typeof btn.setAttribute === 'function') btn.setAttribute('disabled', '');
      } else if (typeof btn.removeAttribute === 'function') {
        btn.removeAttribute('disabled');
      }
    }

    const existingBanner = typeof body.querySelector === 'function'
      ? body.querySelector('.config-banner.warn')
      : null;
    if (cfg.loaded) {
      if (existingBanner) {
        if (typeof existingBanner.remove === 'function') {
          existingBanner.remove();
        } else if (existingBanner.parentNode && typeof existingBanner.parentNode.removeChild === 'function') {
          existingBanner.parentNode.removeChild(existingBanner);
        }
      }
    } else {
      const hintText = t(cfg.hintKey);
      if (existingBanner) {
        existingBanner.textContent = hintText;
      } else if (typeof document.createElement === 'function') {
        const banner = document.createElement('div');
        banner.className = 'config-banner warn';
        banner.textContent = hintText;
        if (typeof body.prepend === 'function') {
          body.prepend(banner);
        } else if (typeof body.insertBefore === 'function') {
          body.insertBefore(banner, body.firstChild || null);
        } else if (typeof body.appendChild === 'function') {
          body.appendChild(banner);
        }
      }
    }
  }

  function renderMediaLab(preserveInputs = false) {
    if (preserveInputs) captureMediaInputsBeforeRender();
    updateMediaStatusPills();
    for (const btn of document.querySelectorAll('.media-tab-btn')) {
      const active = btn.dataset.mediaTab === mediaState.tab;
      btn.classList.toggle('btn-active', active);
      btn.setAttribute('aria-selected', String(active));
      btn.tabIndex = active ? 0 : -1;
    }
    const body = $('media-lab-body');
    if (!body) return;
    body.setAttribute('aria-labelledby', 'media-tab-' + mediaState.tab);
    preserveFocusDuringRender(
      body,
      () => {
        renderMediaLabBody(body);
      },
      [body, $('media-modal')]
    );
  }

  function renderMediaLabBody(body) {
    const mods = mediaState.modalities || {};

    if (mediaState.tab === 'asr') {
      const loaded = Boolean(mods.asr);
      let html = '';
      if (!loaded) {
        html += '<div class="config-banner warn">' + esc(t('asrNotLoadedHint')) + '</div>';
      }
      const asrFileName = mediaState.asrFile ? mediaState.asrFile.name : '';
      html += mediaDeckStart() +
        '<div id="media-asr-dropzone" class="media-dropzone" tabindex="0">' +
        '<div>' + esc(t('asrDropHint')) + '</div>' +
        (asrFileName ? '<div class="media-dropzone-file mono">' + esc(asrFileName) + '</div>' : '') +
        '<input id="media-asr-file" class="media-drop-input" type="file" accept="audio/*,.wav,.mp3,.flac">' +
        '</div>' +
        '<div class="config-grid">' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('asrLanguageLabel')) + '</span></div>' +
        '<input id="media-asr-lang" type="text" value="' + esc(mediaState.asrLang) + '" placeholder="e.g. Chinese / English"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('asrPromptLabel')) + '</span></div>' +
        '<input id="media-asr-prompt" type="text" value="' + esc(mediaState.asrPrompt) + '" placeholder=""></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('asrSegmentLabel')) + '</span></div>' +
        '<input id="media-asr-seg" type="number" min="0" step="1" value="' + esc(mediaState.asrSeg || '0') + '"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('asrPastCondLabel')) + '</span></div>' +
        '<label class="field-row" style="margin:4px 0 0;"><span class="muted">' + esc(t('asrPastCondHint')) + '</span>' +
        '<input id="media-asr-past" type="checkbox"' + (mediaState.asrPastCond ? ' checked' : '') + '></label></div>' +
        '</div>' +
        '<div class="media-actions-row">' +
        '<button id="media-asr-mic-btn" class="btn btn-sm' + (mediaState.asrRecording ? ' btn-danger is-recording' : '') + '" type="button"' +
        (mediaState.asrBusy || !loaded ? ' disabled' : '') + '>' +
        esc(mediaState.asrRecording ? t('asrMicStop', { sec: mediaState.asrRecClock }) : t('asrMicStart')) + '</button>' +
        '<button id="media-asr-run" class="btn btn-primary btn-sm" type="button"' + (mediaState.asrBusy || !loaded ? ' disabled' : '') + '>' +
        esc(t(mediaState.asrBusy ? 'asrRunning' : 'asrRunBtn')) + '</button></div>';
      html += mediaDeckOutput(mediaState.asrError || mediaState.asrResult);
      if (mediaState.asrError) {
        html += '<div class="config-banner err">' + (typeof mediaState.asrError === 'string' ? esc(mediaState.asrError) : renderFriendlyErrorHtml(mediaState.asrError)) + '</div>';
      }
      if (mediaState.asrResult) {
        html += '<div class="media-result-box">' +
          '<div class="media-result-head"><strong>' + esc(t('asrResultTitle')) + '</strong>' +
          '<div style="display:flex;align-items:center;gap:8px;">' +
          '<span class="muted mono">lang=' + esc(mediaState.asrResult.language || '-') + ' · ' + esc(mediaState.asrResult.duration_ms) + ' ms</span>' +
          (mods.align && mediaState.asrFile && (mediaState.asrResult.text || '').trim()
            ? '<button id="media-asr-to-align" class="btn btn-xs" type="button">' + esc(t('asrSendToAlign')) + '</button>'
            : '') +
          '</div></div>' +
          '<pre class="media-result-text">' + esc(mediaState.asrResult.text || '') + '</pre></div>';
      }
      html += '</section></div>';
      body.innerHTML = html;
      return;
    }

    if (mediaState.tab === 'align') {
      const loaded = Boolean(mods.align);
      let html = '';
      if (!loaded) {
        html += '<div class="config-banner warn">' + esc(t('alignNotLoadedHint')) + '</div>';
      }
      const alignFileName = mediaState.alignFile ? mediaState.alignFile.name : '';
      const alignLangChips = ALIGN_LANG_PRESETS.map((lg) =>
        '<button type="button" class="btn btn-xs preset-chip' + (mediaState.alignLang === lg ? ' btn-active' : '') +
        '" data-align-lang="' + esc(lg) + '">' + esc(lg) + '</button>'
      ).join('');
      html += mediaDeckStart() +
        '<div id="media-align-dropzone" class="media-dropzone" tabindex="0">' +
        '<div>' + esc(t('alignDropHint')) + '</div>' +
        (alignFileName ? '<div class="media-dropzone-file mono">' + esc(alignFileName) + '</div>' : '') +
        '<input id="media-align-file" class="media-drop-input" type="file" accept="audio/*,.wav,.mp3,.flac">' +
        '</div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('alignTextLabel')) + '</span></div>' +
        '<textarea id="media-align-text" rows="2" placeholder="' + esc(t('alignTextPlaceholder')) + '">' + esc(mediaState.alignText) + '</textarea></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('alignLangLabel')) + '</span></div>' +
        '<input id="media-align-lang" type="text" value="' + esc(mediaState.alignLang || 'Chinese') + '" placeholder="Chinese / English">' +
        '<div class="preset-chips-row"><span class="muted">' + esc(t('ttsLangPresetsLabel')) + '</span>' + alignLangChips + '</div></div>' +
        '<div class="media-actions-row">' +
        '<button id="media-align-mic-btn" class="btn btn-sm' + (mediaState.alignRecording ? ' btn-danger is-recording' : '') + '" type="button"' +
        (mediaState.alignBusy || !loaded ? ' disabled' : '') + '>' +
        esc(mediaState.alignRecording ? t('alignMicStop', { sec: mediaState.alignRecClock }) : t('asrMicStart')) + '</button>' +
        '<button id="media-align-run" class="btn btn-primary btn-sm" type="button"' + (mediaState.alignBusy || !loaded ? ' disabled' : '') + '>' +
        esc(t(mediaState.alignBusy ? 'alignRunning' : 'alignRunBtn')) + '</button></div>';
      html += mediaDeckOutput(mediaState.alignError || mediaState.alignAudioUrl || mediaState.alignResult);
      if (mediaState.alignError) {
        html += '<div class="config-banner err">' + (typeof mediaState.alignError === 'string' ? esc(mediaState.alignError) : renderFriendlyErrorHtml(mediaState.alignError)) + '</div>';
      }
      if (mediaState.alignAudioUrl) {
        html += '<audio id="align-audio-player" controls src="' + esc(mediaState.alignAudioUrl) + '" style="width:100%;"></audio>';
      }
      if (mediaState.alignResult) {
        const items = Array.isArray(mediaState.alignResult.items) ? mediaState.alignResult.items : [];
        html += '<div class="media-result-box">' +
          '<div class="media-result-head"><strong>' + esc(t('alignResultTitle')) + '</strong>' +
          '<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">' +
          '<span class="muted mono">count=' + items.length + ' · lang=' + esc(mediaState.alignResult.language || '-') + ' · ' + esc(mediaState.alignResult.duration_ms || 0) + ' ms</span>' +
          '<button id="media-align-dl-json" class="btn btn-xs" type="button">' + esc(t('alignDownloadJson')) + '</button>' +
          '<button id="media-align-dl-srt" class="btn btn-xs" type="button">' + esc(t('alignDownloadSrt')) + '</button>' +
          '</div></div>';
        if (!items.length) {
          html += '<div class="muted">' + esc(t('alignEmptyItems')) + '</div>';
        } else {
          html += '<div class="align-chips">' +
            items.map((it, idx) =>
              '<button type="button" class="align-chip' + (mediaState.alignActiveIdx === idx ? ' is-active' : '') +
              '" data-align-idx="' + idx + '" data-start-ms="' + esc(it.start_ms) + '" data-end-ms="' + esc(it.end_ms) +
              '" title="' + esc(it.start_ms + 'ms - ' + it.end_ms + 'ms') + '">' +
              '<span class="align-chip-word">' + esc(it.text) + '</span>' +
              '<span class="align-chip-ms mono">' + esc((Number(it.start_ms) / 1000).toFixed(2)) + 's</span>' +
              '</button>'
            ).join('') +
            '</div>' +
            '<div class="req-table-wrap"><table class="req-table"><thead><tr>' +
            '<th class="num">#</th><th>' + esc(t('alignColWord')) + '</th><th class="num">' + esc(t('alignColStart')) + '</th><th class="num">' + esc(t('alignColEnd')) + '</th><th class="num">' + esc(t('alignColDur')) + '</th>' +
            '</tr></thead><tbody>' +
            items.map((it, idx) =>
              '<tr><td class="num mono">' + (idx + 1) + '</td><td>' + esc(it.text) + '</td><td class="num mono">' +
              esc(it.start_ms) + ' ms</td><td class="num mono">' + esc(it.end_ms) + ' ms</td><td class="num mono">' +
              esc(Math.max(0, Number(it.end_ms) - Number(it.start_ms))) + ' ms</td></tr>'
            ).join('') +
            '</tbody></table></div>';
        }
        html += '</div>';
      }
      html += '</section></div>';
      body.innerHTML = html;
      return;
    }

    if (mediaState.tab === 'tts') {
      const loaded = Boolean(mods.tts);
      const vox = isVoxCpmTts();
      let html = '';
      if (!loaded) {
        html += '<div class="config-banner warn">' + esc(t('ttsNotLoadedHint')) + '</div>';
      }
      const speakerChips = TTS_SPEAKER_PRESETS.map((sp) =>
        '<button type="button" class="btn btn-xs preset-chip' + (mediaState.ttsVoice === sp ? ' btn-active' : '') +
        '" data-tts-voice="' + esc(sp) + '">' + esc(sp) + '</button>'
      ).join('');
      const langChips = TTS_LANG_PRESETS.map((lg) =>
        '<button type="button" class="btn btn-xs preset-chip' + (mediaState.ttsLang === lg ? ' btn-active' : '') +
        '" data-tts-lang="' + esc(lg) + '">' + esc(lg) + '</button>'
      ).join('');
      const speakerOpts = TTS_SPEAKER_PRESETS.map((sp) => '<option value="' + esc(sp) + '">').join('');
      const langOpts = TTS_LANG_PRESETS.map((lg) => '<option value="' + esc(lg) + '">').join('');
      const refFileName = mediaState.ttsRefFile ? mediaState.ttsRefFile.name : '';
      const refAudioField =
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsRefAudioLabel')) + '</span></div>' +
        '<input id="media-tts-ref-file" type="file" accept="audio/*,.wav,.mp3,.flac">' +
        (refFileName
          ? '<div class="muted mono" style="margin-top:4px;">' + esc(t('ttsRefSelected')) + esc(refFileName) +
            ' <button id="media-tts-ref-clear" class="btn btn-xs btn-ghost" type="button">' + esc(t('ttsRefClear')) + '</button></div>' +
            (mediaState.ttsRefAudioUrl
              ? '<audio data-tts-ref-audio controls src="' + esc(mediaState.ttsRefAudioUrl) + '" style="width:100%;margin-top:6px;"></audio>'
              : '')
          : '') +
        '</div>';
      const formatField =
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsFormatLabel')) + '</span></div>' +
        '<select id="media-tts-format"><option value="wav"' + (mediaState.ttsFormat === 'wav' ? ' selected' : '') +
        '>wav (PCM16)</option><option value="pcm"' + (mediaState.ttsFormat === 'pcm' ? ' selected' : '') +
        '>pcm (raw PCM16, model sample rate)</option></select></div>';
      const actionsRow =
        '<div class="media-actions-row">' +
        '<button id="media-tts-run" class="btn btn-primary btn-sm" type="button"' + (mediaState.ttsBusy || !loaded ? ' disabled' : '') + '>' +
        esc(t(mediaState.ttsBusy ? 'ttsRunning' : 'ttsRunBtn')) + '</button></div>';

      if (vox) {
        html += mediaDeckStart() +
          '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsTextLabel')) + '</span></div>' +
          '<textarea id="media-tts-text" rows="3" placeholder="Hello, welcome to Aila local inference!">' + esc(mediaState.ttsText) + '</textarea></div>' +
          actionsRow +
          '<div class="config-grid">' +
          refAudioField +
          '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsVoxRefTextLabel')) + '</span></div>' +
          '<input id="media-tts-ref-text" type="text" value="' + esc(mediaState.ttsRefText) + '" placeholder=""></div>' +
          '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsVoxInstructLabel')) + '</span></div>' +
          '<input id="media-tts-instruct" type="text" value="' + esc(mediaState.ttsInstruct) + '" placeholder="slightly faster, cheerful tone"></div>' +
          '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsSeedLabel')) + '</span></div>' +
          '<input id="media-tts-seed" type="number" min="0" max="4294967295" step="1" value="' + esc(mediaState.ttsSeed) + '" placeholder="random"></div>' +
          formatField +
          '</div>' +
          '<div class="config-banner">' + esc(t('ttsVoxHint')) + '</div>' +
          '<details class="tts-adv-details"><summary>' + esc(t('ttsVoxAdvanced')) + '</summary>' +
          '<div class="config-grid" style="margin-top:8px;">' +
          '<div class="config-field"><div class="config-field-head"><span>inference_timesteps</span></div>' +
          '<input id="media-tts-timesteps" type="number" min="1" max="100" step="1" value="' + esc(mediaState.ttsTimesteps) + '" placeholder="10"></div>' +
          '<div class="config-field"><div class="config-field-head"><span>cfg_value</span></div>' +
          '<input id="media-tts-cfg" type="number" min="0.1" max="10" step="0.1" value="' + esc(mediaState.ttsCfg) + '" placeholder="2.0"></div>' +
          '<div class="config-field"><div class="config-field-head"><span>max_patches</span></div>' +
          '<input id="media-tts-max-patches" type="number" min="0" max="2000" step="1" value="' + esc(mediaState.ttsMaxPatches) + '" placeholder="auto"></div>' +
          '</div></details>';
      } else {
      html += mediaDeckStart() +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsTextLabel')) + '</span></div>' +
        '<textarea id="media-tts-text" rows="3" placeholder="Hello, welcome to Aila local inference!">' + esc(mediaState.ttsText) + '</textarea></div>' +
        actionsRow +
        '<div class="config-grid">' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsVoiceLabel')) + '</span></div>' +
        '<input id="media-tts-voice" type="text" list="tts-speaker-presets" value="' + esc(mediaState.ttsVoice) + '" placeholder="e.g. vivian">' +
        '<datalist id="tts-speaker-presets">' + speakerOpts + '</datalist>' +
        '<div class="preset-chips-row"><span class="muted">' + esc(t('ttsSpeakerPresetsLabel')) + '</span>' + speakerChips + '</div></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsLanguageLabel')) + '</span></div>' +
        '<input id="media-tts-lang" type="text" list="tts-lang-presets" value="' + esc(mediaState.ttsLang) + '" placeholder="e.g. Chinese / English">' +
        '<datalist id="tts-lang-presets">' + langOpts + '</datalist>' +
        '<div class="preset-chips-row"><span class="muted">' + esc(t('ttsLangPresetsLabel')) + '</span>' + langChips + '</div></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsInstructLabel')) + '</span></div>' +
        '<input id="media-tts-instruct" type="text" value="' + esc(mediaState.ttsInstruct) + '" placeholder=""></div>' +
        formatField +
        refAudioField +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsRefTextLabel')) + '</span></div>' +
        '<input id="media-tts-ref-text" type="text" value="' + esc(mediaState.ttsRefText) + '" placeholder=""></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsCloneModeLabel')) + '</span></div>' +
        '<select id="media-tts-clone-mode">' +
        '<option value="0"' + (mediaState.ttsCloneMode === '0' ? ' selected' : '') + '>' + esc(t('ttsCloneModeAuto')) + '</option>' +
        '<option value="1"' + (mediaState.ttsCloneMode === '1' ? ' selected' : '') + '>' + esc(t('ttsCloneModeIcl')) + '</option>' +
        '<option value="2"' + (mediaState.ttsCloneMode === '2' ? ' selected' : '') + '>' + esc(t('ttsCloneModeXvec')) + '</option>' +
        '</select></div>' +
        '</div>' +
        '<details class="tts-adv-details"><summary>' + esc(t('ttsAdvancedSampling')) + '</summary>' +
        '<div class="config-grid" style="margin-top:8px;">' +
        '<div class="config-field"><div class="config-field-head"><span>temperature</span></div>' +
        '<input id="media-tts-temp" type="number" min="0" max="2" step="0.05" value="' + esc(mediaState.ttsTemp) + '" placeholder="default"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>top_p</span></div>' +
        '<input id="media-tts-top-p" type="number" min="0.05" max="1" step="0.05" value="' + esc(mediaState.ttsTopP) + '" placeholder="default"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>top_k</span></div>' +
        '<input id="media-tts-top-k" type="number" min="0" max="10000" step="1" value="' + esc(mediaState.ttsTopK) + '" placeholder="default"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>repetition_penalty</span></div>' +
        '<input id="media-tts-rep" type="number" min="0.1" max="10" step="0.05" value="' + esc(mediaState.ttsRepPenalty) + '" placeholder="default"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>max_tokens</span></div>' +
        '<input id="media-tts-max-tokens" type="number" min="1" max="32768" step="16" value="' + esc(mediaState.ttsMaxTokens) + '" placeholder="default"></div>' +
        '<div class="config-field"><div class="config-field-head"><span>' + esc(t('ttsSeedLabel')) + '</span></div>' +
        '<input id="media-tts-seed" type="number" min="0" max="4294967295" step="1" value="' + esc(mediaState.ttsSeed) + '" placeholder="random"></div>' +
        '</div></details>';
      }
      html += mediaDeckOutput(mediaState.ttsError || mediaState.ttsAudioUrl);
      if (mediaState.ttsError) {
        html += '<div class="config-banner err">' + (typeof mediaState.ttsError === 'string' ? esc(mediaState.ttsError) : renderFriendlyErrorHtml(mediaState.ttsError)) + '</div>';
      }
      if (mediaState.ttsAudioUrl) {
        const outputFormat = mediaState.ttsOutputFormat || 'wav';
        html += '<div class="media-result-box">' +
          '<div class="media-result-head"><span class="muted mono">' + esc(mediaState.ttsDurationMs) + ' ms</span>' +
          '<a class="btn btn-sm" href="' + esc(mediaState.ttsAudioUrl) + '" download="aila_tts.' + esc(outputFormat) + '">' + esc(t('ttsDownloadWav')) + '</a></div>' +
          (outputFormat === 'wav' ? '<audio controls src="' + esc(mediaState.ttsAudioUrl) + '" style="width:100%;margin-top:8px;"></audio>' : '') +
          '</div>';
      }
      html += '</section></div>';
      body.innerHTML = html;
      return;
    }

    // YOLO tab
    const loaded = Boolean(mods.yolo);
    let html = '';
    if (!loaded) {
      html += '<div class="config-banner warn">' + esc(t('yoloNotLoadedHint')) + '</div>';
    }
    const yoloFileName = mediaState.yoloFile ? mediaState.yoloFile.name : '';
    html += mediaDeckStart() +
      '<div id="media-yolo-dropzone" class="media-dropzone" tabindex="0">' +
      '<div>' + esc(t('yoloDropHint')) + '</div>' +
      (yoloFileName ? '<div class="media-dropzone-file mono">' + esc(yoloFileName) + '</div>' : '') +
      '<input id="media-yolo-file" class="media-drop-input" type="file" accept="image/*">' +
      '</div>' +
      '<div class="config-grid">' +
      '<div class="config-field"><div class="config-field-head"><span>' + esc(t('yoloConfLabel')) + '</span><span id="yolo-conf-val" class="mono">' +
      esc(Number(mediaState.yoloConf || 0.25).toFixed(2)) + '</span></div>' +
      '<input id="media-yolo-conf" type="range" min="0.05" max="0.95" step="0.05" value="' + esc(mediaState.yoloConf || '0.25') + '"></div>' +
      '<div class="config-field"><div class="config-field-head"><span>' + esc(t('yoloMaxDetLabel')) + '</span></div>' +
      '<input id="media-yolo-max" type="number" min="1" max="300" value="' + esc(mediaState.yoloMaxDet || '100') + '"></div>' +
      '</div>' +
      '<div class="media-actions-row">' +
      '<button id="media-yolo-run" class="btn btn-primary btn-sm" type="button"' + (mediaState.yoloBusy || !loaded ? ' disabled' : '') + '>' +
      esc(t(mediaState.yoloBusy ? 'yoloRunning' : 'yoloRunBtn')) + '</button>' +
      (mediaState.yoloImageUrl
        ? '<button id="media-yolo-download" class="btn btn-sm" type="button">' + esc(t('yoloDownloadPng')) + '</button>'
        : '') +
      '</div>';
    html += mediaDeckOutput(mediaState.yoloError || mediaState.yoloImageUrl || Array.isArray(mediaState.yoloDetections));
    if (mediaState.yoloError) {
      html += '<div class="config-banner err">' + (typeof mediaState.yoloError === 'string' ? esc(mediaState.yoloError) : renderFriendlyErrorHtml(mediaState.yoloError)) + '</div>';
    }
    if (mediaState.yoloImageUrl) {
      const yoloLabel = formatYoloCanvasLabel(mediaState.yoloDetections);
      html += '<div class="yolo-canvas-wrap"><canvas id="yolo-preview-canvas" role="img" aria-label="' +
        esc(yoloLabel) + '">' + esc(yoloLabel) + '</canvas></div>';
    }
    if (Array.isArray(mediaState.yoloDetections)) {
      if (!mediaState.yoloDetections.length) {
        html += '<div class="muted">' + esc(t('yoloEmptyDetections')) + ' (' + esc(mediaState.yoloDurationMs) + ' ms)</div>';
      } else {
        html += '<div class="muted mono" style="font-size:12px;">count=' + mediaState.yoloDetections.length + ' · ' + mediaState.yoloDurationMs + ' ms</div>' +
          '<div class="req-table-wrap"><table class="req-table"><thead><tr>' +
          '<th>' + esc(t('yoloColClass')) + '</th><th class="num">' + esc(t('yoloColConf')) + '</th><th class="num">' + esc(t('yoloColBox')) + '</th>' +
          '</tr></thead><tbody>' +
          mediaState.yoloDetections.map((d) =>
            '<tr><td>' + esc(d.class_name) + ' (' + esc(d.class_id) + ')</td><td class="num">' +
            esc((Number(d.confidence) * 100).toFixed(1) + '%') + '</td><td class="num">[' +
            esc([d.x1, d.y1, d.x2, d.y2].map((v) => Number(v).toFixed(1)).join(', ')) + ']</td></tr>'
          ).join('') +
          '</tbody></table></div>';
      }
    }
    html += '</section></div>';
    body.innerHTML = html;
    if (mediaState.yoloImageUrl) {
      renderYoloCanvas(mediaState.yoloImageUrl, mediaState.yoloDetections);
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
    captureMediaInputsBeforeRender();
    const fileInput = $('media-asr-file');
    const file = (fileInput && fileInput.files && fileInput.files[0]) || mediaState.asrFile;
    if (!file) {
      mediaState.asrError = 'Please select an audio file first.';
      renderMediaLab(true);
      return;
    }
    mediaState.asrFile = file;
    const fd = new FormData();
    fd.append('file', file, file.name || 'audio.wav');
    const lang = (mediaState.asrLang || '').trim();
    const prompt = (mediaState.asrPrompt || '').trim();
    const seg = (mediaState.asrSeg || '').trim();
    if (lang) fd.append('language', lang);
    if (prompt) fd.append('prompt', prompt);
    if (seg) fd.append('segment_sec', seg);
    fd.append('past_text_conditioning', mediaState.asrPastCond ? '1' : '0');

    mediaState.asrBusy = true;
    mediaState.asrError = '';
    renderMediaLab();
    try {
      const resp = await doFetch('/v1/audio/transcriptions', { method: 'POST', body: fd });
      if (!resp.ok) throw await buildErrorFromResponse(resp, 'asr');
      const data = await resp.json();
      mediaState.asrResult = data;
    } catch (err) {
      mediaState.asrError = errorToInfo(err, 'asr');
    } finally {
      mediaState.asrBusy = false;
      renderMediaLab(true);
    }
  }

  async function toggleAsrLabMic() {
    captureMediaInputsBeforeRender();
    if (mediaState.asrRecorder && mediaState.asrRecorder.isRecording()) {
      try {
        const res = await mediaState.asrRecorder.stop();
        mediaState.asrRecording = false;
        if (res && res.file) {
          mediaState.asrFile = res.file;
          await runAsrLab();
          return;
        }
      } catch (err) {
        mediaState.asrRecording = false;
        mediaState.asrError = t('micPermissionErr', { err: err.message || String(err) });
      }
      renderMediaLab();
      return;
    }
    mediaState.asrError = '';
    mediaState.asrRecClock = '00:00';
    mediaState.asrRecorder = createAudioRecorder({
      onTick(_ms, clockStr) {
        mediaState.asrRecClock = clockStr;
        const btn = $('media-asr-mic-btn');
        if (btn) btn.textContent = t('asrMicStop', { sec: clockStr });
      },
    });
    try {
      await mediaState.asrRecorder.start();
      mediaState.asrRecording = true;
      renderMediaLab();
    } catch (err) {
      mediaState.asrRecording = false;
      mediaState.asrError = t('micPermissionErr', { err: err.message || String(err) });
      renderMediaLab();
    }
  }

  function cancelAlignRequest() {
    mediaState.alignReqSeq += 1;
    if (mediaState.alignAbortCtrl) {
      try { mediaState.alignAbortCtrl.abort(); } catch { /* ignore */ }
      mediaState.alignAbortCtrl = null;
    }
    mediaState.alignBusy = false;
  }

  function setAlignAudioFile(file) {
    if (!file) return;
    cancelAlignRequest();
    mediaState.alignFile = file;
    mediaState.alignError = '';
    mediaState.alignResult = null;
    mediaState.alignActiveIdx = -1;
    if (mediaState.alignAudioUrl) URL.revokeObjectURL(mediaState.alignAudioUrl);
    mediaState.alignAudioUrl = URL.createObjectURL(file);
    renderMediaLab(true);
  }

  function formatSrtTime(ms) {
    const total = Math.max(0, Math.round(Number(ms) || 0));
    const hh = String(Math.floor(total / 3600000)).padStart(2, '0');
    const mm = String(Math.floor((total % 3600000) / 60000)).padStart(2, '0');
    const ss = String(Math.floor((total % 60000) / 1000)).padStart(2, '0');
    const mmm = String(total % 1000).padStart(3, '0');
    return hh + ':' + mm + ':' + ss + ',' + mmm;
  }

  function buildAlignmentSrt(items) {
    return (items || []).map((it, idx) =>
      String(idx + 1) + '\n' +
      formatSrtTime(it.start_ms) + ' --> ' + formatSrtTime(Math.max(it.end_ms, it.start_ms + 1)) + '\n' +
      String(it.text || '') + '\n'
    ).join('\n');
  }

  async function runAlignLab() {
    captureMediaInputsBeforeRender();
    const fileInput = $('media-align-file');
    const file = (fileInput && fileInput.files && fileInput.files[0]) || mediaState.alignFile;
    if (!file) {
      mediaState.alignError = 'Please select an audio file first.';
      renderMediaLab(true);
      return;
    }
    const text = (mediaState.alignText || '').trim();
    if (!text) {
      mediaState.alignError = 'Please enter transcript text to align.';
      renderMediaLab(true);
      return;
    }
    mediaState.alignFile = file;
    if (!mediaState.alignAudioUrl) {
      mediaState.alignAudioUrl = URL.createObjectURL(file);
    }
    const fd = new FormData();
    fd.append('file', file, file.name || 'audio.wav');
    fd.append('text', text);
    const lang = (mediaState.alignLang || 'Chinese').trim();
    if (lang) fd.append('language', lang);

    if (mediaState.alignAbortCtrl) {
      try { mediaState.alignAbortCtrl.abort(); } catch { /* ignore */ }
    }
    const reqSeq = ++mediaState.alignReqSeq;
    const ctrl = typeof AbortController === 'function' ? new AbortController() : null;
    mediaState.alignAbortCtrl = ctrl;
    mediaState.alignBusy = true;
    mediaState.alignError = '';
    mediaState.alignActiveIdx = -1;
    renderMediaLab();
    try {
      const fetchInit = { method: 'POST', body: fd };
      if (ctrl) fetchInit.signal = ctrl.signal;
      const resp = await doFetch('/v1/audio/alignments', fetchInit);
      if (reqSeq !== mediaState.alignReqSeq) return;
      if (!resp.ok) throw await buildErrorFromResponse(resp, 'align');
      const data = await resp.json();
      if (reqSeq !== mediaState.alignReqSeq) return;
      mediaState.alignResult = data;
    } catch (err) {
      if (reqSeq !== mediaState.alignReqSeq || (err && err.name === 'AbortError')) return;
      mediaState.alignError = errorToInfo(err, 'align');
    } finally {
      if (reqSeq === mediaState.alignReqSeq) {
        mediaState.alignAbortCtrl = null;
        mediaState.alignBusy = false;
        renderMediaLab(true);
      }
    }
  }

  async function toggleAlignLabMic() {
    captureMediaInputsBeforeRender();
    if (mediaState.alignRecorder && mediaState.alignRecorder.isRecording()) {
      try {
        const res = await mediaState.alignRecorder.stop();
        mediaState.alignRecording = false;
        if (res && res.file) {
          setAlignAudioFile(res.file);
          return;
        }
      } catch (err) {
        mediaState.alignRecording = false;
        mediaState.alignError = t('micPermissionErr', { err: err.message || String(err) });
      }
      renderMediaLab();
      return;
    }
    mediaState.alignError = '';
    mediaState.alignRecClock = '00:00';
    mediaState.alignRecorder = createAudioRecorder({
      onTick(_ms, clockStr) {
        mediaState.alignRecClock = clockStr;
        const btn = $('media-align-mic-btn');
        if (btn) btn.textContent = t('alignMicStop', { sec: clockStr });
      },
    });
    try {
      await mediaState.alignRecorder.start();
      mediaState.alignRecording = true;
      renderMediaLab();
    } catch (err) {
      mediaState.alignRecording = false;
      mediaState.alignError = t('micPermissionErr', { err: err.message || String(err) });
      renderMediaLab();
    }
  }

  async function runTtsLab() {
    if (mediaState.ttsBusy) return;
    captureMediaInputsBeforeRender();
    const text = (mediaState.ttsText || '').trim();
    if (!text) {
      mediaState.ttsError = 'Please enter text to synthesize.';
      renderMediaLab();
      return;
    }
    const format = mediaState.ttsFormat || 'wav';
    const payload = { input: text, response_format: format };
    const voice = (mediaState.ttsVoice || '').trim();
    const instruct = (mediaState.ttsInstruct || '').trim();
    const lang = (mediaState.ttsLang || '').trim();
    const refText = (mediaState.ttsRefText || '').trim();
    const vox = isVoxCpmTts();
    if (!vox && voice) payload.voice = voice;
    if (instruct) payload.instruct = instruct;
    if (!vox && lang) payload.language = lang;
    if (refText) payload.reference_text = refText;
    const maybeAddNum = (raw, key, isInt) => {
      const s = String(raw || '').trim();
      if (!s) return;
      const v = isInt ? parseInt(s, 10) : parseFloat(s);
      if (Number.isFinite(v)) payload[key] = v;
    };
    if (vox) {
      maybeAddNum(mediaState.ttsTimesteps, 'inference_timesteps', true);
      maybeAddNum(mediaState.ttsCfg, 'cfg_value', false);
      maybeAddNum(mediaState.ttsMaxPatches, 'max_patches', true);
    } else {
      const cloneMode = Number(mediaState.ttsCloneMode || '0');
      if (Number.isInteger(cloneMode) && cloneMode >= 0 && cloneMode <= 2 && cloneMode !== 0) {
        payload.voice_clone_mode = cloneMode;
      }
      maybeAddNum(mediaState.ttsTemp, 'temperature', false);
      maybeAddNum(mediaState.ttsTopP, 'top_p', false);
      maybeAddNum(mediaState.ttsTopK, 'top_k', true);
      maybeAddNum(mediaState.ttsRepPenalty, 'repetition_penalty', false);
      maybeAddNum(mediaState.ttsMaxTokens, 'max_tokens', true);
    }
    const seed = parseInt(String(mediaState.ttsSeed || '').trim(), 10);
    if (Number.isFinite(seed) && seed >= 0) payload.seed = seed;

    const refFile = mediaState.ttsRefFile ||
      ($('media-tts-ref-file') && $('media-tts-ref-file').files && $('media-tts-ref-file').files[0]);
    if (refFile) {
      mediaState.ttsRefFile = refFile;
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
      if (refFile) {
        payload.reference_audio_base64 = await readFileAsBase64(refFile);
        const dot = (refFile.name || '').lastIndexOf('.');
        if (dot >= 0) payload.reference_audio_ext = refFile.name.slice(dot);
      }
      const resp = await doFetch('/v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        throw await buildErrorFromResponse(resp, 'tts');
      }
      const blob = await resp.blob();
      if (mediaState.ttsAudioUrl) {
        URL.revokeObjectURL(mediaState.ttsAudioUrl);
      }
      mediaState.ttsAudioUrl = URL.createObjectURL(blob);
      mediaState.ttsOutputFormat = format;
      mediaState.ttsDurationMs = Math.round(performance.now() - t0);
    } catch (err) {
      mediaState.ttsError = errorToInfo(err, 'tts');
    } finally {
      mediaState.ttsBusy = false;
      renderMediaLab(true);
    }
  }

  function cancelYoloRequest() {
    mediaState.yoloReqSeq += 1;
    if (mediaState.yoloAbortCtrl) {
      try { mediaState.yoloAbortCtrl.abort(); } catch { /* ignore */ }
      mediaState.yoloAbortCtrl = null;
    }
    mediaState.yoloBusy = false;
  }

  function setYoloPreviewFile(file) {
    if (!file) return;
    cancelYoloRequest();
    mediaState.yoloFile = file;
    mediaState.yoloError = '';
    mediaState.yoloDetections = null;
    if (mediaState.yoloImageUrl) URL.revokeObjectURL(mediaState.yoloImageUrl);
    mediaState.yoloImageUrl = URL.createObjectURL(file);
    renderMediaLab(true);
  }

  async function runYoloLab() {
    captureMediaInputsBeforeRender();
    const fileInput = $('media-yolo-file');
    const file = (fileInput && fileInput.files && fileInput.files[0]) || mediaState.yoloFile;
    if (!file) {
      mediaState.yoloError = 'Please select an image file first.';
      renderMediaLab();
      return;
    }
    mediaState.yoloFile = file;
    const conf = mediaState.yoloConf || '0.25';
    const maxDet = mediaState.yoloMaxDet || '100';
    const fd = new FormData();
    fd.append('image', file, file.name || 'image.png');
    fd.append('confidence', conf);
    fd.append('max_detections', maxDet);

    if (mediaState.yoloAbortCtrl) {
      try { mediaState.yoloAbortCtrl.abort(); } catch { /* ignore */ }
    }
    const reqSeq = ++mediaState.yoloReqSeq;
    const ctrl = typeof AbortController === 'function' ? new AbortController() : null;
    mediaState.yoloAbortCtrl = ctrl;
    if (mediaState.yoloImageUrl) URL.revokeObjectURL(mediaState.yoloImageUrl);
    mediaState.yoloImageUrl = URL.createObjectURL(file);
    mediaState.yoloBusy = true;
    mediaState.yoloError = '';
    mediaState.yoloDetections = null;
    renderMediaLab();
    try {
      const fetchInit = { method: 'POST', body: fd };
      if (ctrl) fetchInit.signal = ctrl.signal;
      const resp = await doFetch('/v1/vision/detections', fetchInit);
      if (reqSeq !== mediaState.yoloReqSeq) return;
      if (!resp.ok) throw await buildErrorFromResponse(resp, 'yolo');
      const data = await resp.json();
      if (reqSeq !== mediaState.yoloReqSeq) return;
      mediaState.yoloDetections = Array.isArray(data.detections) ? data.detections : [];
      mediaState.yoloDurationMs = Number(data.duration_ms) || 0;
    } catch (err) {
      if (reqSeq !== mediaState.yoloReqSeq || (err && err.name === 'AbortError')) return;
      mediaState.yoloError = errorToInfo(err, 'yolo');
    } finally {
      if (reqSeq === mediaState.yoloReqSeq) {
        mediaState.yoloAbortCtrl = null;
        mediaState.yoloBusy = false;
        renderMediaLab(true);
      }
    }
  }

  function downloadYoloAnnotatedPng() {
    const canvas = $('yolo-preview-canvas');
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'aila_yolo_annotated.png';
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast(t('toastYoloDownloaded'), 'ok');
    }, 'image/png');
  }

  function openMediaModal(open) {
    const modal = $('media-modal');
    if (!modal) return;
    modal.classList.toggle('hidden', !open);
    if (open) {
      renderMediaLab();
    } else {
      if (typeof modal.querySelectorAll === 'function') {
        for (const audio of modal.querySelectorAll('audio')) {
          if (audio && typeof audio.pause === 'function') {
            try { audio.pause(); } catch { /* ignore */ }
          }
        }
      }
      if (mediaState.asrRecorder && mediaState.asrRecorder.isRecording()) {
        mediaState.asrRecorder.cancel();
        mediaState.asrRecording = false;
      }
      if (mediaState.alignRecorder && mediaState.alignRecorder.isRecording()) {
        mediaState.alignRecorder.cancel();
        mediaState.alignRecording = false;
      }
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
    const mediaTabs = $('media-modal')?.querySelector('.media-tabs');
    mediaTabs?.addEventListener('keydown', (event) => {
      const tabs = Array.from(mediaTabs.querySelectorAll('[role="tab"]'));
      const current = tabs.indexOf(event.target);
      if (current < 0) return;
      let next;
      if (event.key === 'ArrowRight') next = (current + 1) % tabs.length;
      else if (event.key === 'ArrowLeft') next = (current + tabs.length - 1) % tabs.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = tabs.length - 1;
      else return;
      event.preventDefault();
      tabs[next].focus();
      tabs[next].click();
    });
    if ($('logs-level-filter')) $('logs-level-filter').addEventListener('change', renderLogsModal);
    if ($('logs-source-filter')) $('logs-source-filter').addEventListener('change', renderLogsModal);
    if ($('logs-search-input')) $('logs-search-input').addEventListener('input', renderLogsModal);
    if ($('logs-body')) {
      $('logs-body').addEventListener('scroll', () => {
        const b = $('logs-body');
        if (!b) return;
        logState.autoScroll = (b.scrollHeight - b.scrollTop - b.clientHeight) < 24;
      });
    }
    if ($('logs-bottom-btn')) {
      $('logs-bottom-btn').addEventListener('click', () => {
        const b = $('logs-body');
        if (b) { logState.autoScroll = true; b.scrollTop = b.scrollHeight; }
      });
    }
    if ($('logs-clear-btn')) {
      $('logs-clear-btn').addEventListener('click', () => {
        logState.clearedBeforeSeq = logState.latestSeq;
        renderLogsModal({ forceFull: true });
      });
    }
    if ($('logs-copy-btn')) {
      $('logs-copy-btn').addEventListener('click', async () => {
        const b = $('logs-body');
        if (!b) return;
        const lines = Array.from(b.querySelectorAll('.log-line')).map((el) => el.textContent).join('\n');
        const ok = await copyTextToClipboard(lines);
        if (ok) {
          $('logs-copy-btn').textContent = t('copied');
          showToast(t('toastCopiedLogs'), 'ok');
          setTimeout(() => { $('logs-copy-btn').textContent = t('copy'); }, 1200);
        } else {
          showToast(t('toastCopyFailed'), 'err');
        }
      });
    }

    if ($('media-btn')) $('media-btn').addEventListener('click', () => openMediaModal(true));
    if ($('media-quick-bar')) {
      $('media-quick-bar').addEventListener('click', (e) => {
        const qbtn = e.target.closest('.media-quick-btn[data-media-tab]');
        if (qbtn) {
          window.AilaExtras.openMediaTab(qbtn.dataset.mediaTab);
        }
      });
    }
    if ($('media-close-btn')) $('media-close-btn').addEventListener('click', () => openMediaModal(false));
    if ($('media-modal')) {
      $('media-modal').addEventListener('click', (e) => {
        if (e.target === $('media-modal')) openMediaModal(false);
      });
      $('media-modal').addEventListener('click', (e) => {
        const tabBtn = e.target.closest('.media-tab-btn');
        if (tabBtn) {
          captureMediaInputsBeforeRender();
          mediaState.tab = tabBtn.dataset.mediaTab || 'asr';
          renderMediaLab();
          return;
        }
        const voiceChip = e.target.closest('[data-tts-voice]');
        if (voiceChip) {
          captureMediaInputsBeforeRender();
          mediaState.ttsVoice = voiceChip.dataset.ttsVoice || '';
          renderMediaLab();
          return;
        }
        const langChip = e.target.closest('[data-tts-lang]');
        if (langChip) {
          captureMediaInputsBeforeRender();
          mediaState.ttsLang = langChip.dataset.ttsLang || '';
          renderMediaLab();
          return;
        }
        const alignLangChip = e.target.closest('[data-align-lang]');
        if (alignLangChip) {
          captureMediaInputsBeforeRender();
          mediaState.alignLang = alignLangChip.dataset.alignLang || 'Chinese';
          renderMediaLab();
          return;
        }
        const alignChip = e.target.closest('.align-chip[data-start-ms]');
        if (alignChip) {
          const idx = Number(alignChip.dataset.alignIdx);
          const startMs = Number(alignChip.dataset.startMs) || 0;
          mediaState.alignActiveIdx = Number.isInteger(idx) ? idx : -1;
          for (const el of document.querySelectorAll('.align-chip')) {
            el.classList.toggle('is-active', Number(el.dataset.alignIdx) === mediaState.alignActiveIdx);
          }
          const player = $('align-audio-player');
          if (player) {
            player.currentTime = Math.max(0, startMs / 1000);
            player.play().catch(() => {});
          }
          return;
        }
        if (e.target.closest('#media-asr-to-align')) {
          captureMediaInputsBeforeRender();
          cancelAlignRequest();
          if (mediaState.asrFile) {
            mediaState.alignFile = mediaState.asrFile;
            if (mediaState.alignAudioUrl) URL.revokeObjectURL(mediaState.alignAudioUrl);
            mediaState.alignAudioUrl = URL.createObjectURL(mediaState.asrFile);
          }
          if (mediaState.asrResult && mediaState.asrResult.text) {
            mediaState.alignText = mediaState.asrResult.text;
          }
          if (mediaState.asrResult && mediaState.asrResult.language) {
            mediaState.alignLang = mediaState.asrResult.language;
          }
          mediaState.alignResult = null;
          mediaState.alignError = '';
          mediaState.tab = 'align';
          renderMediaLab();
          return;
        }
        if (e.target.closest('#media-align-dl-json') && mediaState.alignResult) {
          downloadTextFile('aila_alignment.json', JSON.stringify(mediaState.alignResult, null, 2), 'application/json;charset=utf-8');
          showToast(t('toastAlignExported'), 'ok');
          return;
        }
        if (e.target.closest('#media-align-dl-srt') && mediaState.alignResult) {
          downloadTextFile('aila_alignment.srt', buildAlignmentSrt(mediaState.alignResult.items), 'text/plain;charset=utf-8');
          showToast(t('toastAlignExported'), 'ok');
          return;
        }
        if (e.target.closest('#media-asr-mic-btn')) { toggleAsrLabMic(); return; }
        if (e.target.closest('#media-asr-run')) { runAsrLab(); return; }
        if (e.target.closest('#media-align-mic-btn')) { toggleAlignLabMic(); return; }
        if (e.target.closest('#media-align-run')) { runAlignLab(); return; }
        if (e.target.closest('#media-tts-ref-clear')) {
          captureMediaInputsBeforeRender();
          mediaState.ttsRefFile = null;
          if (mediaState.ttsRefAudioUrl) URL.revokeObjectURL(mediaState.ttsRefAudioUrl);
          mediaState.ttsRefAudioUrl = '';
          renderMediaLab();
          return;
        }
        if (e.target.closest('#media-tts-run')) { runTtsLab(); return; }
        if (e.target.closest('#media-yolo-run')) { runYoloLab(); return; }
        if (e.target.closest('#media-yolo-download')) { downloadYoloAnnotatedPng(); return; }
        const dropZone = e.target.closest('.media-dropzone');
        if (dropZone && !e.target.classList.contains('media-drop-input')) {
          const inp = dropZone.querySelector('input[type="file"]');
          if (inp) inp.click();
        }
      });
      $('media-modal').addEventListener('change', (e) => {
        if (e.target.id === 'media-asr-file' && e.target.files && e.target.files[0]) {
          mediaState.asrFile = e.target.files[0];
          mediaState.asrError = '';
          renderMediaLab(true);
        } else if (e.target.id === 'media-align-file' && e.target.files && e.target.files[0]) {
          setAlignAudioFile(e.target.files[0]);
        } else if (e.target.id === 'media-yolo-file' && e.target.files && e.target.files[0]) {
          setYoloPreviewFile(e.target.files[0]);
        } else if (e.target.id === 'media-tts-ref-file' && e.target.files && e.target.files[0]) {
          mediaState.ttsRefFile = e.target.files[0];
          if (mediaState.ttsRefAudioUrl) URL.revokeObjectURL(mediaState.ttsRefAudioUrl);
          mediaState.ttsRefAudioUrl = URL.createObjectURL(mediaState.ttsRefFile);
          renderMediaLab(true);
        }
      });
      $('media-modal').addEventListener('dragover', (e) => {
        const dz = e.target.closest('.media-dropzone');
        if (dz) {
          e.preventDefault();
          dz.classList.add('drag-over');
        }
      });
      $('media-modal').addEventListener('dragleave', (e) => {
        const dz = e.target.closest('.media-dropzone');
        if (dz) dz.classList.remove('drag-over');
      });
      $('media-modal').addEventListener('drop', (e) => {
        const dz = e.target.closest('.media-dropzone');
        if (!dz) return;
        e.preventDefault();
        dz.classList.remove('drag-over');
        const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (!file) return;
        if (dz.id === 'media-asr-dropzone') {
          mediaState.asrFile = file;
          mediaState.asrError = '';
          renderMediaLab(true);
        } else if (dz.id === 'media-align-dropzone') {
          setAlignAudioFile(file);
        } else if (dz.id === 'media-yolo-dropzone') {
          setYoloPreviewFile(file);
        }
      });
      $('media-modal').addEventListener('input', (e) => {
        if (e.target.id === 'media-yolo-conf' && $('yolo-conf-val')) {
          $('yolo-conf-val').textContent = Number(e.target.value).toFixed(2);
        }
      });
    }
    document.addEventListener('paste', (e) => {
      const modal = $('media-modal');
      if (!modal || modal.classList.contains('hidden') || mediaState.tab !== 'yolo') return;
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      for (const item of items) {
        if (item.type && item.type.startsWith('image/')) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            setYoloPreviewFile(file);
            return;
          }
        }
      }
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        clearLogPollTimer();
      } else if (shouldPollLogs()) {
        pollLogs();
      }
    });
  }

  window.AilaExtras = {
    copyTextToClipboard,
    preserveFocusDuringRender,
    createAudioRecorder,
    formatFriendlyError,
    renderFriendlyErrorHtml,
    buildErrorFromResponse,
    errorToInfo,
    showToast,
    openLogsModal,
    openMediaModal,
    sanitizeFilename,
    downloadTextFile,
    buildBackupFilename,
    buildSessionMarkdown,
    renderMediaOnlyCardsHtml,
    openMediaTab(tab) {
      if (tab === 'asr' || tab === 'align' || tab === 'tts' || tab === 'yolo') {
        mediaState.tab = tab;
      }
      openMediaModal(true);
    },
    renderLogLinesHtml(entries) {
      return (entries || []).map((e) =>
        '<div class="log-line log-lv-' + esc(e.level) + '">' +
        '<span class="log-ts">' + esc(e.timestamp) + '</span>' +
        '<span class="log-lvl">[' + esc(String(e.level || '').toUpperCase()) + ']</span>' +
        '<span class="log-src">[' + esc(e.source) + ']</span>' +
        '<span class="log-msg">' + esc(e.message) + '</span>' +
        '</div>'
      ).join('');
    },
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
        const prevMods = mediaState.modalities || {};
        const prevLoaded = {
          asr: Boolean(prevMods.asr),
          align: Boolean(prevMods.align),
          tts: Boolean(prevMods.tts),
          yolo: Boolean(prevMods.yolo),
        };
        mediaState.modalities = h.modalities;
        const modalitiesChanged = ['asr', 'align', 'tts', 'yolo'].some(
          (m) => prevLoaded[m] !== Boolean(h.modalities[m])
        );
        const ttsPath = (h.modality_models && h.modality_models.tts) || '';
        const prevEngine = mediaState.ttsEngine;
        const explicitTtsBackend = typeof h.tts_backend === 'string' ? h.tts_backend.toLowerCase() : '';
        if (explicitTtsBackend === 'voxcpm2' || explicitTtsBackend === 'qwen3_tts') {
          mediaState.ttsEngine = explicitTtsBackend;
        } else {
          mediaState.ttsEngine = /voxcpm/i.test(ttsPath + ' ' + (h.model || ''))
            ? 'voxcpm2' : 'qwen3_tts';
        }
        const modalOpen = Boolean($('media-modal') && !$('media-modal').classList.contains('hidden'));
        if (modalOpen && prevEngine !== mediaState.ttsEngine) {
          renderMediaLab(true);
        } else {
          updateMediaStatusPills();
          if (modalOpen && modalitiesChanged) {
            syncMediaLabReadinessInPlace();
          }
        }
      }
    },
    onLangChange() {
      if (isLogsModalOpen()) renderLogsModal({ forceFull: true });
      if ($('media-modal') && !$('media-modal').classList.contains('hidden')) renderMediaLab(true);
    },
    buildMultimodalExamples(baseUrl, authRequired = false) {
      const curlAuth = authRequired ? '  -H "Authorization: Bearer YOUR_API_KEY" \\\n' : '';
      const pyHeadersArg = authRequired ? ', headers={"Authorization": "Bearer YOUR_API_KEY"}' : '';
      const jsHeaders = authRequired
        ? '{ "Content-Type": "application/json", "Authorization": "Bearer YOUR_API_KEY" }'
        : '{ "Content-Type": "application/json" }';
      return {
        curl: '\n\n# 4. ASR speech-to-text\n' +
          'curl -s "' + baseUrl + '/v1/audio/transcriptions" \\\n' +
          curlAuth +
          '  -F "file=@sample.wav" -F "response_format=json"\n\n' +
          '# 5. ForcedAligner word/char timestamps\n' +
          'curl -s "' + baseUrl + '/v1/audio/alignments" \\\n' +
          curlAuth +
          '  -F "file=@sample.wav" -F "text=你好，我是艾丽亚。" -F "language=Chinese"\n\n' +
          '# 6. TTS text-to-speech\n' +
          'curl -s "' + baseUrl + '/v1/audio/speech" \\\n' +
          curlAuth +
          '  -H "Content-Type: application/json" \\\n' +
          '  -d \'{"input":"你好，欢迎使用 Aila 推理服务。","response_format":"wav"}\' -o speech.wav\n\n' +
          '# 7. YOLO26 object detection\n' +
          'curl -s "' + baseUrl + '/v1/vision/detections" \\\n' +
          curlAuth +
          '  -F "image=@photo.jpg" -F "confidence=0.25" -F "max_detections=50"',
        python: '\n# Multimodal endpoints (ASR / ForcedAligner / TTS / YOLO)\n' +
          'import requests\n' +
          'asr = requests.post("' + baseUrl + '/v1/audio/transcriptions", files={"file": open("sample.wav", "rb")}' + pyHeadersArg + ').json()\n' +
          'aln = requests.post("' + baseUrl + '/v1/audio/alignments", files={"file": open("sample.wav", "rb")}, data={"text": "你好，我是艾丽亚。", "language": "Chinese"}' + pyHeadersArg + ').json()\n' +
          'wav = requests.post("' + baseUrl + '/v1/audio/speech", json={"input": "Hello Aila", "response_format": "wav"}' + pyHeadersArg + ').content\n' +
          'det = requests.post("' + baseUrl + '/v1/vision/detections", files={"image": open("photo.jpg", "rb")}, data={"confidence": "0.25"}' + pyHeadersArg + ').json()\n',
        js: '\n// Multimodal endpoints (ASR / TTS / YOLO)\n' +
          'const ttsResp = await fetch("' + baseUrl + '/v1/audio/speech", {\n' +
          '  method: "POST",\n' +
          '  headers: ' + jsHeaders + ',\n' +
          '  body: JSON.stringify({ input: "Hello Aila", response_format: "wav" }),\n' +
          '});\n' +
          'const wavBlob = await ttsResp.blob();\n',
      };
    },
  };
})();
