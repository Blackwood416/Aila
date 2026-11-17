(() => {
  'use strict';

  const STORAGE_SESSIONS = 'aila.sessions.v1';
  const STORAGE_ACTIVE = 'aila.activeSessionId.v1';
  const STORAGE_SETTINGS = 'aila.settings.v1';
  const STORAGE_THEME = 'aila.theme.v1';
  const STORAGE_VIEW = 'aila.viewMode.v1';
  const STORAGE_GRID_COUNT = 'aila.gridCount.v1';

  const DEFAULT_SETTINGS = {
    systemPrompt: '',
    enableThinking: true,
    maxThinkingTokens: 0,
    temperature: 0.6,
    topP: 0.95,
    topK: 20,
    maxTokens: 1024,
    repetitionPenalty: 1.0,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => window.AilaMarkdown.escapeHtml(s);
  const renderMd = (s) => window.AilaMarkdown.render(s);
  const t = (k, vars) => window.AilaI18n.t(k, vars);

  const state = {
    sessions: [],
    activeId: null,
    settings: { ...DEFAULT_SETTINGS },
    server: {
      modelId: 'qwen3',
      contextLength: 4096,
      maxCompletionTokens: 1024,
      maxSessions: 4,
      maxDecodeBatchSize: 1,
      backend: 'qwen3_nf4',
    },
    activeStreams: new Map(), // sessionId -> { abortController, assistantMsg, thinkTimer }
    editIndex: null,
    viewMode: 'single', // 'single' | 'grid'
    gridCount: 2,
    paneSessionIds: [],
    healthTimer: null,
    lastHealth: null,
  };

  function uid() {
    return Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
  }

  function isSessionStreaming(sessionId) {
    return Boolean(sessionId && state.activeStreams.has(sessionId));
  }

  function anyStreaming() {
    return state.activeStreams.size > 0;
  }

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveState() {
    try {
      localStorage.setItem(STORAGE_SESSIONS, JSON.stringify(state.sessions));
      localStorage.setItem(STORAGE_ACTIVE, state.activeId || '');
      localStorage.setItem(STORAGE_SETTINGS, JSON.stringify(state.settings));
      localStorage.setItem(STORAGE_VIEW, state.viewMode);
      localStorage.setItem(STORAGE_GRID_COUNT, String(state.gridCount));
    } catch { /* ignore storage quota errors */ }
  }

  function applyTheme(theme) {
    const th = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', th);
    $('theme-icon-sun').classList.toggle('hidden', th === 'light');
    $('theme-icon-moon').classList.toggle('hidden', th === 'dark');
    try { localStorage.setItem(STORAGE_THEME, th); } catch { /* ignore */ }
  }

  function initTheme() {
    let saved = null;
    try { saved = localStorage.getItem(STORAGE_THEME); } catch { /* ignore */ }
    if (saved === 'light' || saved === 'dark') {
      applyTheme(saved);
    } else {
      const dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
      applyTheme(dark ? 'dark' : 'light');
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
      state.activeId = s.id;
      state.editIndex = null;
    }
    saveState();
    if (activate) renderAll();
    return s;
  }

  function ensureSession() {
    return getActiveSession() || createSession(true);
  }

  function ensurePaneSessions() {
    const target = state.gridCount;
    const valid = [];
    for (const id of state.paneSessionIds) {
      if (getSessionById(id) && !valid.includes(id)) valid.push(id);
    }
    for (const s of state.sessions) {
      if (valid.length >= target) break;
      if (!valid.includes(s.id)) valid.push(s.id);
    }
    while (valid.length < target) {
      const created = createSession(false);
      valid.push(created.id);
    }
    state.paneSessionIds = valid.slice(0, target);
  }

  function clampSettings() {
    const maxCap = Math.max(1, Number(state.server.maxCompletionTokens) || 1024);
    state.settings.maxTokens = Math.min(maxCap, Math.max(1, Math.round(Number(state.settings.maxTokens) || 512)));
    state.settings.temperature = Math.min(2, Math.max(0, Number(state.settings.temperature) || 0));
    state.settings.topP = Math.min(1, Math.max(0.05, Number(state.settings.topP) || 0.95));
    state.settings.topK = Math.max(0, Math.round(Number(state.settings.topK) || 0));
    state.settings.maxThinkingTokens = Math.max(0, Math.round(Number(state.settings.maxThinkingTokens) || 0));
    state.settings.repetitionPenalty = Math.min(2, Math.max(0.5, Number(state.settings.repetitionPenalty) || 1));
  }

  function syncSettingsInputs() {
    clampSettings();
    $('param-system').value = state.settings.systemPrompt || '';
    $('param-thinking').checked = Boolean(state.settings.enableThinking);
    $('param-thinking-budget').value = state.settings.maxThinkingTokens;
    $('param-max-tokens').max = String(state.server.maxCompletionTokens);
    $('param-max-tokens').value = state.settings.maxTokens;
    $('param-max-limit').textContent = '(1–' + state.server.maxCompletionTokens + ')';
    $('param-temperature').value = state.settings.temperature;
    $('val-temperature').textContent = Number(state.settings.temperature).toFixed(2);
    $('param-top-p').value = state.settings.topP;
    $('val-top-p').textContent = Number(state.settings.topP).toFixed(2);
    $('param-top-k').value = state.settings.topK;
    $('param-rep-penalty').value = state.settings.repetitionPenalty;
  }

  function readSettingsFromInputs() {
    state.settings.systemPrompt = $('param-system').value;
    state.settings.enableThinking = $('param-thinking').checked;
    state.settings.maxThinkingTokens = Number($('param-thinking-budget').value);
    state.settings.maxTokens = Number($('param-max-tokens').value);
    state.settings.temperature = Number($('param-temperature').value);
    state.settings.topP = Number($('param-top-p').value);
    state.settings.topK = Number($('param-top-k').value);
    state.settings.repetitionPenalty = Number($('param-rep-penalty').value);
    clampSettings();
    $('val-temperature').textContent = state.settings.temperature.toFixed(2);
    $('val-top-p').textContent = state.settings.topP.toFixed(2);
    saveState();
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

  function getMessageParts(msg, isLive) {
    let reasoning = msg.reasoning || '';
    let content = msg.content || '';
    let inlineOpen = false;
    if (!reasoning && content.includes('<think>')) {
      const split = splitInlineThink(content);
      reasoning = split.reasoning;
      content = split.answer;
      inlineOpen = split.thinkingOpen;
    }
    const thinkingActive = Boolean(isLive && (msg.thinkingActive || inlineOpen));
    return { reasoning, content, thinkingActive };
  }

  function formatThinkHeader(msg, thinkingActive) {
    const sec = ((msg.thinkMs || 0) / 1000).toFixed(1);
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
    if (msg.genMs > 0 && msg.usage.completion_tokens > 0) {
      const rate = (msg.usage.completion_tokens / (msg.genMs / 1000)).toFixed(1);
      tps = t('tpsFmt', { tps: rate });
    }
    return t('usageFmt', {
      inTok: msg.usage.prompt_tokens,
      cached,
      outTok: msg.usage.completion_tokens,
      tps,
    });
  }

  function buildAssistantInnerHtml(msg, idx, isLast, isLive, sessionStreaming, compact) {
    const { reasoning, content, thinkingActive } = getMessageParts(msg, isLive);
    let html = '<div class="msg-bubble">';
    if (reasoning || thinkingActive) {
      const expanded = msg.thinkExpanded !== undefined ? msg.thinkExpanded : thinkingActive;
      html += '<div class="thinking-box" data-msg-idx="' + idx + '">' +
        '<button class="thinking-toggle" type="button">' +
        '<span class="thinking-label">' + formatThinkHeader(msg, thinkingActive) + '</span>' +
        '<span>' + esc(t(expanded ? 'hide' : 'show')) + '</span>' +
        '</button>' +
        '<div class="thinking-body' + (expanded ? '' : ' hidden') + '">' + esc(reasoning) + '</div>' +
        '</div>';
    }
    if (content) {
      html += '<div class="msg-content">' + renderMd(content) + '</div>';
    } else if (isLive && !reasoning) {
      html += '<div class="msg-content muted">' + esc(t('generating')) + '</div>';
    } else {
      html += '<div class="msg-content"></div>';
    }
    if (msg.error) {
      html += '<div class="msg-error">' + esc(msg.error) + '</div>';
    }
    html += '</div><div class="msg-footer">';
    if (!isLive) {
      html += '<button class="btn btn-ghost btn-xs copy-msg-btn" type="button" data-idx="' + idx + '">' + esc(t('copy')) + '</button>';
      if (!compact && isLast && !sessionStreaming) {
        html += '<button class="btn btn-ghost btn-xs regen-btn" type="button">' + esc(t('regenerate')) + '</button>';
      }
      if (msg.stopped) html += '<span class="muted">' + esc(t('stopped')) + '</span>';
      const usageLine = formatUsageLine(msg);
      if (usageLine) html += '<span class="muted">' + esc(usageLine) + '</span>';
    }
    html += '</div>';
    return html;
  }

  function renderSessionMessagesInto(container, session, compact) {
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
        el.innerHTML =
          '<div class="msg-bubble">' + esc(msg.content) + '</div>' +
          '<div class="msg-footer">' +
          (!compact && !sessionStreaming
            ? '<button class="btn btn-ghost btn-xs edit-msg-btn" type="button" data-idx="' + idx + '">' + esc(t('edit')) + '</button>'
            : '') +
          '</div>';
      } else {
        el.innerHTML = buildAssistantInnerHtml(msg, idx, isLast, isLive, sessionStreaming, compact);
      }
      container.appendChild(el);
    });
  }

  function renderSessions() {
    const list = $('session-list');
    list.innerHTML = '';
    for (const s of state.sessions) {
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
        '<button class="btn btn-ghost btn-xs rename-session-btn" type="button" title="' + esc(t('rename')) + '">' + esc(t('rename')) + '</button>' +
        (!live ? '<button class="btn btn-ghost btn-xs delete-session-btn" type="button" title="' + esc(t('deleteTitle')) + '">&times;</button>' : '') +
        '</span>';
      list.appendChild(item);
    }
  }

  function renderSingleMessages() {
    const session = getActiveSession();
    const msgs = session ? session.messages : [];
    const title = session ? (isDefaultTitle(session.title) ? t('newChatSessionTitle') : session.title) : t('newChatSessionTitle');
    $('session-title').textContent = title;
    $('empty-state').classList.toggle('hidden', msgs.length > 0);
    renderSessionMessagesInto($('chat-messages'), session, false);
    const scrollEl = $('chat-scroll');
    scrollEl.scrollTop = scrollEl.scrollHeight;
  }

  function renderConcurrentGrid() {
    if (state.viewMode !== 'grid') return;
    ensurePaneSessions();
    $('concurrent-server-info').textContent = t('concurrentInfoFmt', {
      sessions: state.server.maxSessions,
      batch: state.server.maxDecodeBatchSize,
    });
    const hintEl = $('concurrent-batch-hint');
    if (state.server.maxDecodeBatchSize <= 1 && state.server.backend !== 'qwen4exp_nf4') {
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
    grid.innerHTML = '';

    for (let i = 0; i < state.gridCount; i++) {
      const sid = state.paneSessionIds[i];
      const session = getSessionById(sid);
      const live = isSessionStreaming(sid);
      const pane = document.createElement('div');
      pane.className = 'concurrent-pane' + (live ? ' is-streaming' : '');
      pane.dataset.paneIdx = String(i);
      pane.dataset.sessionId = sid;

      const header = document.createElement('div');
      header.className = 'pane-header';
      let optionsHtml = '';
      for (const s of state.sessions) {
        const sTitle = isDefaultTitle(s.title) ? t('newChatSessionTitle') : s.title;
        optionsHtml += '<option value="' + esc(s.id) + '"' + (s.id === sid ? ' selected' : '') + '>' + esc(sTitle) + '</option>';
      }
      header.innerHTML =
        '<div class="pane-header-left">' +
        '<strong>' + esc(t('paneLabelFmt', { n: i + 1 })) + '</strong>' +
        '<select class="pane-select" data-pane-idx="' + i + '">' + optionsHtml + '</select>' +
        (live ? '<span class="pulse-dot"></span><span class="muted">' + esc(t('streamingBadge')) + '</span>' : '') +
        '</div>' +
        '<button class="btn btn-ghost btn-xs pane-clear-btn" type="button" data-session-id="' + esc(sid) + '"' + (live ? ' disabled' : '') + '>' + esc(t('paneClear')) + '</button>';

      const body = document.createElement('div');
      body.className = 'pane-messages';
      renderSessionMessagesInto(body, session, true);

      const footer = document.createElement('div');
      footer.className = 'pane-composer';
      footer.innerHTML =
        '<input class="pane-input" type="text" data-session-id="' + esc(sid) + '" placeholder="' + esc(t('panePlaceholder')) + '">' +
        (live
          ? '<button class="btn btn-danger btn-xs pane-stop-btn" type="button" data-session-id="' + esc(sid) + '">' + esc(t('stop')) + '</button>'
          : '<button class="btn btn-primary btn-xs pane-send-btn" type="button" data-session-id="' + esc(sid) + '">' + esc(t('send')) + '</button>');

      pane.appendChild(header);
      pane.appendChild(body);
      pane.appendChild(footer);
      grid.appendChild(pane);
      body.scrollTop = body.scrollHeight;
    }
  }

  function updateLiveAssistantDom(sessionId) {
    const session = getSessionById(sessionId);
    if (!session || !session.messages.length) return;
    const idx = session.messages.length - 1;
    const msg = session.messages[idx];

    if (state.viewMode === 'single' && sessionId === state.activeId) {
      const el = $('chat-messages').querySelector('.msg[data-idx="' + idx + '"]');
      if (el) {
        const scrollEl = $('chat-scroll');
        const nearBottom = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 120;
        el.innerHTML = buildAssistantInnerHtml(msg, idx, true, true, true, false);
        if (nearBottom) scrollEl.scrollTop = scrollEl.scrollHeight;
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
          el.innerHTML = buildAssistantInnerHtml(msg, idx, true, true, true, true);
          if (nearBottom) msgBox.scrollTop = msgBox.scrollHeight;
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
    const isGrid = state.viewMode === 'grid';
    $('single-view').classList.toggle('hidden', isGrid);
    $('concurrent-view').classList.toggle('hidden', !isGrid);
    $('view-mode-btn').classList.toggle('btn-active', isGrid);
    $('view-mode-label').textContent = t(isGrid ? 'viewSingle' : 'viewConcurrent');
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
  }

  function setEditMode(idx) {
    const session = getActiveSession();
    if (!session || isSessionStreaming(session.id)) return;
    state.editIndex = idx;
    $('prompt-input').value = session.messages[idx].content;
    autoResizeInput();
    renderComposerState();
    $('prompt-input').focus();
  }

  function cancelEdit() {
    state.editIndex = null;
    $('prompt-input').value = '';
    autoResizeInput();
    renderComposerState();
  }

  function autoResizeInput() {
    const el = $('prompt-input');
    el.style.height = 'auto';
    el.style.height = Math.min(180, el.scrollHeight) + 'px';
  }

  function buildPayload(messages) {
    clampSettings();
    const apiMessages = [];
    const sys = (state.settings.systemPrompt || '').trim();
    if (sys) apiMessages.push({ role: 'system', content: sys });
    for (const m of messages) {
      if (m.role === 'user' || m.role === 'assistant') {
        apiMessages.push({ role: m.role, content: String(m.content || '') });
      }
    }
    const payload = {
      model: state.server.modelId,
      messages: apiMessages,
      stream: true,
      stream_options: { include_usage: true },
      max_tokens: state.settings.maxTokens,
      temperature: state.settings.temperature,
      top_p: state.settings.topP,
      top_k: state.settings.topK,
      repetition_penalty: state.settings.repetitionPenalty,
      enable_thinking: Boolean(state.settings.enableThinking),
    };
    if (state.settings.enableThinking && state.settings.maxThinkingTokens > 0) {
      payload.max_thinking_tokens = state.settings.maxThinkingTokens;
    }
    return payload;
  }

  function updateThinkingLabels(sessionId, assistantMsg) {
    const html = formatThinkHeader(assistantMsg, true);
    if (state.viewMode === 'single' && sessionId === state.activeId) {
      const label = $('chat-messages').querySelector('.msg:last-child .thinking-label');
      if (label) label.innerHTML = html;
    }
    if (state.viewMode === 'grid') {
      for (const pane of $('concurrent-grid').querySelectorAll('.concurrent-pane')) {
        if (pane.dataset.sessionId !== sessionId) continue;
        const label = pane.querySelector('.pane-messages .msg:last-child .thinking-label');
        if (label) label.innerHTML = html;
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
      content: '',
      reasoning: '',
      thinkMs: 0,
      genMs: 0,
      thinkingActive: false,
      thinkExpanded: undefined,
      usage: null,
      error: null,
      stopped: false,
    };
    session.messages.push(assistantMsg);
    session.updatedAt = Date.now();

    const streamCtx = {
      abortController: new AbortController(),
      assistantMsg,
      thinkTimer: null,
    };
    state.activeStreams.set(session.id, streamCtx);
    renderAll();

    let thinkStartedAt = null;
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
      const resp = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildPayload(history)),
        signal: streamCtx.abortController.signal,
      });

      if (!resp.ok) {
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

      while (!streamDone) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() || '';

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (data === '[DONE]') { streamDone = true; break; }
          let chunk;
          try { chunk = JSON.parse(data); } catch { continue; }
          if (chunk.error) throw new Error(chunk.error.message || 'Inference failed');
          if (chunk.usage) assistantMsg.usage = chunk.usage;
          const choice = chunk.choices && chunk.choices[0];
          if (!choice || !choice.delta) continue;
          const delta = choice.delta;
          if (delta.reasoning_content) {
            ensureThinkTimer();
            assistantMsg.reasoning += delta.reasoning_content;
          }
          if (delta.content) {
            if (!assistantMsg.reasoning && (assistantMsg.content + delta.content).includes('<think>')) {
              ensureThinkTimer();
            } else {
              finishThinking();
            }
            assistantMsg.content += delta.content;
            if (!assistantMsg.reasoning && assistantMsg.content.includes('</think>')) {
              finishThinking();
            }
          }
          updateLiveAssistantDom(session.id);
        }
      }
    } catch (err) {
      if (err && err.name === 'AbortError') {
        assistantMsg.stopped = true;
      } else {
        assistantMsg.error = (err && err.message) ? err.message : 'Request failed';
      }
    } finally {
      finishThinking();
      stopThinkTimer();
      assistantMsg.genMs = Math.max(1, performance.now() - startedAt);
      state.activeStreams.delete(session.id);
      session.updatedAt = Date.now();
      saveState();
      renderAll();
      refreshHealth();
    }
  }

  async function sendToSession(session, rawText) {
    const text = String(rawText || '').trim();
    if (!text || !session || isSessionStreaming(session.id)) return;
    if (isDefaultTitle(session.title) && session.messages.length === 0) {
      session.title = text.replace(/\s+/g, ' ').slice(0, 36) + (text.length > 36 ? '...' : '');
    }
    session.messages.push({ id: uid(), role: 'user', content: text });
    saveState();
    await streamAssistantResponse(session);
  }

  async function sendMessage(overrideText) {
    const session = ensureSession();
    if (isSessionStreaming(session.id)) return;
    const text = (overrideText !== undefined ? overrideText : $('prompt-input').value).trim();
    if (!text) return;

    if (state.editIndex !== null) {
      session.messages = session.messages.slice(0, state.editIndex);
      state.editIndex = null;
    }
    if (overrideText === undefined) {
      $('prompt-input').value = '';
      autoResizeInput();
    }
    await sendToSession(session, text);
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

  async function regenerateLast() {
    const session = getActiveSession();
    if (!session || !session.messages.length || isSessionStreaming(session.id)) return;
    if (session.messages[session.messages.length - 1].role === 'assistant') {
      session.messages.pop();
    }
    if (!session.messages.length) return;
    saveState();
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
      kvRow(t('lblStatus'), h.status) +
      kvRow(t('lblModel'), h.model) +
      kvRow(t('lblBackend'), h.backend) +
      kvRow(t('lblContextTokens'), h.context_tokens) +
      kvRow(t('lblMaxNewTokens'), h.max_new_tokens) +
      kvRow(t('lblMaxSessions'), h.max_sessions ?? state.server.maxSessions) +
      kvRow(t('lblDecodeBatch'), h.max_decode_batch_size) +
      kvRow(t('lblActiveRequests'), h.active_requests) + '</div>';

    html += '<div class="health-card"><h3>' + esc(t('cardPrefix')) + '</h3>' +
      kvRow(t('lblEnabled'), pc.enabled ? t('yes') : t('no')) +
      kvRow(t('lblHits'), pc.hits ?? 0) +
      kvRow(t('lblReusedTokens'), pc.reused_tokens ?? 0) +
      kvRow(t('lblIdleSessions'), pc.idle_sessions ?? 0) + '</div>';

    html += '<div class="health-card"><h3>' + esc(t('cardMemory')) + '</h3>' +
      kvRow(t('lblModelResident'), formatBytes(mem.model_resident_device_bytes_at_load)) +
      kvRow(t('lblSessionDevResv'), formatBytes(mem.session_device_reservation_bytes)) +
      kvRow(t('lblSessionHostResv'), formatBytes(mem.session_host_reservation_bytes)) +
      kvRow(t('lblMaxDeviceBytes'), mem.max_device_bytes ? formatBytes(mem.max_device_bytes) : t('unlimited'));
    if (rm && rm.memory) {
      html += kvRow(t('lblLiveDevice'), formatBytes(rm.memory.device_bytes)) +
        kvRow(t('lblPeakDevice'), formatBytes(rm.memory.peak_device_bytes));
    } else if (rm) {
      html += kvRow(t('lblRuntimeState'), rm.state || 'n/a');
    }
    html += '</div>';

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
      kvRow(t('lblPauseTicks'), tr.pause_ticks ?? 0) + '</div>';
    html += '</div>';

    const recent = Array.isArray(h.recent_requests) ? h.recent_requests.slice().reverse() : [];
    html += '<div class="req-table-wrap"><table class="req-table"><thead><tr>' +
      '<th>' + esc(t('colReqId')) + '</th><th>' + esc(t('colStatus')) + '</th><th>' + esc(t('colGenerated')) +
      '</th><th>' + esc(t('colCachedPrompt')) + '</th><th>' + esc(t('colPeakPending')) + '</th><th>' + esc(t('colPauses')) + '</th>' +
      '</tr></thead><tbody>';
    if (!recent.length) {
      html += '<tr><td colspan="6" class="muted">' + esc(t('noCompletedRequests')) + '</td></tr>';
    } else {
      for (const r of recent) {
        html += '<tr><td>' + esc(r.id) + '</td><td>' + esc(r.status) + '</td><td>' +
          esc(r.generated_tokens ?? '-') + '</td><td>' + esc(r.cached_prompt_tokens ?? 0) +
          '</td><td>' + esc(formatBytes(r.peak_pending_bytes ?? 0)) + '</td><td>' + esc(r.pause_ticks ?? 0) + '</td></tr>';
      }
    }
    html += '</tbody></table></div>';
    $('health-body').innerHTML = html;
  }

  function updateModelUi() {
    $('model-badge').textContent = state.server.modelId;
    $('context-hint').textContent = t('contextHintFmt', {
      ctx: state.server.contextLength,
      gen: state.server.maxCompletionTokens,
      sessions: state.server.maxSessions,
      batch: state.server.maxDecodeBatchSize,
    });
    $('empty-model-meta').textContent = t('emptyMetaFmt', {
      model: state.server.modelId,
      ctx: state.server.contextLength,
      sessions: state.server.maxSessions,
      batch: state.server.maxDecodeBatchSize,
    });
    syncSettingsInputs();
  }

  async function refreshHealth() {
    const pill = $('health-pill');
    try {
      const resp = await fetch('/health');
      const data = await resp.json();
      state.lastHealth = data;
      if (data.max_sessions) state.server.maxSessions = Number(data.max_sessions) || state.server.maxSessions;
      if (data.max_decode_batch_size) state.server.maxDecodeBatchSize = Number(data.max_decode_batch_size) || 1;
      if (data.backend) state.server.backend = data.backend;
      const ok = resp.ok && data.status === 'ok';
      pill.classList.toggle('ok', ok);
      pill.classList.toggle('err', !ok);
      $('health-pill-text').textContent = t('healthActiveFmt', {
        status: data.status,
        active: data.active_requests ?? 0,
        max: state.server.maxSessions,
      });
      if (!$('health-modal').classList.contains('hidden')) {
        $('health-updated-at').textContent = t('healthUpdatedFmt', { time: new Date().toLocaleTimeString() });
        renderHealthModal(data);
      }
    } catch {
      pill.classList.remove('ok');
      pill.classList.add('err');
      $('health-pill-text').textContent = t('healthOffline');
      if (!$('health-modal').classList.contains('hidden')) renderHealthModal(null);
    }
  }

  async function loadModelInfo() {
    try {
      const resp = await fetch('/v1/models');
      const data = await resp.json();
      const first = data && Array.isArray(data.data) ? data.data[0] : null;
      if (first) {
        state.server.modelId = first.id || state.server.modelId;
        state.server.contextLength = Number(first.context_length) || state.server.contextLength;
        state.server.maxCompletionTokens = Number(first.max_completion_tokens) || state.server.maxCompletionTokens;
      }
    } catch { /* fallback defaults */ }
    updateModelUi();
  }

  function openHealthModal(open) {
    const modal = $('health-modal');
    modal.classList.toggle('hidden', !open);
    if (state.healthTimer) { clearInterval(state.healthTimer); state.healthTimer = null; }
    if (open) {
      refreshHealth();
      state.healthTimer = setInterval(refreshHealth, 2500);
    }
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
        saveState();
      }
      thinkBtn.lastElementChild.textContent = t(hidden ? 'show' : 'hide');
      return true;
    }

    const copyCodeBtn = e.target.closest('.copy-code-btn');
    if (copyCodeBtn) {
      const code = copyCodeBtn.closest('.code-block').querySelector('code').textContent;
      await navigator.clipboard.writeText(code).catch(() => {});
      copyCodeBtn.textContent = t('copied');
      setTimeout(() => { copyCodeBtn.textContent = t('copy'); }, 1200);
      return true;
    }

    const copyMsgBtn = e.target.closest('.copy-msg-btn');
    if (copyMsgBtn) {
      const msg = session && session.messages[Number(copyMsgBtn.dataset.idx)];
      if (msg) {
        await navigator.clipboard.writeText(msg.content || '').catch(() => {});
        copyMsgBtn.textContent = t('copied');
        setTimeout(() => { copyMsgBtn.textContent = t('copy'); }, 1200);
      }
      return true;
    }

    return false;
  }

  function switchLanguage(nextLang) {
    window.AilaI18n.setLang(nextLang);
    updateModelUi();
    renderAll();
    if (state.lastHealth) {
      $('health-pill-text').textContent = t('healthActiveFmt', {
        status: state.lastHealth.status,
        active: state.lastHealth.active_requests ?? 0,
        max: state.server.maxSessions,
      });
      if (!$('health-modal').classList.contains('hidden')) {
        renderHealthModal(state.lastHealth);
      }
    } else {
      $('health-pill-text').textContent = t('healthConnecting');
    }
  }

  function bindEvents() {
    const updateBackdrop = () => {
      const mobile = window.innerWidth <= 960;
      const open = mobile && (!$('sidebar').classList.contains('collapsed') || !$('params-drawer').classList.contains('collapsed'));
      $('backdrop').classList.toggle('hidden', !open);
    };

    $('sidebar-toggle').addEventListener('click', () => {
      $('sidebar').classList.toggle('collapsed');
      updateBackdrop();
    });
    $('params-toggle').addEventListener('click', () => {
      $('params-drawer').classList.toggle('collapsed');
      updateBackdrop();
    });
    $('backdrop').addEventListener('click', () => {
      $('sidebar').classList.add('collapsed');
      $('params-drawer').classList.add('collapsed');
      updateBackdrop();
    });
    if (window.innerWidth <= 960) {
      $('sidebar').classList.add('collapsed');
      $('params-drawer').classList.add('collapsed');
    }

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
      if (state.viewMode === 'grid') ensurePaneSessions();
      saveState();
      renderAll();
    });

    for (const btn of document.querySelectorAll('.slot-count-btn')) {
      btn.addEventListener('click', () => {
        state.gridCount = Math.min(4, Math.max(2, Number(btn.dataset.slots) || 2));
        ensurePaneSessions();
        saveState();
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

    $('concurrent-grid').addEventListener('change', (e) => {
      const sel = e.target.closest('.pane-select');
      if (!sel) return;
      const paneIdx = Number(sel.dataset.paneIdx);
      state.paneSessionIds[paneIdx] = sel.value;
      saveState();
      renderConcurrentGrid();
    });

    $('concurrent-grid').addEventListener('click', async (e) => {
      const pane = e.target.closest('.concurrent-pane');
      if (!pane) return;
      const sid = pane.dataset.sessionId;
      const session = getSessionById(sid);
      if (await handleMessageClick(e, session)) return;
      if (e.target.closest('.pane-clear-btn')) {
        if (session && !isSessionStreaming(sid)) {
          session.messages = [];
          saveState();
          renderConcurrentGrid();
        }
        return;
      }
      if (e.target.closest('.pane-send-btn')) {
        const input = pane.querySelector('.pane-input');
        if (input && session) {
          const val = input.value;
          input.value = '';
          sendToSession(session, val);
        }
        return;
      }
      if (e.target.closest('.pane-stop-btn')) {
        stopSessionStream(sid);
      }
    });

    $('concurrent-grid').addEventListener('keydown', (e) => {
      const input = e.target.closest('.pane-input');
      if (!input || e.key !== 'Enter' || e.isComposing) return;
      e.preventDefault();
      const session = getSessionById(input.dataset.sessionId);
      if (session && !isSessionStreaming(session.id)) {
        const val = input.value;
        input.value = '';
        sendToSession(session, val);
      }
    });

    $('new-chat-btn').addEventListener('click', () => {
      if (state.viewMode === 'grid') {
        state.viewMode = 'single';
      }
      createSession(true);
    });

    $('clear-sessions-btn').addEventListener('click', () => {
      if (anyStreaming()) return;
      state.sessions = [];
      state.paneSessionIds = [];
      createSession(true);
    });

    $('session-list').addEventListener('click', (e) => {
      const item = e.target.closest('.session-item');
      if (!item) return;
      const id = item.dataset.id;
      if (e.target.closest('.delete-session-btn')) {
        if (isSessionStreaming(id)) return;
        state.sessions = state.sessions.filter((s) => s.id !== id);
        state.paneSessionIds = state.paneSessionIds.filter((pid) => pid !== id);
        if (state.activeId === id) state.activeId = state.sessions[0] ? state.sessions[0].id : null;
        if (!state.sessions.length) createSession(true);
        else { saveState(); renderAll(); }
        return;
      }
      if (e.target.closest('.rename-session-btn')) {
        const s = getSessionById(id);
        if (!s) return;
        const name = window.prompt(t('renamePrompt'), s.title);
        if (name !== null && name.trim()) { s.title = name.trim().slice(0, 80); saveState(); renderAll(); }
        return;
      }
      state.activeId = id;
      state.editIndex = null;
      if (state.viewMode === 'grid') state.viewMode = 'single';
      saveState();
      renderAll();
    });

    $('chat-messages').addEventListener('click', async (e) => {
      const session = getActiveSession();
      if (await handleMessageClick(e, session)) return;
      const editBtn = e.target.closest('.edit-msg-btn');
      if (editBtn) { setEditMode(Number(editBtn.dataset.idx)); return; }
      if (e.target.closest('.regen-btn')) { regenerateLast(); }
    });

    $('empty-state').addEventListener('click', (e) => {
      const chip = e.target.closest('.starter-chip');
      if (chip) sendMessage(chip.dataset.prompt);
    });

    $('send-btn').addEventListener('click', () => sendMessage());
    $('stop-btn').addEventListener('click', () => stopSessionStream(state.activeId));
    $('cancel-edit-btn').addEventListener('click', cancelEdit);

    $('prompt-input').addEventListener('input', autoResizeInput);
    $('prompt-input').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        sendMessage();
      }
    });

    for (const id of ['param-system', 'param-thinking', 'param-thinking-budget', 'param-max-tokens',
      'param-temperature', 'param-top-p', 'param-top-k', 'param-rep-penalty']) {
      $(id).addEventListener('input', readSettingsFromInputs);
      $(id).addEventListener('change', readSettingsFromInputs);
    }
    $('reset-params-btn').addEventListener('click', () => {
      state.settings = { ...DEFAULT_SETTINGS };
      syncSettingsInputs();
      saveState();
    });

    $('health-pill').addEventListener('click', () => openHealthModal(true));
    $('health-close-btn').addEventListener('click', () => openHealthModal(false));
    $('health-refresh-btn').addEventListener('click', refreshHealth);
    $('health-modal').addEventListener('click', (e) => {
      if (e.target === $('health-modal')) openHealthModal(false);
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

    if (!state.sessions.length) createSession(true);
    bindEvents();
    syncSettingsInputs();
    renderAll();
    await loadModelInfo();
    await refreshHealth();
    updateModelUi();
    if (state.viewMode === 'grid') renderConcurrentGrid();
  }

  init();
})();
