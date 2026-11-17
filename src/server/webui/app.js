(() => {
  'use strict';

  const STORAGE_SESSIONS = 'aila.sessions.v1';
  const STORAGE_ACTIVE = 'aila.activeSessionId.v1';
  const STORAGE_SETTINGS = 'aila.settings.v1';
  const STORAGE_THEME = 'aila.theme.v1';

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

  const state = {
    sessions: [],
    activeId: null,
    settings: { ...DEFAULT_SETTINGS },
    server: { modelId: 'qwen3', contextLength: 4096, maxCompletionTokens: 1024 },
    streaming: false,
    abortController: null,
    editIndex: null,
    healthTimer: null,
    thinkTimer: null,
    lastHealth: null,
  };

  function uid() {
    return Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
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
    } catch { /* ignore storage quota errors */ }
  }

  function applyTheme(theme) {
    const t = theme === 'dark' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', t);
    $('theme-icon-sun').classList.toggle('hidden', t === 'light');
    $('theme-icon-moon').classList.toggle('hidden', t === 'dark');
    try { localStorage.setItem(STORAGE_THEME, t); } catch { /* ignore */ }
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

  function getActiveSession() {
    return state.sessions.find((s) => s.id === state.activeId) || null;
  }

  function createSession() {
    const s = { id: uid(), title: 'New Chat', createdAt: Date.now(), updatedAt: Date.now(), messages: [] };
    state.sessions.unshift(s);
    state.activeId = s.id;
    state.editIndex = null;
    saveState();
    renderAll();
    return s;
  }

  function ensureSession() {
    return getActiveSession() || createSession();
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

  function renderSessions() {
    const list = $('session-list');
    list.innerHTML = '';
    for (const s of state.sessions) {
      const item = document.createElement('div');
      item.className = 'session-item' + (s.id === state.activeId ? ' active' : '');
      item.dataset.id = s.id;
      item.setAttribute('role', 'listitem');
      item.innerHTML =
        '<span class="session-name">' + esc(s.title || 'New Chat') + '</span>' +
        '<span class="session-actions">' +
        '<button class="btn btn-ghost btn-xs rename-session-btn" type="button" title="Rename">Rename</button>' +
        '<button class="btn btn-ghost btn-xs delete-session-btn" type="button" title="Delete">&times;</button>' +
        '</span>';
      list.appendChild(item);
    }
  }

  function formatThinkHeader(msg, thinkingActive) {
    const sec = ((msg.thinkMs || 0) / 1000).toFixed(1);
    if (thinkingActive) return '<span class="pulse-dot"></span><span>Thinking... ' + sec + 's</span>';
    return '<span>Thought for ' + sec + 's</span>';
  }

  function buildAssistantInnerHtml(msg, idx, isLast, isLive) {
    const { reasoning, content, thinkingActive } = getMessageParts(msg, isLive);
    let html = '<div class="msg-bubble">';
    if (reasoning || thinkingActive) {
      const expanded = msg.thinkExpanded !== undefined ? msg.thinkExpanded : thinkingActive;
      html += '<div class="thinking-box" data-msg-idx="' + idx + '">' +
        '<button class="thinking-toggle" type="button">' +
        '<span class="thinking-label">' + formatThinkHeader(msg, thinkingActive) + '</span>' +
        '<span>' + (expanded ? 'Hide' : 'Show') + '</span>' +
        '</button>' +
        '<div class="thinking-body' + (expanded ? '' : ' hidden') + '">' + esc(reasoning) + '</div>' +
        '</div>';
    }
    if (content) {
      html += '<div class="msg-content">' + renderMd(content) + '</div>';
    } else if (isLive && !reasoning) {
      html += '<div class="msg-content muted">Generating...</div>';
    } else {
      html += '<div class="msg-content"></div>';
    }
    if (msg.error) {
      html += '<div class="msg-error">' + esc(msg.error) + '</div>';
    }
    html += '</div><div class="msg-footer">';
    if (!isLive) {
      html += '<button class="btn btn-ghost btn-xs copy-msg-btn" type="button" data-idx="' + idx + '">Copy</button>';
      if (isLast && !state.streaming) {
        html += '<button class="btn btn-ghost btn-xs regen-btn" type="button">Regenerate</button>';
      }
      if (msg.stopped) html += '<span class="muted">Stopped</span>';
      if (msg.usage) {
        const cached = msg.usage.prompt_tokens_details && msg.usage.prompt_tokens_details.cached_tokens
          ? ' (' + msg.usage.prompt_tokens_details.cached_tokens + ' cached)' : '';
        html += '<span class="muted">' + msg.usage.prompt_tokens + ' in' + cached + ' · ' +
          msg.usage.completion_tokens + ' out</span>';
      }
    }
    html += '</div>';
    return html;
  }

  function renderMessages() {
    const session = getActiveSession();
    const msgs = session ? session.messages : [];
    $('session-title').textContent = session ? session.title : 'New Chat';
    $('empty-state').classList.toggle('hidden', msgs.length > 0);
    const container = $('chat-messages');
    container.innerHTML = '';

    msgs.forEach((msg, idx) => {
      const el = document.createElement('div');
      const isLast = idx === msgs.length - 1;
      const isLive = state.streaming && isLast && msg.role === 'assistant';
      el.className = 'msg ' + (msg.role === 'user' ? 'msg-user' : 'msg-assistant');
      el.dataset.idx = String(idx);

      if (msg.role === 'user') {
        el.innerHTML =
          '<div class="msg-bubble">' + esc(msg.content) + '</div>' +
          '<div class="msg-footer">' +
          (!state.streaming
            ? '<button class="btn btn-ghost btn-xs edit-msg-btn" type="button" data-idx="' + idx + '">Edit</button>'
            : '') +
          '</div>';
      } else {
        el.innerHTML = buildAssistantInnerHtml(msg, idx, isLast, isLive);
      }
      container.appendChild(el);
    });
    scrollToBottom();
  }

  function updateLiveAssistantDom() {
    const session = getActiveSession();
    if (!session || !session.messages.length) return;
    const idx = session.messages.length - 1;
    const msg = session.messages[idx];
    const el = $('chat-messages').querySelector('.msg[data-idx="' + idx + '"]');
    if (!el) return;
    const scrollEl = $('chat-scroll');
    const nearBottom = scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 120;
    el.innerHTML = buildAssistantInnerHtml(msg, idx, true, true);
    if (nearBottom) scrollToBottom();
  }

  function scrollToBottom() {
    const el = $('chat-scroll');
    el.scrollTop = el.scrollHeight;
  }

  function renderComposerState() {
    $('send-btn').classList.toggle('hidden', state.streaming);
    $('stop-btn').classList.toggle('hidden', !state.streaming);
    $('edit-banner').classList.toggle('hidden', state.editIndex === null);
    $('clear-sessions-btn').disabled = state.streaming;
  }

  function renderAll() {
    renderSessions();
    renderMessages();
    renderComposerState();
  }

  function setEditMode(idx) {
    const session = getActiveSession();
    if (!session || state.streaming) return;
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

  function stopThinkTimer() {
    if (state.thinkTimer) {
      clearInterval(state.thinkTimer);
      state.thinkTimer = null;
    }
  }

  async function streamAssistantResponse(session) {
    const history = session.messages.slice();
    const assistantMsg = {
      id: uid(),
      role: 'assistant',
      content: '',
      reasoning: '',
      thinkMs: 0,
      thinkingActive: false,
      thinkExpanded: undefined,
      usage: null,
      error: null,
      stopped: false,
    };
    session.messages.push(assistantMsg);
    session.updatedAt = Date.now();
    state.streaming = true;
    state.abortController = new AbortController();
    renderAll();

    let thinkStartedAt = null;
    const ensureThinkTimer = () => {
      if (thinkStartedAt !== null) return;
      thinkStartedAt = performance.now();
      assistantMsg.thinkingActive = true;
      stopThinkTimer();
      state.thinkTimer = setInterval(() => {
        if (!assistantMsg.thinkingActive) return;
        assistantMsg.thinkMs = performance.now() - thinkStartedAt;
        const label = $('chat-messages').querySelector('.msg:last-child .thinking-label');
        if (label) label.innerHTML = formatThinkHeader(assistantMsg, true);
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
        signal: state.abortController.signal,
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
          updateLiveAssistantDom();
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
      state.streaming = false;
      state.abortController = null;
      session.updatedAt = Date.now();
      saveState();
      renderAll();
      refreshHealth();
    }
  }

  async function sendMessage(overrideText) {
    if (state.streaming) return;
    const text = (overrideText !== undefined ? overrideText : $('prompt-input').value).trim();
    if (!text) return;
    const session = ensureSession();

    if (state.editIndex !== null) {
      session.messages = session.messages.slice(0, state.editIndex);
      state.editIndex = null;
    }
    if (session.messages.length === 0) {
      session.title = text.replace(/\s+/g, ' ').slice(0, 36) + (text.length > 36 ? '...' : '');
    }
    session.messages.push({ id: uid(), role: 'user', content: text });
    if (overrideText === undefined) {
      $('prompt-input').value = '';
      autoResizeInput();
    }
    saveState();
    await streamAssistantResponse(session);
  }

  async function regenerateLast() {
    if (state.streaming) return;
    const session = getActiveSession();
    if (!session || !session.messages.length) return;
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
      $('health-body').innerHTML = '<p class="muted">Unable to reach /health.</p>';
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
    html += '<div class="health-card"><h3>Model &amp; Capacity</h3>' +
      kvRow('status', h.status) +
      kvRow('model', h.model) +
      kvRow('backend', h.backend) +
      kvRow('context_tokens', h.context_tokens) +
      kvRow('max_new_tokens', h.max_new_tokens) +
      kvRow('decode_batch', h.max_decode_batch_size) +
      kvRow('active_requests', h.active_requests) + '</div>';

    html += '<div class="health-card"><h3>Prefix Cache</h3>' +
      kvRow('enabled', pc.enabled ? 'yes' : 'no') +
      kvRow('hits', pc.hits ?? 0) +
      kvRow('reused_tokens', pc.reused_tokens ?? 0) +
      kvRow('idle_sessions', pc.idle_sessions ?? 0) + '</div>';

    html += '<div class="health-card"><h3>Memory Ledger</h3>' +
      kvRow('model_resident', formatBytes(mem.model_resident_device_bytes_at_load)) +
      kvRow('session_dev_resv', formatBytes(mem.session_device_reservation_bytes)) +
      kvRow('session_host_resv', formatBytes(mem.session_host_reservation_bytes)) +
      kvRow('max_device_bytes', mem.max_device_bytes ? formatBytes(mem.max_device_bytes) : 'unlimited');
    if (rm && rm.memory) {
      html += kvRow('live_device', formatBytes(rm.memory.device_bytes)) +
        kvRow('peak_device', formatBytes(rm.memory.peak_device_bytes));
    } else if (rm) {
      html += kvRow('runtime_state', rm.state || 'n/a');
    }
    html += '</div>';

    html += '<div class="health-card"><h3>Counters</h3>' +
      kvRow('admitted', cnt.admitted ?? 0) +
      kvRow('completed', cnt.completed ?? 0) +
      kvRow('failed', cnt.failed ?? 0) +
      kvRow('cancelled', cnt.cancelled ?? 0) +
      kvRow('rejected', cnt.rejected ?? 0) + '</div>';

    html += '<div class="health-card"><h3>Transport &amp; IPC</h3>' +
      kvRow('ipc_status', ipc.status ?? 'n/a') +
      kvRow('conn_active', conn.active ?? 0) +
      kvRow('conn_accepted', conn.accepted ?? 0) +
      kvRow('peak_pending', formatBytes(tr.peak_pending_bytes ?? 0)) +
      kvRow('pause_ticks', tr.pause_ticks ?? 0) + '</div>';
    html += '</div>';

    const recent = Array.isArray(h.recent_requests) ? h.recent_requests.slice().reverse() : [];
    html += '<div class="req-table-wrap"><table class="req-table"><thead><tr>' +
      '<th>Request ID</th><th>Status</th><th>Generated</th><th>Cached Prompt</th><th>Peak Pending</th><th>Pauses</th>' +
      '</tr></thead><tbody>';
    if (!recent.length) {
      html += '<tr><td colspan="6" class="muted">No completed requests yet</td></tr>';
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

  async function refreshHealth() {
    const pill = $('health-pill');
    try {
      const resp = await fetch('/health');
      const data = await resp.json();
      state.lastHealth = data;
      const ok = resp.ok && data.status === 'ok';
      pill.classList.toggle('ok', ok);
      pill.classList.toggle('err', !ok);
      $('health-pill-text').textContent = data.status + ' · ' + (data.active_requests ?? 0) + ' active';
      if (!$('health-modal').classList.contains('hidden')) {
        $('health-updated-at').textContent = 'Updated ' + new Date().toLocaleTimeString();
        renderHealthModal(data);
      }
    } catch {
      pill.classList.remove('ok');
      pill.classList.add('err');
      $('health-pill-text').textContent = 'offline';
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
    $('model-badge').textContent = state.server.modelId;
    $('context-hint').textContent = 'Context: ' + state.server.contextLength + ' · Max gen: ' + state.server.maxCompletionTokens;
    $('empty-model-meta').textContent = 'Model: ' + state.server.modelId + ' · Context: ' + state.server.contextLength + ' tokens';
    syncSettingsInputs();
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

    $('new-chat-btn').addEventListener('click', () => {
      if (!state.streaming) createSession();
    });

    $('clear-sessions-btn').addEventListener('click', () => {
      if (state.streaming) return;
      state.sessions = [];
      createSession();
    });

    $('session-list').addEventListener('click', (e) => {
      if (state.streaming) return;
      const item = e.target.closest('.session-item');
      if (!item) return;
      const id = item.dataset.id;
      if (e.target.closest('.delete-session-btn')) {
        state.sessions = state.sessions.filter((s) => s.id !== id);
        if (state.activeId === id) state.activeId = state.sessions[0] ? state.sessions[0].id : null;
        if (!state.sessions.length) createSession();
        else { saveState(); renderAll(); }
        return;
      }
      if (e.target.closest('.rename-session-btn')) {
        const s = state.sessions.find((x) => x.id === id);
        if (!s) return;
        const name = window.prompt('Rename session:', s.title);
        if (name !== null && name.trim()) { s.title = name.trim().slice(0, 80); saveState(); renderAll(); }
        return;
      }
      state.activeId = id;
      state.editIndex = null;
      saveState();
      renderAll();
    });

    $('chat-messages').addEventListener('click', async (e) => {
      const thinkBtn = e.target.closest('.thinking-toggle');
      if (thinkBtn) {
        const box = thinkBtn.closest('.thinking-box');
        const idx = Number(box.dataset.msgIdx);
        const session = getActiveSession();
        const body = box.querySelector('.thinking-body');
        const open = body.classList.toggle('hidden');
        if (session && session.messages[idx]) {
          session.messages[idx].thinkExpanded = !open;
          saveState();
        }
        thinkBtn.lastElementChild.textContent = open ? 'Show' : 'Hide';
        return;
      }

      const copyCodeBtn = e.target.closest('.copy-code-btn');
      if (copyCodeBtn) {
        const code = copyCodeBtn.closest('.code-block').querySelector('code').textContent;
        await navigator.clipboard.writeText(code).catch(() => {});
        copyCodeBtn.textContent = 'Copied';
        setTimeout(() => { copyCodeBtn.textContent = 'Copy'; }, 1200);
        return;
      }

      const copyMsgBtn = e.target.closest('.copy-msg-btn');
      if (copyMsgBtn) {
        const session = getActiveSession();
        const msg = session && session.messages[Number(copyMsgBtn.dataset.idx)];
        if (msg) {
          await navigator.clipboard.writeText(msg.content || '').catch(() => {});
          copyMsgBtn.textContent = 'Copied';
          setTimeout(() => { copyMsgBtn.textContent = 'Copy'; }, 1200);
        }
        return;
      }

      const editBtn = e.target.closest('.edit-msg-btn');
      if (editBtn) { setEditMode(Number(editBtn.dataset.idx)); return; }
      if (e.target.closest('.regen-btn')) { regenerateLast(); }
    });

    $('empty-state').addEventListener('click', (e) => {
      const chip = e.target.closest('.starter-chip');
      if (chip) sendMessage(chip.dataset.prompt);
    });

    $('send-btn').addEventListener('click', () => sendMessage());
    $('stop-btn').addEventListener('click', () => {
      if (state.abortController) state.abortController.abort();
    });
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
    const savedSessions = loadJson(STORAGE_SESSIONS, []);
    state.sessions = Array.isArray(savedSessions) ? savedSessions : [];
    const savedActive = localStorage.getItem(STORAGE_ACTIVE);
    state.activeId = state.sessions.some((s) => s.id === savedActive) ? savedActive : (state.sessions[0] ? state.sessions[0].id : null);
    const savedSettings = loadJson(STORAGE_SETTINGS, null);
    if (savedSettings && typeof savedSettings === 'object') {
      state.settings = { ...DEFAULT_SETTINGS, ...savedSettings };
    }
    if (!state.sessions.length) createSession();
    bindEvents();
    syncSettingsInputs();
    renderAll();
    await loadModelInfo();
    await refreshHealth();
  }

  init();
})();
