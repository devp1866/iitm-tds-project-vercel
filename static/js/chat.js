/**
 * static/js/chat.js  — Autolysis v2
 * Industry-standard AI chat panel.
 *
 * Features:
 *   - ChatGPT/Claude-style message layout (rows with avatars)
 *   - Streaming SSE (Fast mode) + LangChain agent (Agent mode)
 *   - Copy-to-clipboard on AI messages
 *   - Timestamps on each message
 *   - Clear history button
 *   - Welcome state + 2-column starter card grid
 *   - Model badge in header reflects current mode
 *   - Animated typing indicator, smooth scroll
 *   - Toast errors instead of inline error bubbles
 */

(function () {
  'use strict';

  let _jobId = null;
  let _filename = '';
  let _messages = [];  // [{role, content, ts}]
  let _isLoading = false;
  let _agentMode = false;

  const STARTER_CHIPS = [
    '🔍 What are the main patterns?',
    '📊 Which columns have outliers?',
    '🤖 What does clustering reveal?',
    '💡 3 actionable recommendations',
    '🔗 Strongest correlations?',
    '⚠️ Any data quality issues?',
  ];

  // ─── Public API ────────────────────────────────────────────────────────────

  function init(jobId, filename) {
    _jobId = jobId;
    _filename = filename || 'your dataset';

    // Update subtitle
    const sub = document.getElementById('chat-dataset-name');
    if (sub) sub.textContent = _filename;

    // Restore from session
    const saved = sessionStorage.getItem(`chat_${jobId}`);
    if (saved) {
      try { _messages = JSON.parse(saved); } catch { _messages = []; }
    } else {
      _messages = [];
    }

    _renderAll();
    _updateFabBadge();
  }

  function reset() {
    _jobId = null;
    _messages = [];
    const msgList = document.getElementById('chat-messages');
    if (msgList) {
      msgList.innerHTML = '';
      _appendWelcome();
    }
    _showStarters(true);
  }

  function toggleDrawer() {
    const drawer = document.getElementById('chat-drawer');
    if (!drawer) return;
    const isOpen = drawer.classList.contains('open');
    drawer.classList.toggle('open', !isOpen);
    if (!isOpen) {
      const badge = document.getElementById('chat-fab-badge');
      if (badge) badge.textContent = '';
      _showStarters(_messages.length === 0);
    }
  }

  function closeDrawer() {
    const drawer = document.getElementById('chat-drawer');
    if (drawer) drawer.classList.remove('open');
  }

  function clearHistory() {
    if (!_jobId) return;
    _messages = [];
    try { sessionStorage.removeItem(`chat_${_jobId}`); } catch {}
    const container = document.getElementById('chat-messages');
    if (container) { container.innerHTML = ''; _appendWelcome(); }
    _showStarters(true);
    _updateFabBadge();
    _showToast('Conversation cleared', 'info');
  }

  function setAgentMode(enabled) {
    _agentMode = !!enabled;
    const toggle = document.getElementById('agent-mode-toggle');
    if (toggle) toggle.checked = _agentMode;
    const label = document.getElementById('agent-mode-label');
    if (label) label.textContent = _agentMode ? '🤖 Agent mode' : '⚡ Fast mode';
    _updateModeBadge();
  }

  function toggleAgentMode() {
    setAgentMode(!_agentMode);
  }

  function toggleModeGuide() {
    const el = document.getElementById('chat-mode-guide');
    if (el) el.classList.toggle('hidden');
  }

  function runModeSuggestion(useAgent, promptText) {
    setAgentMode(useAgent);
    sendMessage(promptText);
  }

  // ─── Sending ───────────────────────────────────────────────────────────────

  async function sendMessage(content = null) {
    if (_isLoading || !_jobId) return;

    const inputEl = document.getElementById('chat-input');
    const text = content || (inputEl ? inputEl.value.trim() : '');
    if (!text) return;

    if (inputEl) { inputEl.value = ''; inputEl.style.height = 'auto'; }

    _showStarters(false);
    _hideWelcome();

    const ts = _timestamp();
    _messages.push({ role: 'user', content: text, ts });
    _appendUserRow(text, ts);
    _isLoading = true;
    _setSendDisabled(true);

    // Show typing indicator
    const typingEl = _showTyping();

    try {
      let fullReply = '';

      const serverAgentEnabled = window.AUTOLYSIS_CONFIG?.agentModeEnabled === true;

      if (_agentMode && serverAgentEnabled) {
        // ── Agent Mode ──────────────────────────────────────────────────────
        const res = await (window.AuthModule ? AuthModule.authenticatedFetch('/chat/agent', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: _jobId, question: text }),
        }) : fetch('/chat/agent', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: _jobId, question: text }),
        }));
        const data = await res.json();
        typingEl.remove();
        if (!res.ok || data.error) throw new Error(data.error || `Server error ${res.status}`);
        fullReply = data.answer || '';
        const modeNote = data.mode === 'agent'
          ? '\n\n<span class="msg-mode-tag">🤖 Computed by agent</span>'
          : '\n\n<span class="msg-mode-tag">📊 Stats mode</span>';
        const replyTs = _timestamp();
        _appendAssistantRow(fullReply, replyTs, modeNote);

      } else {
        if (_agentMode && !serverAgentEnabled) {
          _showToast('Python Agent disabled on server — answering via ⚡ Fast stats mode', 'info');
        }
        // ── Stream Mode (SSE) ───────────────────────────────────────────────
        const res = await (window.AuthModule ? AuthModule.authenticatedFetch('/chat/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: _jobId, messages: _messages }),
        }) : fetch('/chat/stream', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: _jobId, messages: _messages }),
        }));

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          typingEl.remove();
          throw new Error(errData.error || `Server error ${res.status}`);
        }

        typingEl.remove();

        // Create assistant row for streaming
        const replyTs = _timestamp();
        const { rowEl, bubbleEl } = _createStreamingRow(replyTs);
        const container = document.getElementById('chat-messages');

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop();

          for (const line of lines) {
            if (!line.startsWith('data: ')) continue;
            const payload = line.slice(6).trim();
            if (payload === '[DONE]') break;
            try {
              const parsed = JSON.parse(payload);
              if (parsed.error) throw new Error(parsed.error);
              if (parsed.token) {
                fullReply += parsed.token;
                bubbleEl.innerHTML = window.safeMarkdown
                    ? safeMarkdown(fullReply)
                    : _escapeHtml(fullReply).replace(/\n/g, '<br>');
                _scrollToBottom(container);
              }
            } catch (parseErr) {
              if (parseErr.message && !parseErr.message.includes('JSON')) throw parseErr;
            }
          }
        }

        // Add copy button + timestamp after streaming completes
        _finalizeStreamingRow(rowEl, fullReply, replyTs);
      }

      if (fullReply) {
        _messages.push({ role: 'assistant', content: fullReply, ts: _timestamp() });
        _saveHistory();
      }

      const drawer = document.getElementById('chat-drawer');
      if (drawer && !drawer.classList.contains('open')) _updateFabBadge();

    } catch (err) {
      if (typingEl.parentNode) typingEl.remove();
      _showToast(err.message || 'Something went wrong. Please try again.', 'error');
    } finally {
      _isLoading = false;
      _setSendDisabled(false);
    }
  }

  // ─── Rendering helpers ─────────────────────────────────────────────────────

  function _appendWelcome() {
    const container = document.getElementById('chat-messages');
    if (!container) return;
    let w = document.getElementById('chat-welcome');
    if (!w) {
      w = document.createElement('div');
      w.id = 'chat-welcome';
      w.className = 'chat-welcome';
      w.innerHTML = `
        <div class="chat-welcome-icon">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="rgba(186,223,255,0.7)" stroke-width="2">
            <path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>
          </svg>
        </div>
        <p class="chat-welcome-title">Ask AI about your data</p>
        <p class="chat-welcome-sub">I can find patterns, explain anomalies, suggest insights, and run exact calculations on your dataset.</p>`;
      container.appendChild(w);
    }
    w.style.display = 'flex';
  }

  function _hideWelcome() {
    const w = document.getElementById('chat-welcome');
    if (w) w.style.display = 'none';
  }

  function _appendUserRow(text, ts) {
    const container = document.getElementById('chat-messages');
    if (!container) return;

    const row = document.createElement('div');
    row.className = 'msg-row user';
    row.innerHTML = `
      <div class="msg-col">
        <div class="msg-bubble msg-user">${_escapeHtml(text)}</div>
        <div class="msg-meta">
          <span class="msg-time">${ts}</span>
        </div>
      </div>`;
    container.appendChild(row);
    _scrollToBottom(container);
  }

  function _appendAssistantRow(text, ts, extraHtml = '') {
    const container = document.getElementById('chat-messages');
    if (!container) return;

    const row = document.createElement('div');
    row.className = 'msg-row assistant';

    let parsedHtml = '';
    parsedHtml = window.safeMarkdown
      ? safeMarkdown(text)
      : _escapeHtml(text).replace(/\n/g, '<br>');

    row.innerHTML = `
      <div class="msg-avatar" aria-hidden="true">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#0a1520" stroke-width="2.5">
          <path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>
        </svg>
      </div>
      <div class="msg-col">
        <div class="msg-bubble msg-assistant markdown-body">${parsedHtml}${extraHtml}</div>
        <div class="msg-meta">
          <span class="msg-time">${ts}</span>
          <button class="msg-copy-btn" title="Copy response" aria-label="Copy response">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
            </svg>
          </button>
          <button class="msg-action-btn msg-regen-btn" title="Regenerate response" aria-label="Regenerate response">↻</button>
          <button class="msg-action-btn msg-fb-btn" data-vote="up" title="Useful" aria-label="Mark useful">👍</button>
          <button class="msg-action-btn msg-fb-btn" data-vote="down" title="Not useful" aria-label="Mark not useful">👎</button>
        </div>
      </div>`;
    _wireAssistantActions(row, text);
    container.appendChild(row);
    _scrollToBottom(container);
  }

  function _wireAssistantActions(containerEl, text) {
    const copyBtn = containerEl.querySelector('.msg-copy-btn');
    if (copyBtn) copyBtn.addEventListener('click', () => _copyText(copyBtn, text));
    const regenBtn = containerEl.querySelector('.msg-regen-btn');
    if (regenBtn) regenBtn.addEventListener('click', () => regenerateLast());
    containerEl.querySelectorAll('.msg-fb-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        containerEl.querySelectorAll('.msg-fb-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        _showToast(btn.dataset.vote === 'up' ? 'Thanks for the feedback!' : 'Feedback noted — try Regenerate or Agent mode.', 'info');
      });
    });
  }

  function regenerateLast() {
    if (_isLoading || !_jobId || _messages.length === 0) return;
    // Drop trailing assistant reply so we resend the last user prompt
    if (_messages[_messages.length - 1].role === 'assistant') {
      _messages.pop();
    }
    const lastUser = [..._messages].reverse().find(m => m.role === 'user');
    if (!lastUser) return;
    // Remove last user+assistant entries and re-submit cleanly
    while (_messages.length && _messages[_messages.length - 1].role !== 'user') {
      _messages.pop();
    }
    if (_messages.length && _messages[_messages.length - 1].role === 'user') {
      _messages.pop();
    }
    _saveHistory();
    _renderAll();
    sendMessage(lastUser.content);
  }

  function _createStreamingRow(ts) {
    const container = document.getElementById('chat-messages');
    if (!container) return { rowEl: document.createElement('div'), bubbleEl: document.createElement('div') };

    const row = document.createElement('div');
    row.className = 'msg-row assistant';
    row.innerHTML = `
      <div class="msg-avatar" aria-hidden="true">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#0a1520" stroke-width="2.5">
          <path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>
        </svg>
      </div>
      <div class="msg-col">
        <div class="msg-bubble msg-assistant markdown-body streaming">
          <span class="stream-cursor"></span>
        </div>
        <div class="msg-meta" style="opacity:0;">
          <span class="msg-time">${ts}</span>
        </div>
      </div>`;
    container.appendChild(row);
    _scrollToBottom(container);

    const bubbleEl = row.querySelector('.msg-bubble');
    return { rowEl: row, bubbleEl };
  }

  function _finalizeStreamingRow(rowEl, fullText, ts) {
    if (!rowEl) return;
    const bubble = rowEl.querySelector('.msg-bubble');
    if (bubble) bubble.classList.remove('streaming');
    const meta = rowEl.querySelector('.msg-meta');
    if (meta) {
      meta.innerHTML = `
        <span class="msg-time">${ts}</span>
        <button class="msg-copy-btn" title="Copy response" aria-label="Copy response">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
          </svg>
        </button>
        <button class="msg-action-btn msg-regen-btn" title="Regenerate response" aria-label="Regenerate response">↻</button>
        <button class="msg-action-btn msg-fb-btn" data-vote="up" title="Useful" aria-label="Mark useful">👍</button>
        <button class="msg-action-btn msg-fb-btn" data-vote="down" title="Not useful" aria-label="Mark not useful">👎</button>`;
      meta.style.opacity = '';
      _wireAssistantActions(meta, fullText);
    }
  }

  function _showTyping() {
    const container = document.getElementById('chat-messages');
    if (!container) return document.createElement('div');
    const el = document.createElement('div');
    el.className = 'msg-typing';
    el.innerHTML = '<div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>';
    container.appendChild(el);
    _scrollToBottom(container);
    return el;
  }

  function _renderAll() {
    const container = document.getElementById('chat-messages');
    if (!container) return;
    container.innerHTML = '';
    if (_messages.length === 0) {
      _appendWelcome();
    } else {
      _messages.forEach(msg => {
        if (msg.role === 'user') _appendUserRow(msg.content, msg.ts || '');
        else _appendAssistantRow(msg.content, msg.ts || '');
      });
    }
    _showStarters(_messages.length === 0);
  }

  // ─── Misc helpers ──────────────────────────────────────────────────────────

  function _showStarters(show) {
    const el = document.getElementById('chat-starters');
    if (el) el.style.display = show ? 'block' : 'none';
  }

  function _scrollToBottom(el) {
    if (!el) return;
    setTimeout(() => { el.scrollTop = el.scrollHeight; }, 40);
  }

  function _updateFabBadge() {
    const count = _messages.filter(m => m.role === 'assistant').length;
    const badge = document.getElementById('chat-fab-badge');
    if (badge) badge.textContent = count > 0 ? count : '';
  }

  function _updateModeBadge() {
    const dot = document.getElementById('chat-model-dot');
    const label = document.getElementById('chat-mode-label');
    const suggest = document.getElementById('chat-mode-suggest-text');
    const fastCard = document.getElementById('guide-card-fast');
    const agentCard = document.getElementById('guide-card-agent');
    const serverAgentEnabled = window.AUTOLYSIS_CONFIG?.agentModeEnabled === true;
    const statusBadge = document.getElementById('agent-server-status');

    if (dot) dot.className = 'chat-model-dot' + (_agentMode ? ' agent' : '');
    if (label) label.textContent = _agentMode ? '🤖 Agent' : '⚡ Fast';
    if (fastCard) fastCard.classList.toggle('active', !_agentMode);
    if (agentCard) agentCard.classList.toggle('active', _agentMode);
    if (statusBadge) {
      statusBadge.textContent = serverAgentEnabled ? '(Active)' : '(Stats fallback)';
      statusBadge.style.color = serverAgentEnabled ? 'var(--clr-mint)' : 'var(--clr-peach)';
    }
    if (suggest) {
      suggest.textContent = _agentMode
        ? (serverAgentEnabled
          ? '🤖 Agent: Executes Python/Pandas on rows — great for exact filters, sums & ratios'
          : '🤖 Agent (Stats fallback on server): Best for calculated metrics & grouped breakdowns')
        : '⚡ Fast: Streams ~1–2s answers — best for summaries, trends, why-questions & chart advice';
    }
  }

  function _setSendDisabled(disabled) {
    const btn = document.getElementById('chat-send-btn');
    if (btn) btn.disabled = disabled;
  }

  function _saveHistory() {
    try { sessionStorage.setItem(`chat_${_jobId}`, JSON.stringify(_messages)); } catch {}
  }

  function _timestamp() {
    const now = new Date();
    return now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  function _escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function _showToast(msg, type = 'error') {
    // Remove old toast
    const old = document.getElementById('chat-toast');
    if (old) old.remove();

    const toast = document.createElement('div');
    toast.id = 'chat-toast';
    const colors = {
      error: 'rgba(255,100,100,0.12)',
      info:  'rgba(186,223,255,0.08)',
    };
    const borders = {
      error: 'rgba(255,100,100,0.3)',
      info:  'rgba(186,223,255,0.2)',
    };
    const textColors = {
      error: '#ff9b9b',
      info:  'rgba(186,223,255,0.75)',
    };
    toast.style.cssText = `
      position:fixed; bottom:20px; left:50%; transform:translateX(-50%);
      padding:10px 18px; border-radius:10px;
      background:${colors[type] || colors.error};
      border:1px solid ${borders[type] || borders.error};
      color:${textColors[type] || textColors.error};
      font-size:0.8rem; z-index:999; max-width:320px; text-align:center;
      box-shadow:0 4px 24px rgba(0,0,0,0.4);
      animation:msg-in 0.25s ease;
    `;
    toast.textContent = msg;
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 4500);
  }

  // Copy to clipboard
  function _copyText(btn, text) {
    navigator.clipboard.writeText(text).then(() => {
      const original = btn.innerHTML;
      btn.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#4ade80" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>`;
      setTimeout(() => { btn.innerHTML = original; }, 2000);
    }).catch(() => _showToast('Copy failed', 'error'));
  }

  // ─── Input event wiring ────────────────────────────────────────────────────

  document.addEventListener('DOMContentLoaded', () => {
    const inputEl = document.getElementById('chat-input');
    if (inputEl) {
      inputEl.addEventListener('keydown', e => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          sendMessage();
        }
      });
      inputEl.addEventListener('input', () => {
        inputEl.style.height = 'auto';
        inputEl.style.height = Math.min(inputEl.scrollHeight, 110) + 'px';
      });
    }

    // Build starter grid
    const chipsContainer = document.getElementById('starter-chips');
    if (chipsContainer) {
      STARTER_CHIPS.forEach(q => {
        const chip = document.createElement('button');
        chip.className = 'chip';
        chip.textContent = q;
        chip.addEventListener('click', () => sendMessage(q));
        chipsContainer.appendChild(chip);
      });
    }

    // Sync agent mode toggle label & initial guide status
    const agentToggle = document.getElementById('agent-mode-toggle');
    if (agentToggle) {
      agentToggle.addEventListener('change', function () {
        setAgentMode(this.checked);
      });
    }
    _updateModeBadge();
  });

  // ─── Public exports ────────────────────────────────────────────────────────
  window.ChatModule = {
    init,
    reset,
    toggleDrawer,
    closeDrawer,
    clearHistory,
    sendMessage,
    setAgentMode,
    toggleAgentMode,
    toggleModeGuide,
    runModeSuggestion,
    _copyText,   // exposed for inline onclick handlers
  };
})();
