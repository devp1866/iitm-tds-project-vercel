/**
 * static/js/chat.js
 * AI chat panel: drawer, message history, starter chips.
 * Supports two modes:
 *   - Stream Mode  (/chat/stream)   — fast, context-based SSE streaming
 *   - Agent Mode   (/chat/agent)    — LangChain agent executes Python code for exact answers
 */

(function () {
  'use strict';

  let _jobId = null;
  let _messages = [];  // [{role, content}]
  let _isLoading = false;
  let _agentMode = false;   // false = stream mode, true = agent/code-exec mode

  const STARTER_CHIPS = [
    'What are the main patterns in this dataset?',
    'Which columns have the most outliers?',
    'What does the clustering reveal about the data?',
    'Give me 3 actionable recommendations.',
    'Which features are most correlated?',
  ];

  function init(jobId) {
    _jobId = jobId;

    // Restore history from sessionStorage
    const saved = sessionStorage.getItem(`chat_${jobId}`);
    if (saved) {
      try { _messages = JSON.parse(saved); } catch { _messages = []; }
    } else {
      _messages = [];
    }

    _renderMessages();
    _updateFabBadge();
  }

  function reset() {
    _jobId = null;
    _messages = [];
    const msgList = document.getElementById('chat-messages');
    if (msgList) msgList.innerHTML = '';
    _showStarters(true);
  }

  // ─── Drawer Toggle ──────────────────────────────────────────────────────────
  function toggleDrawer() {
    const drawer = document.getElementById('chat-drawer');
    if (!drawer) return;
    const isOpen = drawer.classList.contains('open');
    drawer.classList.toggle('open', !isOpen);

    // Clear badge when opening
    if (!isOpen) {
      const badge = document.getElementById('chat-fab-badge');
      if (badge) badge.textContent = '';
    }

    // Show/hide starters if no messages
    _showStarters(_messages.length === 0);
  }

  function closeDrawer() {
    const drawer = document.getElementById('chat-drawer');
    if (drawer) drawer.classList.remove('open');
  }

  // ─── Sending Messages ────────────────────────────────────────────────────────
  async function sendMessage(content = null) {
    if (_isLoading || !_jobId) return;

    const inputEl = document.getElementById('chat-input');
    const text = content || (inputEl ? inputEl.value.trim() : '');
    if (!text) return;

    if (inputEl) inputEl.value = '';

    // Hide starter chips
    _showStarters(false);

    _messages.push({ role: 'user', content: text });
    _appendUserBubble(text);
    _isLoading = true;

    // Create the assistant bubble immediately for streaming into
    const assistantBubble = _createStreamingBubble();

    try {
      let fullReply = '';

      if (_agentMode) {
        // ── Agent Mode: LangChain DataFrame agent executes real Python code ──
        const res = await fetch('/chat/agent', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: _jobId, question: text }),
        });
        const data = await res.json();
        if (!res.ok || data.error) throw new Error(data.error || `Server error ${res.status}`);
        fullReply = data.answer || '';
        const modeTag = data.mode === 'agent'
          ? '<span style="font-size:9px;opacity:0.5;display:block;margin-top:4px">🤖 Agent mode — code executed</span>'
          : '<span style="font-size:9px;opacity:0.5;display:block;margin-top:4px">📊 Stats mode</span>';
        try {
          assistantBubble.innerHTML = marked.parse(fullReply) + modeTag;
        } catch {
          assistantBubble.textContent = fullReply;
        }
        _scrollToBottom(document.getElementById('chat-messages'));

      } else {
        // ── Stream Mode: fast SSE streaming from Gemini ──────────────────────
        const res = await fetch('/chat/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: _jobId, messages: _messages }),
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.error || `Server error ${res.status}`);
        }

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
                try {
                  assistantBubble.innerHTML = marked.parse(fullReply);
                } catch {
                  assistantBubble.textContent = fullReply;
                }
                _scrollToBottom(document.getElementById('chat-messages'));
              }
            } catch (parseErr) {
              if (parseErr.message && !parseErr.message.includes('JSON')) throw parseErr;
            }
          }
        }
      }

      // Save completed message to history
      if (fullReply) {
        _messages.push({ role: 'assistant', content: fullReply });
        try { sessionStorage.setItem(`chat_${_jobId}`, JSON.stringify(_messages)); } catch {}
      }

      // Update badge if drawer is closed
      const drawer = document.getElementById('chat-drawer');
      if (drawer && !drawer.classList.contains('open')) _updateFabBadge();

    } catch (err) {
      assistantBubble.remove();
      _appendErrorBubble(err.message);
    } finally {
      _isLoading = false;
    }
  }

  function _createStreamingBubble() {
    const container = document.getElementById('chat-messages');
    if (!container) return document.createElement('div');
    const el = document.createElement('div');
    el.className = 'msg-bubble msg-assistant markdown-body streaming';
    // Blinking cursor while streaming
    el.innerHTML = '<span class="stream-cursor"></span>';
    container.appendChild(el);
    _scrollToBottom(container);
    return el;
  }

  function _appendUserBubble(text) {
    const container = document.getElementById('chat-messages');
    if (!container) return;
    const el = document.createElement('div');
    el.className = 'msg-bubble msg-user';
    el.textContent = text;
    container.appendChild(el);
    _scrollToBottom(container);
  }

  function _appendAssistantBubble(text) {
    const container = document.getElementById('chat-messages');
    if (!container) return;
    const el = document.createElement('div');
    el.className = 'msg-bubble msg-assistant markdown-body';
    try { el.innerHTML = marked.parse(text); } catch { el.textContent = text; }
    container.appendChild(el);
    _scrollToBottom(container);

    // Update badge if drawer is closed
    const drawer = document.getElementById('chat-drawer');
    if (drawer && !drawer.classList.contains('open')) {
      _updateFabBadge();
    }
  }

  function _appendErrorBubble(msg) {
    const container = document.getElementById('chat-messages');
    if (!container) return;
    const el = document.createElement('div');
    el.className = 'msg-bubble msg-assistant';
    el.style.cssText = 'border-color:rgba(255,123,123,0.25); color:var(--clr-error)';
    el.textContent = `Error: ${msg}`;
    container.appendChild(el);
    _scrollToBottom(container);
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

  function _renderMessages() {
    const container = document.getElementById('chat-messages');
    if (!container) return;
    container.innerHTML = '';
    _messages.forEach(msg => {
      if (msg.role === 'user') _appendUserBubble(msg.content);
      else _appendAssistantBubble(msg.content);
    });
    _showStarters(_messages.length === 0);
  }

  function _showStarters(show) {
    const el = document.getElementById('chat-starters');
    if (el) el.style.display = show ? 'block' : 'none';
  }

  function _scrollToBottom(el) {
    setTimeout(() => { el.scrollTop = el.scrollHeight; }, 50);
  }

  function _updateFabBadge() {
    const assistantCount = _messages.filter(m => m.role === 'assistant').length;
    const badge = document.getElementById('chat-fab-badge');
    if (badge) badge.textContent = assistantCount > 0 ? assistantCount : '';
  }

  // ─── Input Handling ──────────────────────────────────────────────────────────
  document.addEventListener('DOMContentLoaded', () => {
    const inputEl = document.getElementById('chat-input');
    if (inputEl) {
      inputEl.addEventListener('keydown', e => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          sendMessage();
        }
      });
      // Auto-resize
      inputEl.addEventListener('input', () => {
        inputEl.style.height = 'auto';
        inputEl.style.height = Math.min(inputEl.scrollHeight, 100) + 'px';
      });
    }

    // Render starter chips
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
  });

  function setAgentMode(enabled) {
    _agentMode = !!enabled;
  }

  // Public API
  window.ChatModule = { init, reset, toggleDrawer, closeDrawer, sendMessage, setAgentMode };
})();
