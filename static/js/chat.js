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

  let _previewOnlyTable = false;
  let _manualLocalFile = null;

  function _ct(key, fallback) {
    if (window.I18N?.t) {
      const v = I18N.t(key);
      if (v && v !== key) return v;
    }
    return fallback;
  }

  function _safeTableName(name) {
    const stem = String(name || 'dataset').replace(/\.[^/.]+$/, '').toLowerCase()
      .replace(/[^a-z0-9_]+/g, '_').replace(/^_+|_+$/g, '');
    return (!stem || /^\d/.test(stem) ? 't_' + (stem || 'dataset') : stem).slice(0, 36);
  }

  function _renderWasmNotice(kind, text, opts = {}) {
    const el = document.getElementById('chat-wasm-notice');
    if (!el) return;
    if (!text) {
      el.classList.add('hidden');
      el.innerHTML = '';
      return;
    }
    el.className = `wasm-notice wasm-notice-${kind}`;
    el.innerHTML = '';
    const msg = document.createElement('div');
    msg.className = 'wasm-notice-text';
    msg.textContent = text;
    el.appendChild(msg);

    const actions = document.createElement('div');
    actions.className = 'wasm-notice-actions';
    if (opts.showAttach) {
      const attachBtn = document.createElement('button');
      attachBtn.type = 'button';
      attachBtn.className = 'btn btn-secondary btn-sm';
      attachBtn.textContent = _ct('sql_attach_file_btn', 'Attach local file');
      const fileInput = document.createElement('input');
      fileInput.type = 'file';
      fileInput.accept = '.csv,.tsv,.json,.parquet';
      fileInput.className = 'hidden';
      attachBtn.addEventListener('click', () => fileInput.click());
      fileInput.addEventListener('change', async () => {
        const f = fileInput.files?.[0];
        fileInput.value = '';
        if (f) await attachLocalFile(f);
      });
      actions.appendChild(attachBtn);
      actions.appendChild(fileInput);
    }
    if (opts.showFastSwitch) {
      const fastBtn = document.createElement('button');
      fastBtn.type = 'button';
      fastBtn.className = 'btn btn-ghost btn-sm';
      fastBtn.textContent = _ct('sql_switch_fast_btn', 'Use Fast mode');
      fastBtn.addEventListener('click', () => setAgentMode(false));
      actions.appendChild(fastBtn);
    }
    if (actions.childNodes.length) el.appendChild(actions);
    el.classList.remove('hidden');
  }

  async function attachLocalFile(file) {
    if (!file || !window.DuckDBClient) return;
    try {
      _renderWasmNotice('info', _ct('sql_wasm_loading', 'Loading DuckDB-WASM locally (~5.0 MB, cached)…'));
      await DuckDBClient.ensureReady(msg => _renderWasmNotice('info', String(msg)));
      const tbl = _safeTableName(file.name);
      await DuckDBClient.registerFile(tbl, file);
      _manualLocalFile = file;
      _previewOnlyTable = false;
      _renderWasmNotice('ok', `Ready: ${file.name} loaded locally as "${tbl}". 0 raw rows uploaded.`);
    } catch (err) {
      _renderWasmNotice('warn', `Could not load local file: ${err.message || err}`);
    }
  }

  async function _ensureLocalTables() {
    if (!window.DuckDBClient) throw new Error('Local SQL engine is not available.');
    const support = DuckDBClient.checkSupport();
    if (!support.supported) {
      throw new Error(_ct('sql_wasm_unsupported', 'WebAssembly is unavailable in this browser. Use Fast mode instead.'));
    }
    await DuckDBClient.ensureReady(msg => _renderWasmNotice('info', String(msg)));

    let tables = DuckDBClient.getRegisteredTables?.() || [];
    if (tables.length) return { tables, previewOnly: _previewOnlyTable };

    const localFile = _manualLocalFile || window.AutolysisLocalData?.getLocalFile?.();
    if (localFile && /\.(csv|tsv|json|parquet)$/i.test(localFile.name)) {
      const tbl = _safeTableName(localFile.name);
      await DuckDBClient.registerFile(tbl, localFile);
      _previewOnlyTable = false;
      tables = DuckDBClient.getRegisteredTables?.() || [];
      return { tables, previewOnly: false };
    }

    const preview = window.AutolysisLocalData?.getPreviewSnapshot?.();
    if (preview?.rows?.length && preview?.fields?.length) {
      const tbl = _safeTableName(preview.filename || _filename);
      await DuckDBClient.registerRows(tbl, preview.rows, preview.fields);
      _previewOnlyTable = true;
      tables = DuckDBClient.getRegisteredTables?.() || [];
      return { tables, previewOnly: true };
    }

    return { tables: [], needsFile: true };
  }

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
      try {
        const parsed = JSON.parse(saved);
        _messages = Array.isArray(parsed) ? parsed : [];
      } catch {
        _messages = [];
      }
    } else {
      _messages = [];
    }

    _renderAll();
    _updateFabBadge();
  }

  function reset() {
    _jobId = null;
    _messages = [];
    _manualLocalFile = null;
    _previewOnlyTable = false;
    try { window.DuckDBClient?.terminate?.(); } catch {}
    _renderWasmNotice('', '');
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
    const toggle = document.getElementById('agent-mode-toggle');
    if (enabled && window.DuckDBClient?.checkSupport) {
      const support = DuckDBClient.checkSupport();
      if (!support.supported) {
        _agentMode = false;
        if (toggle) {
          toggle.checked = false;
          toggle.disabled = true;
          toggle.title = _ct('sql_wasm_unsupported', 'WebAssembly unsupported — Fast mode stays active.');
        }
        _renderWasmNotice('warn', `${_ct('sql_wasm_unsupported', 'WebAssembly unsupported in this browser.')} (${(support.reasons || []).join(', ')})`);
        _updateModeBadge();
        return;
      }
      if (support.constrained) {
        _renderWasmNotice(
          'warn',
          `${_ct('sql_constrained_warn', 'Low-memory or slow network detected')}: ${(support.reasons || []).join(', ')}. First run downloads ${support.wasmSizeNote || '~5.0 MB (cached)'}.`,
          { showFastSwitch: true, showAttach: !window.AutolysisLocalData?.getLocalFile?.() }
        );
      } else {
        const hasLocal = Boolean(_manualLocalFile || window.AutolysisLocalData?.getLocalFile?.() || DuckDBClient.getRegisteredTables?.().length);
        _renderWasmNotice(
          'info',
          _ct('sql_wasm_size_note', 'Local SQL loads ~5.0 MB DuckDB-WASM once (cached). 0 raw rows sent to AI.'),
          { showAttach: !hasLocal }
        );
      }
    } else if (!enabled) {
      _renderWasmNotice('', '');
    }

    _agentMode = !!enabled;
    if (toggle) toggle.checked = _agentMode;
    const label = document.getElementById('agent-mode-label');
    if (label) {
      label.textContent = _agentMode
        ? _ct('chat_mode_sql_label', 'Local SQL')
        : _ct('chat_mode_fast_label', 'Fast mode');
    }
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
    const hasLocalTables = Boolean(window.DuckDBClient?.getRegisteredTables?.().length);
    if (_isLoading || (!_jobId && !(_agentMode && hasLocalTables))) return;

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

      if (_agentMode) {
        const reg = await _ensureLocalTables();
        if (reg.needsFile) {
          typingEl.remove();
          _renderWasmNotice('warn', _ct('sql_needs_file', 'Attach your local CSV, TSV, JSON, or Parquet file to run queries on-device.'), { showAttach: true, showFastSwitch: true });
          _appendSqlFallbackRow(text, _ct('sql_needs_file_card', 'No local dataset is loaded in this tab (e.g., opened from a URL). Attach the file above or switch to Fast mode.'));
          return;
        }
        const tablesSchema = reg.tables.map(t => ({ name: t.name, columns: (t.columns || []).map(c => ({ name: c.name, type: String(c.type || '') })) }));
        const fetcher = window.AuthModule ? AuthModule.authenticatedFetch : fetch;

        const callSqlApi = async (prevSql = null, prevErr = null) => {
          const payload = { question: text, tables_schema: tablesSchema };
          if (_jobId) payload.job_id = _jobId;
          if (prevSql && prevErr) { payload.previous_sql = prevSql; payload.previous_error = String(prevErr).slice(0, 400); }
          const r = await fetcher('/chat/sql', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
          });
          const d = await r.json().catch(() => ({}));
          if (!r.ok || d.error) throw new Error(d.error || `SQL API error (${r.status})`);
          return d;
        };

        const runSqlLocal = async sqlText => {
          const check = DuckDBClient.validateReadonlySql(sqlText);
          if (!check.valid) {
            const secErr = new Error(check.error || 'Blocked non-read-only SQL.');
            secErr.noRetry = true;
            throw secErr;
          }
          return await DuckDBClient.query(check.sql, { timeoutMs: 10000, maxRows: 1000 });
        };

        let apiRes = await callSqlApi();
        let execRes;
        let retried = false;
        try {
          execRes = await runSqlLocal(apiRes.sql);
        } catch (firstErr) {
          if (firstErr.noRetry || /timeout/i.test(String(firstErr.message))) {
            typingEl.remove();
            _appendSqlFallbackRow(text, `Local SQL stopped: ${firstErr.message}`);
            return;
          }
          retried = true;
          try {
            apiRes = await callSqlApi(apiRes.sql, firstErr.message || String(firstErr));
            execRes = await runSqlLocal(apiRes.sql);
          } catch (retryErr) {
            typingEl.remove();
            _appendSqlFallbackRow(text, `Could not run SQL locally after 1 retry (${retryErr.message}).`);
            return;
          }
        }

        typingEl.remove();
        _renderWasmNotice('', '');
        _appendSqlResultRow({
          explanation: apiRes.explanation || '',
          sql: execRes.sql || apiRes.sql,
          columns: execRes.columns || [],
          rows: execRes.rows || [],
          rowCount: execRes.rowCount ?? (execRes.rows || []).length,
          truncated: Boolean(execRes.truncated),
          durationMs: execRes.durationMs ?? 0,
          suggestedChart: apiRes.suggested_chart || null,
          previewOnly: Boolean(reg.previewOnly),
          retried,
        });
        // Zero-leakage invariant: never push raw table rows into _messages sent to /chat/stream!
        _messages.push({
          role: 'assistant',
          content: `${apiRes.explanation || 'Local SQL executed.'} (Executed locally: ${execRes.rowCount ?? 0} rows returned; 0 raw rows sent to AI.)`,
          ts: _timestamp(),
        });
        _saveHistory();
        return;
      } else {
        // ── Stream Mode (SSE) — cap history to last 20 messages (server MAX_CHAT_MESSAGES) ─
        const payloadMessages = _messages.slice(-20).map(m => ({ role: m.role, content: m.content }));
        const res = await (window.AuthModule ? AuthModule.authenticatedFetch('/chat/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: _jobId, messages: payloadMessages }),
        }) : fetch('/chat/stream', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: _jobId, messages: payloadMessages }),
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

  function _appendSqlResultRow(res) {
    const container = document.getElementById('chat-messages');
    if (!container) return;
    const row = document.createElement('div');
    row.className = 'msg-row assistant';

    const expHtml = res.explanation
      ? (window.safeMarkdown ? safeMarkdown(res.explanation) : _escapeHtml(res.explanation))
      : '';
    const badges = [
      `<span class="sql-privacy-badge">${_escapeHtml(_ct('sql_executed_local_badge', 'Executed locally — 0 raw rows sent to AI'))}</span>`,
      `<span class="sql-meta-pill">${_escapeHtml(String(res.rowCount))} rows · ${_escapeHtml(String(Math.round(res.durationMs)))}ms</span>`,
    ];
    if (res.previewOnly) badges.push(`<span class="sql-meta-pill sql-pill-warn">Preview rows only</span>`);
    if (res.truncated) badges.push(`<span class="sql-meta-pill sql-pill-warn">Capped at 1,000 rows</span>`);
    if (res.retried) badges.push(`<span class="sql-meta-pill">Auto-corrected once</span>`);

    const ths = res.columns.map(c => `<th>${_escapeHtml(String(c))}</th>`).join('');
    const trs = res.rows.slice(0, 1000).map(r =>
      `<tr>${res.columns.map(c => `<td>${_escapeHtml(r[c] === null || r[c] === undefined ? '—' : String(r[c]))}</td>`).join('')}</tr>`
    ).join('');
    const tableHtml = res.rows.length
      ? `<div class="sql-table-wrap"><table class="sql-result-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`
      : `<div class="sql-empty-note">${_escapeHtml(_ct('sql_zero_rows', 'Query returned 0 rows.'))}</div>`;

    row.innerHTML = `
      <div class="msg-avatar" aria-hidden="true"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#081119" stroke-width="2.5"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg></div>
      <div class="msg-col sql-msg-col">
        <div class="msg-bubble msg-assistant markdown-body sql-bubble">
          ${expHtml ? `<div class="sql-explanation">${expHtml}</div>` : ''}
          <div class="sql-badges-row">${badges.join('')}</div>
          <details class="sql-details">
            <summary>${_escapeHtml(_ct('sql_view_executed', 'View SQL executed'))}</summary>
            <div class="sql-code-wrap">
              <button type="button" class="sql-copy-btn" aria-label="Copy SQL">${_escapeHtml(_ct('btn_copy', 'Copy'))}</button>
              <pre class="sql-code-pre" dir="ltr"><code></code></pre>
            </div>
          </details>
          <div class="sql-inline-chart hidden"></div>
          ${tableHtml}
        </div>
        <div class="msg-meta"><span class="msg-time">${_timestamp()}</span></div>
      </div>`;

    const codeEl = row.querySelector('.sql-code-pre code');
    if (codeEl) codeEl.textContent = res.sql || '';
    const copyBtn = row.querySelector('.sql-copy-btn');
    if (copyBtn) copyBtn.addEventListener('click', () => _copyText(copyBtn, res.sql || ''));
    container.appendChild(row);

    const chartMount = row.querySelector('.sql-inline-chart');
    if (chartMount && res.suggestedChart && window.ChartsModule?.renderInlineSqlChart) {
      if (ChartsModule.renderInlineSqlChart(chartMount, res.suggestedChart, res.columns, res.rows)) {
        chartMount.classList.remove('hidden');
      }
    }
    _scrollToBottom(container);
  }

  function _appendSqlFallbackRow(originalQuestion, reason) {
    const container = document.getElementById('chat-messages');
    if (!container) return;
    const row = document.createElement('div');
    row.className = 'msg-row assistant';
    row.innerHTML = `
      <div class="msg-avatar" aria-hidden="true"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#081119" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg></div>
      <div class="msg-col">
        <div class="msg-bubble msg-assistant sql-fallback-bubble">
          <p class="sql-fallback-text"></p>
          <button type="button" class="btn btn-secondary btn-sm sql-fallback-btn">${_escapeHtml(_ct('sql_answer_fast_btn', 'Answer in Fast mode'))}</button>
        </div>
      </div>`;
    row.querySelector('.sql-fallback-text').textContent = reason;
    row.querySelector('.sql-fallback-btn').addEventListener('click', () => {
      setAgentMode(false);
      sendMessage(originalQuestion);
    });
    container.appendChild(row);
    _scrollToBottom(container);
  }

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
    const statusBadge = document.getElementById('agent-server-status');
    const support = window.DuckDBClient?.checkSupport?.();

    if (dot) dot.className = 'chat-model-dot' + (_agentMode ? ' agent' : '');
    if (label) label.textContent = _agentMode ? _ct('chat_mode_sql_short', 'SQL') : _ct('chat_mode_fast_short', 'Fast');
    if (fastCard) fastCard.classList.toggle('active', !_agentMode);
    if (agentCard) agentCard.classList.toggle('active', _agentMode);
    if (statusBadge) {
      if (support && !support.supported) {
        statusBadge.textContent = '(Unavailable)';
        statusBadge.style.color = 'var(--accent-peach)';
      } else {
        statusBadge.textContent = '(On-device)';
        statusBadge.style.color = 'var(--accent-mint)';
      }
    }
    if (suggest) {
      suggest.textContent = _agentMode
        ? _ct('chat_suggest_sql', 'Local SQL: Gemini writes SQL from schema only; DuckDB-WASM runs on your device (0 raw rows sent).')
        : _ct('chat_suggest_fast', 'Fast: Streams ~1–2s answers from aggregate stats (0 MB download).');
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
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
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
      if (window.DuckDBClient?.checkSupport && !DuckDBClient.checkSupport().supported) {
        agentToggle.disabled = true;
        agentToggle.title = _ct('sql_wasm_unsupported', 'WebAssembly unsupported — Fast mode stays active.');
      }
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
    attachLocalFile,
    _copyText,   // exposed for inline onclick handlers
  };
})();
