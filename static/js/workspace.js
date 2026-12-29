/**
 * static/js/workspace.js — Autolysis v2 (Phase 5)
 * Client module for the opt-in persistent /workspace console backed by /api/v1.
 */
(function () {
  'use strict';

  let _workspaces = [];
  let _lastCreditBalance = null;

  function _esc(val) {
    if (window.escapeHtml) return window.escapeHtml(val);
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function _fmtNum(val) {
    if (val === null || val === undefined) return 'Unlimited';
    if (typeof val === 'number') {
      return window.I18N?.formatNumber ? I18N.formatNumber(val, { maximumFractionDigits: 2 }) : val.toLocaleString();
    }
    return String(val);
  }

  function _fmtBytes(bytes) {
    const n = Number(bytes || 0);
    if (!Number.isFinite(n) || n <= 0) return '0 B';
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  function _fmtDate(iso) {
    if (!iso) return '—';
    try {
      return window.I18N?.formatDateTime ? I18N.formatDateTime(iso) : new Date(iso).toLocaleString();
    } catch {
      return String(iso);
    }
  }

  function _setStatus(id, text, tone = 'info') {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text || '';
    el.className = `ws-status-line${text ? ` ws-status-${tone}` : ''}`;
  }

  async function _api(path, options = {}) {
    const fetcher = window.AuthModule?.authenticatedFetch || fetch;
    const controller = new AbortController();
    const timeoutMs = options.timeoutMs || 15000;
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const { timeoutMs: _drop, ...fetchOpts } = options;
    try {
      const res = await fetcher(path, { ...fetchOpts, signal: controller.signal });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.error || `Request failed (HTTP ${res.status})`);
      }
      return data;
    } catch (err) {
      if (err && err.name === 'AbortError') {
        throw new Error('Request timed out. The server may be waking up — please retry.');
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  async function _copyText(text) {
    if (navigator.clipboard?.writeText) {
      try { await navigator.clipboard.writeText(text); return true; } catch {}
    }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      return Boolean(ok);
    } catch {
      return false;
    }
  }

  function _showErrorBanner(msg) {
    const banner = document.getElementById('ws-error-banner');
    const textEl = document.getElementById('ws-error-text');
    if (textEl) textEl.textContent = msg || '';
    if (banner) banner.classList.toggle('hidden', !msg);
  }

  function _toggleAuthViews(isSignedIn) {
    document.getElementById('ws-loading-state')?.classList.add('hidden');
    document.getElementById('ws-guest-state')?.classList.toggle('hidden', isSignedIn);
    document.getElementById('ws-app-state')?.classList.toggle('hidden', !isSignedIn);
    if (!isSignedIn) _showErrorBanner('');
  }

  function _renderCreditStrip(data) {
    const planBadge = document.getElementById('ws-credit-plan-badge');
    const balEl = document.getElementById('ws-credit-balance');
    const pillEl = document.getElementById('ws-credit-unbranded-pill');
    const zeroBanner = document.getElementById('ws-credit-zero-banner');
    const countEl = document.getElementById('ws-ledger-count');
    const tbody = document.getElementById('ws-ledger-tbody');
    const statusEl = document.getElementById('ws-credit-status');

    const tierLabel = String(data.plan_tier || 'free').replace(/_/g, ' ').toUpperCase();
    const balance = Number(data.report_credits_balance ?? 0);
    const unbranded = Boolean(data.unbranded_exports);
    const ledger = Array.isArray(data.report_credits_ledger) ? data.report_credits_ledger : [];
    _lastCreditBalance = balance;

    if (planBadge) {
      planBadge.className = `badge ${data.plan_tier && data.plan_tier !== 'free' ? 'badge-sky' : 'badge-slate'}`;
      planBadge.textContent = `PLAN: ${tierLabel}`;
    }
    if (balEl) {
      balEl.innerHTML = `<bdi dir="ltr">${_esc(_fmtNum(balance))}</bdi>`;
    }
    if (pillEl) {
      if (unbranded) {
        pillEl.className = 'badge badge-zero-rows';
        pillEl.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg><span>Unbranded PPTX &amp; PDF: Active</span>';
      } else {
        pillEl.className = 'badge badge-slate';
        pillEl.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg><span>Unbranded exports: Branded tier</span>';
      }
    }
    if (zeroBanner) {
      zeroBanner.classList.toggle('hidden', balance !== 0);
    }
    if (statusEl) {
      statusEl.textContent = '';
      statusEl.classList.add('hidden');
    }
    if (countEl) {
      countEl.innerHTML = `<bdi dir="ltr">${_esc(_fmtNum(ledger.length))}</bdi>`;
    }
    if (!tbody) return;
    if (!ledger.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="ws-empty-cell">No credit activity yet. Failed AI queries never deduct credits.</td></tr>';
      return;
    }
    tbody.innerHTML = ledger.map(entry => {
      const d = Number(entry.delta ?? 0);
      const cls = d > 0 ? 'ws-delta-pos' : (d < 0 ? 'ws-delta-neg' : 'ws-delta-zero');
      const signText = d > 0 ? `+${d}` : String(d);
      const srText = d > 0 ? ' credited' : (d < 0 ? ' used' : ' no charge');
      const refRaw = entry.job_id || entry.payment_ref || '';
      const refCell = refRaw
        ? `<code dir="ltr" title="${_esc(refRaw)}">${_esc(refRaw.length > 14 ? `${refRaw.slice(0, 8)}…${refRaw.slice(-4)}` : refRaw)}</code>`
        : '<span class="text-muted">—</span>';
      const reasonLabel = String(entry.reason || '').replace(/_/g, ' ');
      return `
        <tr>
          <td class="ws-ledger-date"><time datetime="${_esc(entry.created_at || '')}"><bdi dir="ltr">${_esc(_fmtDate(entry.created_at))}</bdi></time></td>
          <td class="ws-ledger-reason">${_esc(reasonLabel)}</td>
          <td class="ws-ledger-num-col"><span class="ws-delta ${cls}"><bdi dir="ltr">${_esc(signText)}</bdi><span class="sr-only">${srText}</span></span></td>
          <td class="ws-ledger-ref">${refCell}</td>
        </tr>`;
    }).join('');
  }

  // ─── Usage & Quotas ────────────────────────────────────────────────────────
  async function loadUsage() {
    const grid = document.getElementById('ws-usage-kpis');
    const periodEl = document.getElementById('ws-usage-period');
    const bar = document.getElementById('ws-quota-bar-fill');
    const zeroPill = document.getElementById('ws-zero-burn-pill');
    const creditStatus = document.getElementById('ws-credit-status');
    _setStatus('ws-usage-status', 'Loading usage…');
    try {
      const data = await _api('/api/v1/usage');
      if (periodEl) periodEl.textContent = `Period: ${data.period || 'current'} · Plan: ${(data.plan_tier || 'free').replace(/_/g, ' ').toUpperCase()}`;
      const usedJobs = Number(data.usage?.jobs_count ?? 0);
      const limitJobs = data.limits?.monthly_jobs ?? data.limits?.jobs ?? null;
      const tokens = Number(data.usage?.llm_tokens ?? 0);
      const storage = Number(data.usage?.storage_bytes ?? 0);
      const remaining = data.quota_remaining === null || data.quota_remaining === undefined
        ? 'Unlimited'
        : _fmtNum(data.quota_remaining);
      const retDays = data.limits?.retention_days ?? '—';

      if (grid) {
        grid.innerHTML = `
          <div class="ws-kpi"><div class="ws-kpi-val"><bdi dir="ltr">${_esc(_fmtNum(usedJobs))} / ${_esc(_fmtNum(limitJobs))}</bdi></div><div class="ws-kpi-label">Monthly jobs</div></div>
          <div class="ws-kpi"><div class="ws-kpi-val"><bdi dir="ltr">${_esc(remaining)}</bdi></div><div class="ws-kpi-label">Quota remaining</div></div>
          <div class="ws-kpi"><div class="ws-kpi-val"><bdi dir="ltr">${_esc(_fmtNum(tokens))}</bdi></div><div class="ws-kpi-label">LLM tokens used</div></div>
          <div class="ws-kpi"><div class="ws-kpi-val"><bdi dir="ltr">${_esc(_fmtBytes(storage))}</bdi></div><div class="ws-kpi-label">Storage used</div></div>
          <div class="ws-kpi"><div class="ws-kpi-val"><bdi dir="ltr">${_esc(String(retDays))} d</bdi></div><div class="ws-kpi-label">Plan retention</div></div>`;
      }
      if (bar) {
        const pct = limitJobs && Number(limitJobs) > 0 ? Math.min(100, Math.round((usedJobs / Number(limitJobs)) * 100)) : 0;
        bar.style.width = `${pct}%`;
        bar.classList.toggle('ws-quota-high', pct >= 85);
      }
      if (zeroPill) zeroPill.classList.toggle('hidden', data.zero_error_penalty === false);
      _renderCreditStrip(data);
      _setStatus('ws-usage-status', '');
    } catch (err) {
      if (grid) grid.innerHTML = '';
      if (creditStatus) {
        creditStatus.textContent = _lastCreditBalance !== null
          ? `Could not refresh credit balance (${err.message}). Showing last known balance.`
          : `Could not load credit balance: ${err.message}`;
        creditStatus.className = 'ws-status-line ws-status-error';
      }
      _setStatus('ws-usage-status', err.message, 'error');
    }
  }

  // ─── Workspaces, RBAC & Retention ──────────────────────────────────────────
  function _syncWorkspaceSelect() {
    const sel = document.getElementById('ws-key-workspace');
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = '<option value="">All accessible workspaces</option>' +
      _workspaces.map(w => `<option value="${_esc(w.id)}">${_esc(w.name)} (${_esc(w.id)})</option>`).join('');
    if (_workspaces.some(w => w.id === prev)) sel.value = prev;
  }

  async function loadWorkspaces() {
    const wrap = document.getElementById('ws-list-container');
    _setStatus('ws-list-status', 'Loading workspaces…');
    try {
      const data = await _api('/api/v1/workspaces');
      _workspaces = Array.isArray(data.workspaces) ? data.workspaces : [];
      _syncWorkspaceSelect();
      if (!wrap) return;
      if (!_workspaces.length) {
        wrap.innerHTML = '<p class="ws-empty">No persistent workspaces yet. Home analyses stay 2-hour ephemeral until you create one above.</p>';
        _setStatus('ws-list-status', '');
        return;
      }

      wrap.innerHTML = _workspaces.map(ws => {
        const canAdmin = ws.role === 'owner' || ws.role === 'admin';
        const regionOpts = ['ap-southeast-1', 'us-east-1', 'eu-central-1'].map(r =>
          `<option value="${r}" ${ws.region === r ? 'selected' : ''}>${r}</option>`
        ).join('');
        const adminControls = canAdmin ? `
          <div class="ws-card-controls">
            <form class="ws-mini-form" data-retention-form="${_esc(ws.id)}">
              <span class="ws-mini-title">Retention &amp; Region</span>
              <input class="form-input ws-mini-num" type="number" name="retention_days" min="1" max="3650" value="${_esc(ws.retention_days ?? 30)}" aria-label="Retention days for ${_esc(ws.name)}" required>
              <select class="form-input ws-mini-sel" name="region" aria-label="Region for ${_esc(ws.name)}">${regionOpts}</select>
              <button type="submit" class="btn btn-secondary btn-sm">Save</button>
            </form>
            <form class="ws-mini-form" data-member-form="${_esc(ws.id)}">
              <span class="ws-mini-title">Add / Update Member</span>
              <input class="form-input font-mono ws-mini-uid" dir="ltr" type="text" name="user_id" placeholder="Firebase UID" aria-label="Member user ID for ${_esc(ws.name)}" required>
              <select class="form-input ws-mini-sel" name="role" aria-label="Role for member">
                <option value="viewer">viewer</option>
                <option value="editor">editor</option>
                <option value="admin">admin</option>
              </select>
              <button type="submit" class="btn btn-secondary btn-sm">Invite</button>
            </form>
          </div>` : `<p class="text-xs text-muted" style="margin-top:8px;">Read-only settings (requires owner or admin role).</p>`;

        return `
          <article class="ws-card">
            <div class="ws-card-head">
              <div>
                <h3 class="ws-card-name">${_esc(ws.name)}</h3>
                <div class="ws-card-meta">
                  <code dir="ltr">${_esc(ws.id)}</code> · <bdi dir="ltr">${_esc(ws.region || 'ap-southeast-1')}</bdi> · <bdi dir="ltr">${_esc(String(ws.retention_days ?? 30))}d retention</bdi> · ${_esc(_fmtDate(ws.created_at))}
                </div>
              </div>
              <div class="ws-card-badges">
                <span class="badge badge-sky">${_esc(ws.plan_tier || 'free')}</span>
                <span class="badge badge-mint">${_esc(ws.role || 'member')}</span>
              </div>
            </div>
            ${adminControls}
          </article>`;
      }).join('');

      wrap.querySelectorAll('[data-retention-form]').forEach(form => {
        form.addEventListener('submit', async e => {
          e.preventDefault();
          const wsId = form.dataset.retentionForm;
          const btn = form.querySelector('button[type="submit"]');
          if (btn) btn.disabled = true;
          try {
            await _api(`/api/v1/workspaces/${encodeURIComponent(wsId)}/retention`, {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                retention_days: Number(form.retention_days.value),
                region: form.region.value,
              }),
            });
            _setStatus('ws-list-status', 'Retention policy updated.', 'success');
            await loadWorkspaces();
            await loadAuditLogs();
          } catch (err) {
            _setStatus('ws-list-status', err.message, 'error');
          } finally {
            if (btn) btn.disabled = false;
          }
        });
      });

      wrap.querySelectorAll('[data-member-form]').forEach(form => {
        form.addEventListener('submit', async e => {
          e.preventDefault();
          const wsId = form.dataset.memberForm;
          const uid = form.user_id.value.trim();
          if (!uid) return;
          const btn = form.querySelector('button[type="submit"]');
          if (btn) btn.disabled = true;
          try {
            await _api(`/api/v1/workspaces/${encodeURIComponent(wsId)}/members`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ user_id: uid, role: form.role.value }),
            });
            form.reset();
            _setStatus('ws-list-status', `Updated member ${uid}.`, 'success');
            await loadAuditLogs();
          } catch (err) {
            _setStatus('ws-list-status', err.message, 'error');
          } finally {
            if (btn) btn.disabled = false;
          }
        });
      });

      _setStatus('ws-list-status', '');
    } catch (err) {
      if (wrap) wrap.innerHTML = '';
      _setStatus('ws-list-status', err.message, 'error');
    }
  }

  // ─── Scoped API Keys ───────────────────────────────────────────────────────
  async function loadApiKeys() {
    const tbody = document.getElementById('ws-keys-tbody');
    _setStatus('ws-keys-status', 'Loading API keys…');
    try {
      const data = await _api('/api/v1/api-keys');
      const keys = Array.isArray(data.api_keys) ? data.api_keys : [];
      if (!tbody) return;
      if (!keys.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="ws-empty-cell">No API keys created yet.</td></tr>';
        _setStatus('ws-keys-status', '');
        return;
      }
      tbody.innerHTML = keys.map(k => {
        const revoked = Boolean(k.revoked_at);
        const scopes = Array.isArray(k.scopes) ? k.scopes.map(s => `<span class="badge badge-slate"><bdi dir="ltr">${_esc(s)}</bdi></span>`).join(' ') : '—';
        return `
          <tr>
            <td>${_esc(k.name || 'API Key')}</td>
            <td><code dir="ltr">${_esc(k.key_prefix || 'auto_')}…</code></td>
            <td>${scopes}</td>
            <td><bdi dir="ltr">${_esc(_fmtDate(k.created_at))}</bdi></td>
            <td><span class="badge ${revoked ? 'badge-peach' : 'badge-mint'}">${revoked ? 'Revoked' : 'Active'}</span></td>
            <td style="text-align:end;">
              ${revoked ? '—' : `<button type="button" class="btn btn-danger btn-sm" data-revoke-key="${_esc(k.id)}">Revoke</button>`}
            </td>
          </tr>`;
      }).join('');

      tbody.querySelectorAll('[data-revoke-key]').forEach(btn => {
        btn.addEventListener('click', async () => {
          const id = btn.dataset.revokeKey;
          if (!confirm('Revoke this API key immediately? Any client using it will receive 401.')) return;
          btn.disabled = true;
          try {
            await _api(`/api/v1/api-keys/${encodeURIComponent(id)}`, { method: 'DELETE' });
            _setStatus('ws-keys-status', 'API key revoked.', 'success');
            await loadApiKeys();
            await loadAuditLogs();
          } catch (err) {
            btn.disabled = false;
            _setStatus('ws-keys-status', err.message, 'error');
          }
        });
      });
      _setStatus('ws-keys-status', '');
    } catch (err) {
      if (tbody) tbody.innerHTML = '';
      _setStatus('ws-keys-status', err.message, 'error');
    }
  }

  // ─── Audit Trail ───────────────────────────────────────────────────────────
  async function loadAuditLogs() {
    const tbody = document.getElementById('ws-audit-tbody');
    const limit = Number(document.getElementById('ws-audit-limit')?.value || 50);
    _setStatus('ws-audit-status', 'Loading audit logs…');
    try {
      const data = await _api(`/api/v1/audit-logs?limit=${encodeURIComponent(limit)}`);
      const events = Array.isArray(data.events) ? data.events : [];
      if (!tbody) return;
      if (!events.length) {
        tbody.innerHTML = '<tr><td colspan="4" class="ws-empty-cell">No audit events recorded yet.</td></tr>';
        _setStatus('ws-audit-status', '');
        return;
      }
      tbody.innerHTML = events.map(ev => {
        const meta = ev.metadata && Object.keys(ev.metadata).length ? JSON.stringify(ev.metadata) : '—';
        return `
          <tr>
            <td style="white-space:nowrap;"><bdi dir="ltr">${_esc(_fmtDate(ev.created_at))}</bdi></td>
            <td><code dir="ltr">${_esc(ev.action || '')}</code></td>
            <td><bdi dir="ltr">${_esc(ev.resource_type || '')} ${ev.resource_id ? `(${_esc(ev.resource_id)})` : ''}</bdi></td>
            <td class="ws-meta-cell"><code dir="ltr">${_esc(meta.slice(0, 140))}</code></td>
          </tr>`;
      }).join('');
      _setStatus('ws-audit-status', '');
    } catch (err) {
      if (tbody) tbody.innerHTML = '';
      _setStatus('ws-audit-status', err.message, 'error');
    }
  }

  async function refreshAll() {
    if (!window.AuthModule?.getUser?.()) {
      _toggleAuthViews(false);
      return;
    }
    _showErrorBanner('');
    _toggleAuthViews(true);
    const results = await Promise.allSettled([
      loadUsage(),
      loadWorkspaces(),
      loadApiKeys(),
      loadAuditLogs(),
    ]);
    const failures = results.filter(r => r.status === 'rejected');
    if (failures.length) {
      _showErrorBanner(`${failures.length} workspace section(s) failed to load. Check your connection and retry.`);
    }
  }

  // ─── Event Wiring ──────────────────────────────────────────────────────────
  document.addEventListener('DOMContentLoaded', async () => {
    document.getElementById('ws-error-retry-btn')?.addEventListener('click', () => {
      _showErrorBanner('');
      refreshAll();
    });
    if (window.AuthModule?.ready) {
      await Promise.race([
        AuthModule.ready.catch(() => null),
        new Promise(resolve => setTimeout(resolve, 10000)),
      ]);
    }
    await refreshAll();

    document.getElementById('ws-usage-tier-select')?.addEventListener('change', loadUsage);
    document.getElementById('ws-refresh-all-btn')?.addEventListener('click', refreshAll);
    document.getElementById('ws-audit-limit')?.addEventListener('change', loadAuditLogs);
    document.getElementById('ws-audit-refresh-btn')?.addEventListener('click', loadAuditLogs);

    document.getElementById('ws-create-form')?.addEventListener('submit', async e => {
      e.preventDefault();
      const btn = document.getElementById('ws-create-btn');
      if (btn) btn.disabled = true;
      try {
        await _api('/api/v1/workspaces', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: document.getElementById('ws-new-name').value.trim(),
            region: document.getElementById('ws-new-region').value,
            retention_days: Number(document.getElementById('ws-new-retention').value),
          }),
        });
        e.target.reset();
        document.getElementById('ws-new-retention').value = '30';
        _setStatus('ws-list-status', 'Workspace created.', 'success');
        await loadWorkspaces();
        await loadAuditLogs();
      } catch (err) {
        _setStatus('ws-list-status', err.message, 'error');
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    document.getElementById('ws-key-form')?.addEventListener('submit', async e => {
      e.preventDefault();
      const scopes = Array.from(e.target.querySelectorAll('input[name="ws-scope"]:checked')).map(c => c.value);
      if (!scopes.length) {
        _setStatus('ws-keys-status', 'Select at least one API key scope.', 'error');
        return;
      }
      const btn = document.getElementById('ws-key-create-btn');
      if (btn) btn.disabled = true;
      try {
        const wsId = document.getElementById('ws-key-workspace')?.value || undefined;
        const res = await _api('/api/v1/api-keys', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: document.getElementById('ws-key-name').value.trim(),
            scopes,
            ...(wsId ? { workspace_id: wsId } : {}),
          }),
        });
        const secretEl = document.getElementById('ws-secret-value');
        if (secretEl) secretEl.textContent = res.secret || '';
        document.getElementById('ws-secret-banner')?.classList.remove('hidden');
        e.target.reset();
        _setStatus('ws-keys-status', 'API key generated. Copy the secret shown above.', 'success');
        await loadApiKeys();
        await loadAuditLogs();
      } catch (err) {
        _setStatus('ws-keys-status', err.message, 'error');
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    document.getElementById('ws-secret-copy-btn')?.addEventListener('click', async () => {
      const val = document.getElementById('ws-secret-value')?.textContent || '';
      if (!val) return;
      const ok = await _copyText(val);
      _setStatus('ws-keys-status', ok ? 'API key secret copied to clipboard.' : 'Copy failed — select and copy manually.', ok ? 'success' : 'error');
    });

    document.getElementById('ws-secret-dismiss-btn')?.addEventListener('click', () => {
      const secretEl = document.getElementById('ws-secret-value');
      if (secretEl) secretEl.textContent = '';
      document.getElementById('ws-secret-banner')?.classList.add('hidden');
    });

    document.getElementById('ws-revoke-report-form')?.addEventListener('submit', async e => {
      e.preventDefault();
      const jobId = document.getElementById('ws-revoke-job-id')?.value.trim();
      if (!jobId) return;
      if (!confirm(`Revoke share link and purge report data for job ${jobId}?`)) return;
      const btn = document.getElementById('ws-revoke-report-btn');
      if (btn) btn.disabled = true;
      try {
        await _api(`/api/v1/reports/${encodeURIComponent(jobId)}/revoke`, { method: 'POST' });
        e.target.reset();
        _setStatus('ws-revoke-status', `Report ${jobId} revoked and purged.`, 'success');
        await loadAuditLogs();
      } catch (err) {
        _setStatus('ws-revoke-status', err.message, 'error');
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    const delInput = document.getElementById('ws-delete-confirm-input');
    const delBtn = document.getElementById('ws-delete-account-btn');
    delInput?.addEventListener('input', () => {
      if (delBtn) delBtn.disabled = delInput.value !== 'DELETE';
    });

    document.getElementById('ws-delete-account-form')?.addEventListener('submit', async e => {
      e.preventDefault();
      if (delInput?.value !== 'DELETE') return;
      if (delBtn) delBtn.disabled = true;
      _setStatus('ws-delete-status', 'Deleting all account data…');
      try {
        await _api('/api/v1/account/data', { method: 'DELETE' });
        try { sessionStorage.clear(); } catch {}
        _setStatus('ws-delete-status', 'All account data deleted permanently.', 'success');
        if (delInput) delInput.value = '';
        await refreshAll();
      } catch (err) {
        _setStatus('ws-delete-status', err.message, 'error');
        if (delBtn && delInput?.value === 'DELETE') delBtn.disabled = false;
      }
    });
  });

  window.addEventListener('autolysis:auth-changed', () => { refreshAll(); });
})();
