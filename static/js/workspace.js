/**
 * static/js/workspace.js — Autolysis Workspace Console
 * Handles 6-tab IA (?tab=<slug>), promoted active workspace switcher,
 * Usage & Quotas + Report Credits, Workspaces CRUD/retention/members,
 * Scoped API Keys (last_used_at, workspace badge, Quick Start, inline revoke),
 * Audit Trail (My Activity vs Workspace Log), Report Revocation, and GDPR deletion.
 */
(function () {
  'use strict';

  const VALID_TABS = ['overview', 'reports', 'team', 'data', 'developers', 'audit'];
  let _workspaces = [];
  let _activeWsId = '';
  let _auditView = 'personal';
  let _lastCreditBalance = null;
  let _wsInFlight = false;
  let _wsBootDone = false;
  let _pendingRevokeKeyId = null;
  let _myInvites = [];
  let _urlInviteToken = null;
  let _pendingRemoveMemberKey = null;
  let _pendingCancelInviteId = null;
  const _manualShareLinks = {};
  let _reportsCursor = null;
  let _reportsItems = [];
  let _pendingRevokeReportJobId = null;

  function _esc(val) {
    if (window.escapeHtml) return window.escapeHtml(val);
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function _t(key, fallback) {
    if (window.I18N?.t) {
      const v = I18N.t(key);
      if (v && v !== key) return v;
    }
    return fallback;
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

  function _fmtRelative(iso) {
    if (!iso) return _t('ws_keys_never_used', 'Never used');
    const ms = Date.now() - new Date(iso).getTime();
    if (!Number.isFinite(ms)) return _fmtDate(iso);
    const mins = Math.floor(ms / 60000);
    if (mins < 1) return 'Just now';
    if (mins < 60) return `${mins}m ago`;
    const hrs = Math.floor(mins / 60);
    if (hrs < 24) return `${hrs}h ago`;
    const days = Math.floor(hrs / 24);
    if (days < 30) return `${days}d ago`;
    return _fmtDate(iso);
  }

  function _setStatus(id, text, tone = 'info') {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text || '';
    el.className = `ws-status-line${text ? ` ws-status-${tone}` : ''}`;
  }

  function _wsById(id) {
    return _workspaces.find(w => w.id === id) || null;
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
        const err = new Error(data.error || `Request failed (HTTP ${res.status})`);
        err.status = res.status;
        err.data = data;
        throw err;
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
      ta.setSelectionRange(0, text.length);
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

  function _updateOfflineBanner() {
    document.getElementById('ws-offline-banner')?.classList.toggle('hidden', navigator.onLine !== false);
  }

  function _toggleAuthViews(isSignedIn) {
    document.getElementById('ws-loading-state')?.classList.add('hidden');
    document.getElementById('ws-guest-state')?.classList.toggle('hidden', isSignedIn);
    document.getElementById('ws-app-state')?.classList.toggle('hidden', !isSignedIn);
    if (!isSignedIn) _showErrorBanner('');
  }

  // ─── 6-Tab IA Navigation (?tab=<slug>) ─────────────────────────────────────
  function _getInitialTab() {
    const q = new URLSearchParams(window.location.search).get('tab') || 'overview';
    return VALID_TABS.includes(q) ? q : 'overview';
  }

  function _activateTab(tab, opts = {}) {
    const target = VALID_TABS.includes(tab) ? tab : 'overview';
    document.querySelectorAll('.ws-nav-tab').forEach(btn => {
      const on = btn.dataset.wsTab === target;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', String(on));
      btn.tabIndex = on ? 0 : -1;
      if (on && opts.focus) btn.focus();
      if (on && opts.scrollIntoView) {
        try { btn.scrollIntoView({ inline: 'nearest', block: 'nearest' }); } catch {}
      }
    });
    document.querySelectorAll('.ws-tab-panel').forEach(panel => {
      panel.classList.toggle('active', panel.id === `ws-panel-${target}`);
    });
    if (opts.updateUrl !== false) {
      const url = new URL(window.location.href);
      url.searchParams.set('tab', target);
      window.history.replaceState(null, '', url.pathname + url.search + url.hash);
    }
  }

  function _wireTabs() {
    const tabButtons = Array.from(document.querySelectorAll('.ws-nav-tab'));
    tabButtons.forEach((btn, idx) => {
      btn.addEventListener('click', () => _activateTab(btn.dataset.wsTab, { scrollIntoView: true }));
      btn.addEventListener('keydown', e => {
        const isRtl = document.documentElement.dir === 'rtl';
        let nextIdx = idx;
        if (e.key === 'ArrowRight') nextIdx = (idx + (isRtl ? -1 : 1) + tabButtons.length) % tabButtons.length;
        else if (e.key === 'ArrowLeft') nextIdx = (idx + (isRtl ? 1 : -1) + tabButtons.length) % tabButtons.length;
        else if (e.key === 'Home') nextIdx = 0;
        else if (e.key === 'End') nextIdx = tabButtons.length - 1;
        else return;
        e.preventDefault();
        _activateTab(tabButtons[nextIdx].dataset.wsTab, { focus: true, scrollIntoView: true });
      });
    });
    document.querySelectorAll('[data-ws-jump]').forEach(link => {
      link.addEventListener('click', e => {
        e.preventDefault();
        _activateTab(link.dataset.wsJump, { scrollIntoView: true });
      });
    });
    window.addEventListener('popstate', () => _activateTab(_getInitialTab(), { updateUrl: false }));
  }

  // ─── Shared Active Workspace State ─────────────────────────────────────────
  function _syncActiveWorkspaceBar() {
    const sel = document.getElementById('ws-active-ws-select');
    const badge = document.getElementById('ws-active-ws-role-badge');
    const keySel = document.getElementById('ws-key-workspace');
    const summaryWs = document.getElementById('ws-summary-ws-count');

    if (summaryWs) {
      summaryWs.innerHTML = `<bdi dir="ltr">${_esc(_fmtNum(_workspaces.length))}</bdi> ${_workspaces.length === 1 ? 'workspace' : 'workspaces'}`;
    }

    if (sel) {
      sel.innerHTML = '';
      if (!_workspaces.length) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'Create a workspace first';
        sel.appendChild(opt);
        _activeWsId = '';
      } else {
        if (!_workspaces.some(w => w.id === _activeWsId)) {
          _activeWsId = _workspaces[0].id;
        }
        _workspaces.forEach(w => {
          const opt = document.createElement('option');
          opt.value = w.id;
          opt.textContent = `${w.name} (${w.role})`;
          sel.appendChild(opt);
        });
        sel.value = _activeWsId;
      }
    }

    const active = _wsById(_activeWsId);
    if (badge) {
      if (active) {
        badge.classList.remove('hidden');
        badge.className = `badge ${active.role === 'owner' || active.role === 'admin' ? 'badge-mint' : 'badge-slate'}`;
        badge.textContent = active.role || 'member';
      } else {
        badge.classList.add('hidden');
      }
    }

    if (keySel) {
      const prev = keySel.value;
      keySel.innerHTML = '<option value="">All accessible workspaces</option>' +
        _workspaces.map(w => `<option value="${_esc(w.id)}">${_esc(w.name)} (${_esc(w.id)})</option>`).join('');
      if (_workspaces.some(w => w.id === prev)) keySel.value = prev;
    }

    _syncAuditToggle();
    window.WorkspaceState = {
      getWorkspaces: () => _workspaces.slice(),
      getActiveWorkspaceId: () => _activeWsId,
      getActiveRole: () => active?.role || 'viewer',
      setActiveWorkspaceId: (id) => {
        if (id && _workspaces.some(w => w.id === id)) {
          _activeWsId = id;
          _syncActiveWorkspaceBar();
          window.dispatchEvent(new CustomEvent('autolysis:active-workspace-changed', { detail: { workspaceId: _activeWsId, role: _wsById(_activeWsId)?.role || 'viewer' } }));
        }
      },
      activateTab: (tab) => _activateTab(tab, { scrollIntoView: true }),
      refreshAll: () => refreshAll(),
    };
  }

  function _syncAuditToggle() {
    const active = _wsById(_activeWsId);
    const canTeamAudit = Boolean(active && (active.role === 'owner' || active.role === 'admin'));
    const wsBtn = document.getElementById('ws-audit-view-workspace');
    const pBtn = document.getElementById('ws-audit-view-personal');
    const note = document.getElementById('ws-audit-ws-note');
    if (wsBtn) {
      wsBtn.disabled = !canTeamAudit;
      if (!canTeamAudit) wsBtn.setAttribute('aria-describedby', 'ws-audit-ws-note');
      else wsBtn.removeAttribute('aria-describedby');
    }
    if (note) note.classList.toggle('hidden', canTeamAudit || !_workspaces.length);
    if (!canTeamAudit && _auditView === 'workspace') _auditView = 'personal';
    if (pBtn) {
      pBtn.classList.toggle('active', _auditView === 'personal');
      pBtn.setAttribute('aria-pressed', String(_auditView === 'personal'));
    }
    if (wsBtn) {
      wsBtn.classList.toggle('active', _auditView === 'workspace');
      wsBtn.setAttribute('aria-pressed', String(_auditView === 'workspace'));
    }
  }

  // ─── Usage, Quotas & Credits ───────────────────────────────────────────────
  function _renderCreditStrip(data) {
    const planPill = document.getElementById('ws-plan-pill');
    const planPillText = document.getElementById('ws-plan-pill-text');
    const creditPlanBadge = document.getElementById('ws-credit-plan-badge');
    const balEl = document.getElementById('ws-credit-balance');
    const pillEl = document.getElementById('ws-credit-unbranded-pill');
    const zeroBanner = document.getElementById('ws-credit-zero-banner');
    const countEl = document.getElementById('ws-ledger-count');
    const tbody = document.getElementById('ws-ledger-tbody');
    const statusEl = document.getElementById('ws-credit-status');

    const tierRaw = String(data.plan_tier || 'free').toLowerCase();
    const tierLabel = tierRaw.replace(/_/g, ' ').toUpperCase();
    const balance = Number(data.report_credits_balance ?? 0);
    const unbranded = Boolean(data.unbranded_exports);
    const ledger = Array.isArray(data.report_credits_ledger) ? data.report_credits_ledger : [];
    _lastCreditBalance = balance;

    if (planPill) {
      planPill.className = `badge ${tierRaw === 'enterprise' ? 'badge-mint' : (tierRaw !== 'free' ? 'badge-sky' : 'badge-slate')}`;
    }
    if (planPillText) {
      planPillText.textContent = `${_t('ws_current_plan', 'Current plan')}: ${tierLabel}`;
    }
    if (creditPlanBadge) {
      creditPlanBadge.className = 'badge badge-slate';
      if (data.subscription_status === 'active') {
        creditPlanBadge.textContent = 'Subscription: Active';
      } else if (balance > 0) {
        creditPlanBadge.textContent = `Report Pack: ${balance} credits`;
      } else {
        creditPlanBadge.textContent = 'Billing: Free tier';
      }
    }
    if (balEl) balEl.innerHTML = `<bdi dir="ltr">${_esc(_fmtNum(balance))}</bdi>`;
    if (pillEl) {
      if (unbranded) {
        pillEl.className = 'badge badge-zero-rows';
        pillEl.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg><span>Unbranded PPTX &amp; PDF: Active</span>';
      } else {
        pillEl.className = 'badge badge-slate';
        pillEl.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg><span>Unbranded exports: Branded tier</span>';
      }
    }
    if (zeroBanner) zeroBanner.classList.toggle('hidden', balance !== 0);
    if (statusEl) { statusEl.textContent = ''; statusEl.classList.add('hidden'); }
    if (countEl) countEl.innerHTML = `<bdi dir="ltr">${_esc(_fmtNum(ledger.length))}</bdi>`;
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
          <td class="ws-ledger-date"><time datetime="${_esc(entry.created_at || '')}"><bdi dir="auto">${_esc(_fmtDate(entry.created_at))}</bdi></time></td>
          <td class="ws-ledger-reason">${_esc(reasonLabel)}</td>
          <td class="ws-ledger-num-col"><span class="ws-delta ${cls}"><bdi dir="ltr">${_esc(signText)}</bdi><span class="sr-only">${srText}</span></span></td>
          <td class="ws-ledger-ref">${refCell}</td>
        </tr>`;
    }).join('');
  }

  async function loadUsage() {
    const grid = document.getElementById('ws-usage-kpis');
    const periodEl = document.getElementById('ws-usage-period');
    const barWrap = document.getElementById('ws-quota-bar');
    const bar = document.getElementById('ws-quota-bar-fill');
    const hint = document.getElementById('ws-quota-hint');
    const zeroPill = document.getElementById('ws-zero-burn-pill');
    const creditStatus = document.getElementById('ws-credit-status');
    _setStatus('ws-usage-status', 'Loading usage…');
    try {
      const data = await _api('/api/v1/usage');
      if (periodEl) periodEl.textContent = `Billing period: ${data.period || 'current'}`;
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
      const isUnlimited = limitJobs === null || limitJobs === undefined || Number(limitJobs) <= 0;
      const pct = isUnlimited ? 0 : Math.min(100, Math.round((usedJobs / Number(limitJobs)) * 100));
      if (bar) {
        bar.style.width = `${isUnlimited ? 100 : pct}%`;
        bar.classList.toggle('ws-quota-high', !isUnlimited && pct >= 85);
        bar.classList.toggle('ws-quota-unlimited', isUnlimited);
      }
      if (barWrap) barWrap.setAttribute('aria-valuenow', String(pct));
      if (hint) {
        if (isUnlimited) {
          hint.textContent = 'Unlimited monthly jobs included on your current plan.';
          hint.classList.remove('hidden');
        } else if (pct >= 85) {
          hint.textContent = 'Approaching monthly limit — errored AI queries still cost 0 quota.';
          hint.classList.remove('hidden');
        } else {
          hint.textContent = '';
          hint.classList.add('hidden');
        }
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

  // ─── Pending Invites Banner (Invitee) ──────────────────────────────────────
  function _renderPendingInvitesBanner() {
    const banner = document.getElementById('ws-pending-invites-banner');
    const badge = document.getElementById('ws-team-invite-badge');
    const total = _myInvites.length + (_urlInviteToken ? 1 : 0);
    if (badge) {
      badge.textContent = String(total);
      badge.classList.toggle('hidden', total === 0);
    }
    if (!banner) return;
    if (!total) {
      banner.classList.add('hidden');
      banner.innerHTML = '';
      return;
    }
    const rows = [];
    if (_urlInviteToken) {
      rows.push(`
        <div class="ws-invite-row">
          <div>
            <strong>Workspace invitation link ready</strong>
            <div class="text-xs text-muted">Click Accept to join with your verified signed-in email address.</div>
          </div>
          <div class="ws-invite-actions">
            <button type="button" class="btn btn-primary btn-sm" id="ws-accept-url-invite-btn">Accept invite</button>
            <button type="button" class="btn btn-ghost btn-sm" id="ws-dismiss-url-invite-btn">Dismiss</button>
          </div>
        </div>`);
    }
    _myInvites.forEach(inv => {
      rows.push(`
        <div class="ws-invite-row">
          <div>
            <span>You have been invited to <strong>${_esc(inv.workspace_name || inv.workspace_id)}</strong> as </span>
            <span class="badge badge-sky">${_esc(inv.role)}</span>
            <span class="text-xs text-muted"> · Expires <bdi dir="auto">${_esc(_fmtDate(inv.expires_at))}</bdi></span>
          </div>
          <div class="ws-invite-actions">
            <button type="button" class="btn btn-primary btn-sm" data-accept-invite="${_esc(inv.id)}">Accept</button>
            <button type="button" class="btn btn-ghost btn-sm" data-decline-invite="${_esc(inv.id)}">Decline</button>
          </div>
        </div>`);
    });
    banner.innerHTML = rows.join('');
    banner.classList.remove('hidden');

    document.getElementById('ws-accept-url-invite-btn')?.addEventListener('click', async e => {
      const btn = e.currentTarget;
      btn.disabled = true;
      try {
        const res = await _api('/api/v1/invites/accept', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ token: _urlInviteToken }),
        });
        _urlInviteToken = null;
        if (res.workspace_id) _activeWsId = res.workspace_id;
        _setStatus('ws-list-status', `Joined workspace as ${res.role}.`, 'success');
        await refreshAll();
        _activateTab('team', { scrollIntoView: true });
      } catch (err) {
        btn.disabled = false;
        _setStatus('ws-list-status', err.message, 'error');
        _showErrorBanner(err.message);
      }
    });
    document.getElementById('ws-dismiss-url-invite-btn')?.addEventListener('click', () => {
      _urlInviteToken = null;
      _renderPendingInvitesBanner();
    });
    banner.querySelectorAll('[data-accept-invite]').forEach(btn => {
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        try {
          const res = await _api('/api/v1/invites/accept', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ invite_id: btn.dataset.acceptInvite }),
          });
          if (res.workspace_id) _activeWsId = res.workspace_id;
          _setStatus('ws-list-status', `Joined workspace as ${res.role}.`, 'success');
          await refreshAll();
        } catch (err) {
          btn.disabled = false;
          _showErrorBanner(err.message);
        }
      });
    });
    banner.querySelectorAll('[data-decline-invite]').forEach(btn => {
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        try {
          await _api(`/api/v1/invites/${encodeURIComponent(btn.dataset.declineInvite)}/decline`, { method: 'POST' });
          await loadMyInvites();
        } catch (err) {
          btn.disabled = false;
          _showErrorBanner(err.message);
        }
      });
    });
  }

  async function loadMyInvites() {
    try {
      const data = await _api('/api/v1/invites/mine');
      _myInvites = Array.isArray(data.invites) ? data.invites : [];
    } catch {
      _myInvites = [];
    }
    _renderPendingInvitesBanner();
  }

  async function _loadMembersAndInvitesForCard(ws) {
    const membersEl = document.querySelector(`[data-members-for="${CSS.escape(ws.id)}"]`);
    const invitesEl = document.querySelector(`[data-invites-for="${CSS.escape(ws.id)}"]`);
    const canAdmin = ws.role === 'owner' || ws.role === 'admin';
    const meUid = window.AuthModule?.getUser?.()?.uid || '';

    if (membersEl) {
      try {
        const mData = await _api(`/api/v1/workspaces/${encodeURIComponent(ws.id)}/members`);
        const members = Array.isArray(mData.members) ? mData.members : [];
        if (!members.length) {
          membersEl.innerHTML = '<p class="text-xs text-muted">No members yet.</p>';
        } else {
          membersEl.innerHTML = `<div class="form-label">Members (${members.length})</div>` + members.map(m => {
            const isOwner = m.role === 'owner';
            const isSelf = m.user_id === meUid;
            const rmKey = `${ws.id}:${m.user_id}`;
            let controls = '';
            if (isOwner) {
              controls = '<span class="badge badge-mint">owner (protected)</span>';
            } else if (canAdmin) {
              const roleSelect = `<select class="form-input ws-mini-sel" data-member-role-sel="${_esc(ws.id)}" data-target-uid="${_esc(m.user_id)}" aria-label="Role for ${_esc(m.user_id)}">${['viewer', 'editor', 'admin'].map(r => `<option value="${r}" ${m.role === r ? 'selected' : ''}>${r}</option>`).join('')}</select>`;
              const rmHtml = _pendingRemoveMemberKey === rmKey
                ? `<span class="ws-inline-confirm"><button type="button" class="btn btn-ghost btn-sm" data-cancel-rm-member="${_esc(rmKey)}">Cancel</button><button type="button" class="btn btn-danger btn-sm" data-confirm-rm-member="${_esc(ws.id)}" data-target-uid="${_esc(m.user_id)}">Remove</button></span>`
                : `<button type="button" class="btn btn-ghost btn-sm" data-rm-member="${_esc(rmKey)}">Remove</button>`;
              controls = `${roleSelect}${rmHtml}`;
            } else if (isSelf) {
              controls = `<span class="badge badge-slate">${_esc(m.role)}</span><button type="button" class="btn btn-ghost btn-sm" data-confirm-rm-member="${_esc(ws.id)}" data-target-uid="${_esc(m.user_id)}">Leave</button>`;
            } else {
              controls = `<span class="badge badge-slate">${_esc(m.role)}</span>`;
            }
            return `
              <div class="ws-member-row">
                <div class="ws-member-id">
                  <code dir="ltr">${_esc(m.user_id)}${isSelf ? ' (You)' : ''}</code>
                  <span class="text-xs text-muted">Joined <bdi dir="auto">${_esc(_fmtDate(m.joined_at))}</bdi></span>
                </div>
                <div class="ws-member-controls">${controls}</div>
              </div>`;
          }).join('');

          membersEl.querySelectorAll('[data-member-role-sel]').forEach(sel => {
            sel.addEventListener('change', async () => {
              sel.disabled = true;
              try {
                await _api(`/api/v1/workspaces/${encodeURIComponent(ws.id)}/members/${encodeURIComponent(sel.dataset.targetUid)}`, {
                  method: 'PATCH',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ role: sel.value }),
                });
                _setStatus('ws-list-status', 'Member role updated.', 'success');
                await loadAuditLogs();
              } catch (err) {
                _setStatus('ws-list-status', err.message, 'error');
                await _loadMembersAndInvitesForCard(ws);
              } finally {
                sel.disabled = false;
              }
            });
          });
          membersEl.querySelectorAll('[data-rm-member]').forEach(btn => {
            btn.addEventListener('click', () => {
              _pendingRemoveMemberKey = btn.dataset.rmMember;
              _loadMembersAndInvitesForCard(ws);
            });
          });
          membersEl.querySelectorAll('[data-cancel-rm-member]').forEach(btn => {
            btn.addEventListener('click', () => {
              _pendingRemoveMemberKey = null;
              _loadMembersAndInvitesForCard(ws);
            });
          });
          membersEl.querySelectorAll('[data-confirm-rm-member]').forEach(btn => {
            btn.addEventListener('click', async () => {
              btn.disabled = true;
              try {
                await _api(`/api/v1/workspaces/${encodeURIComponent(ws.id)}/members/${encodeURIComponent(btn.dataset.targetUid)}`, { method: 'DELETE' });
                _pendingRemoveMemberKey = null;
                _setStatus('ws-list-status', 'Member removed.', 'success');
                await loadWorkspaces({ notify: true });
                await loadAuditLogs();
              } catch (err) {
                btn.disabled = false;
                _setStatus('ws-list-status', err.message, 'error');
              }
            });
          });
        }
      } catch (err) {
        membersEl.innerHTML = `<p class="text-xs text-muted">${_esc(err.message)}</p>`;
      }
    }

    if (invitesEl && canAdmin) {
      try {
        const iData = await _api(`/api/v1/workspaces/${encodeURIComponent(ws.id)}/invites`);
        const invs = Array.isArray(iData.invites) ? iData.invites : [];
        if (!invs.length) {
          invitesEl.innerHTML = '';
          invitesEl.classList.add('hidden');
        } else {
          invitesEl.classList.remove('hidden');
          invitesEl.innerHTML = `<div class="form-label">Pending invites (${invs.length})</div>` + invs.map(iv => {
            const act = _pendingCancelInviteId === iv.id
              ? `<span class="ws-inline-confirm"><button type="button" class="btn btn-ghost btn-sm" data-keep-inv="${_esc(iv.id)}">Keep</button><button type="button" class="btn btn-danger btn-sm" data-revoke-inv="${_esc(iv.id)}">Cancel invite</button></span>`
              : `<button type="button" class="btn btn-ghost btn-sm" data-ask-revoke-inv="${_esc(iv.id)}">Cancel</button>`;
            return `
              <div class="ws-member-row">
                <div class="ws-member-id">
                  <bdi dir="ltr">${_esc(iv.email_normalized)}</bdi>
                  <span class="text-xs text-muted">Role: ${_esc(iv.role)} · Expires <bdi dir="auto">${_esc(_fmtDate(iv.expires_at))}</bdi></span>
                </div>
                <div class="ws-member-controls"><span class="badge badge-peach">pending</span>${act}</div>
              </div>`;
          }).join('');
          invitesEl.querySelectorAll('[data-ask-revoke-inv]').forEach(b => b.addEventListener('click', () => {
            _pendingCancelInviteId = b.dataset.askRevokeInv;
            _loadMembersAndInvitesForCard(ws);
          }));
          invitesEl.querySelectorAll('[data-keep-inv]').forEach(b => b.addEventListener('click', () => {
            _pendingCancelInviteId = null;
            _loadMembersAndInvitesForCard(ws);
          }));
          invitesEl.querySelectorAll('[data-revoke-inv]').forEach(b => b.addEventListener('click', async () => {
            b.disabled = true;
            try {
              await _api(`/api/v1/workspaces/${encodeURIComponent(ws.id)}/invites/${encodeURIComponent(b.dataset.revokeInv)}`, { method: 'DELETE' });
              _pendingCancelInviteId = null;
              _setStatus('ws-list-status', 'Invitation cancelled.', 'success');
              await _loadMembersAndInvitesForCard(ws);
              await loadAuditLogs();
            } catch (err) {
              b.disabled = false;
              _setStatus('ws-list-status', err.message, 'error');
            }
          }));
        }
      } catch {
        invitesEl.innerHTML = '';
        invitesEl.classList.add('hidden');
      }
    }
  }

  // ─── Workspaces, RBAC & Retention ──────────────────────────────────────────
  async function loadWorkspaces(opts = {}) {
    const wrap = document.getElementById('ws-list-container');
    _setStatus('ws-list-status', 'Loading workspaces…');
    try {
      const data = await _api('/api/v1/workspaces');
      _workspaces = Array.isArray(data.workspaces) ? data.workspaces : [];
      _syncActiveWorkspaceBar();
      if (opts.notify) {
        window.dispatchEvent(new CustomEvent('autolysis:workspaces-changed'));
      }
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
        const shareUrl = _manualShareLinks[ws.id] || '';
        const manualLinkHtml = shareUrl ? `
          <div class="ws-secret-banner mt-sm" role="status">
            <div>
              <strong>One-time invite link (copy &amp; send to teammate)</strong>
              <p class="text-xs text-muted">Email delivery is not configured on this server; only the invited verified email can accept this link.</p>
            </div>
            <div class="ws-secret-row">
              <code dir="ltr">${_esc(shareUrl)}</code>
              <button type="button" class="btn btn-secondary btn-sm" data-copy-inv-link="${_esc(ws.id)}">Copy</button>
              <button type="button" class="btn btn-ghost btn-sm" data-dismiss-inv-link="${_esc(ws.id)}">Dismiss</button>
            </div>
          </div>` : '';

        const adminControls = canAdmin ? `
          <div class="ws-card-controls">
            <form class="ws-mini-form" data-retention-form="${_esc(ws.id)}">
              <div class="form-group">
                <label class="form-label" for="ret-${_esc(ws.id)}">Retention (days)</label>
                <input id="ret-${_esc(ws.id)}" class="form-input ws-mini-num" type="number" name="retention_days" min="1" max="3650" value="${_esc(ws.retention_days ?? 30)}" required>
              </div>
              <div class="form-group">
                <label class="form-label" for="reg-${_esc(ws.id)}">Region</label>
                <select id="reg-${_esc(ws.id)}" class="form-input ws-mini-sel" name="region">${regionOpts}</select>
              </div>
              <button type="submit" class="btn btn-secondary btn-sm">Save settings</button>
            </form>
            <form class="ws-mini-form" data-invite-form="${_esc(ws.id)}">
              <div class="form-group ws-grow">
                <label class="form-label" for="inv-email-${_esc(ws.id)}">Invite by email</label>
                <input id="inv-email-${_esc(ws.id)}" class="form-input" dir="ltr" type="email" name="email" placeholder="teammate@company.com" required>
              </div>
              <div class="form-group">
                <label class="form-label" for="inv-role-${_esc(ws.id)}">Role</label>
                <select id="inv-role-${_esc(ws.id)}" class="form-input ws-mini-sel" name="role">
                  <option value="viewer">viewer</option>
                  <option value="editor">editor</option>
                  <option value="admin">admin</option>
                </select>
              </div>
              <button type="submit" class="btn btn-primary btn-sm">Send invite</button>
            </form>
            ${manualLinkHtml}
            <details class="ws-ledger-details mt-sm">
              <summary class="ws-ledger-summary"><span class="ws-ledger-chevron" aria-hidden="true">▸</span><span>Or add by User ID (advanced fallback)</span></summary>
              <div class="ws-details-pad">
                <p class="text-xs text-muted mb-sm">Ask your teammate to open their account menu and click <strong>Copy ID</strong>.</p>
                <form class="ws-mini-form" data-member-form="${_esc(ws.id)}">
                  <div class="form-group ws-grow">
                    <label class="form-label" for="uid-${_esc(ws.id)}">Member User ID (UID)</label>
                    <input id="uid-${_esc(ws.id)}" class="form-input font-mono ws-mini-uid" dir="ltr" type="text" name="user_id" placeholder="Firebase UID" required>
                  </div>
                  <div class="form-group">
                    <label class="form-label" for="role-${_esc(ws.id)}">Role</label>
                    <select id="role-${_esc(ws.id)}" class="form-input ws-mini-sel" name="role">
                      <option value="viewer">viewer</option>
                      <option value="editor">editor</option>
                      <option value="admin">admin</option>
                    </select>
                  </div>
                  <button type="submit" class="btn btn-secondary btn-sm">Add member</button>
                </form>
              </div>
            </details>
          </div>` : `<p class="text-xs text-muted mt-sm">Read-only settings (requires owner or admin role).</p>`;

        return `
          <article class="ws-card" data-ws-card="${_esc(ws.id)}">
            <div class="ws-card-head">
              <div>
                <h3 class="ws-card-name">${_esc(ws.name)}</h3>
                <div class="ws-card-meta">
                  <code dir="ltr">${_esc(ws.id)}</code> · <bdi dir="ltr">${_esc(ws.region || 'ap-southeast-1')}</bdi> · <bdi dir="ltr">${_esc(String(ws.retention_days ?? 30))}d retention</bdi> · <bdi dir="auto">${_esc(_fmtDate(ws.created_at))}</bdi>
                </div>
              </div>
              <div class="ws-card-badges">
                <span class="badge badge-sky">${_esc(ws.plan_tier || 'free')}</span>
                <span class="badge badge-mint">${_esc(ws.role || 'member')}</span>
              </div>
            </div>
            ${adminControls}
            <div class="ws-member-list" data-members-for="${_esc(ws.id)}"></div>
            <div class="ws-member-list hidden" data-invites-for="${_esc(ws.id)}"></div>
          </article>`;
      }).join('');

      wrap.querySelectorAll('[data-retention-form]').forEach(form => {
        form.addEventListener('submit', async e => {
          e.preventDefault();
          const wsId = form.dataset.retentionForm;
          const btn = form.querySelector('button[type="submit"]');
          if (btn) btn.disabled = true;
          const payload = {
            retention_days: Number(form.retention_days.value),
            region: form.region.value,
          };
          try {
            await _api(`/api/v1/workspaces/${encodeURIComponent(wsId)}/retention`, {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(payload),
            });
            _setStatus('ws-list-status', 'Retention policy updated.', 'success');
            await loadWorkspaces({ notify: true });
            await loadAuditLogs();
          } catch (err) {
            if (err.status === 409 && err.data?.requires_confirm) {
              const cnt = Number(err.data.affected_reports_count || 0);
              if (window.confirm(`Shortening retention will shorten expiry for ${cnt} existing report(s). Apply immediately?`)) {
                try {
                  await _api(`/api/v1/workspaces/${encodeURIComponent(wsId)}/retention`, {
                    method: 'PATCH',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ ...payload, confirm_apply_existing: true }),
                  });
                  _setStatus('ws-list-status', `Retention updated (${cnt} report(s) adjusted).`, 'success');
                  await loadWorkspaces({ notify: true });
                  await loadWorkspaceReports(true);
                  await loadAuditLogs();
                } catch (err2) {
                  _setStatus('ws-list-status', err2.message, 'error');
                }
              } else {
                _setStatus('ws-list-status', 'Retention change cancelled.', 'info');
              }
            } else {
              _setStatus('ws-list-status', err.message, 'error');
            }
          } finally {
            if (btn) btn.disabled = false;
          }
        });
      });

      wrap.querySelectorAll('[data-invite-form]').forEach(form => {
        form.addEventListener('submit', async e => {
          e.preventDefault();
          const wsId = form.dataset.inviteForm;
          const email = form.email.value.trim();
          if (!email) return;
          const btn = form.querySelector('button[type="submit"]');
          if (btn) btn.disabled = true;
          try {
            const res = await _api(`/api/v1/workspaces/${encodeURIComponent(wsId)}/invites`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ email, role: form.role.value }),
            });
            if (res.share_url) _manualShareLinks[wsId] = res.share_url;
            else delete _manualShareLinks[wsId];
            form.reset();
            _setStatus('ws-list-status', res.delivery === 'email_sent' ? 'Invitation email sent.' : 'Invitation created. Copy the one-time link inside the card.', 'success');
            await loadWorkspaces({ notify: false });
            await loadAuditLogs();
          } catch (err) {
            _setStatus('ws-list-status', err.message, 'error');
          } finally {
            if (btn) btn.disabled = false;
          }
        });
      });

      wrap.querySelectorAll('[data-copy-inv-link]').forEach(btn => {
        btn.addEventListener('click', async () => {
          const url = _manualShareLinks[btn.dataset.copyInvLink] || '';
          const ok = url ? await _copyText(url) : false;
          _setStatus('ws-list-status', ok ? 'Invite link copied.' : 'Copy failed — select manually.', ok ? 'success' : 'error');
        });
      });
      wrap.querySelectorAll('[data-dismiss-inv-link]').forEach(btn => {
        btn.addEventListener('click', () => {
          delete _manualShareLinks[btn.dataset.dismissInvLink];
          loadWorkspaces({ notify: false });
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
            const wsObj = _wsById(wsId);
            if (wsObj) await _loadMembersAndInvitesForCard(wsObj);
            await loadAuditLogs();
          } catch (err) {
            _setStatus('ws-list-status', err.message, 'error');
          } finally {
            if (btn) btn.disabled = false;
          }
        });
      });

      _setStatus('ws-list-status', '');
      _workspaces.forEach(ws => { _loadMembersAndInvitesForCard(ws); });
    } catch (err) {
      if (wrap) wrap.innerHTML = '';
      _setStatus('ws-list-status', err.message, 'error');
    }
  }

  // ─── Opt-In Workspace Reports (Keyset Pagination) ──────────────────────────
  function _renderReportsList() {
    const host = document.getElementById('ws-reports-list');
    const moreWrap = document.getElementById('ws-reports-more-wrap');
    if (!host) return;
    if (!_activeWsId) {
      host.innerHTML = '<div class="ws-empty-state"><p class="text-muted">Create or select a workspace to view saved team reports.</p></div>';
      moreWrap?.classList.add('hidden');
      return;
    }
    if (!_reportsItems.length) {
      host.innerHTML = '<div class="ws-empty-state"><p class="text-muted">No saved workspace reports yet. Upload a file on Home and choose <strong>Save to workspace</strong> in the preview step.</p></div>';
      moreWrap?.classList.add('hidden');
      return;
    }
    const activeRole = _wsById(_activeWsId)?.role || 'viewer';
    const meUid = window.AuthModule?.getUser?.()?.uid || '';
    const rows = _reportsItems.map(r => {
      const canRevoke = activeRole === 'owner' || activeRole === 'admin' || r.created_by === meUid;
      const expMs = r.expires_at ? (new Date(r.expires_at).getTime() - Date.now()) : null;
      let expBadge = '<span class="badge badge-slate">—</span>';
      if (expMs !== null && Number.isFinite(expMs)) {
        const hrs = Math.max(0, Math.round(expMs / 3600000));
        const days = Math.floor(hrs / 24);
        if (hrs < 24) expBadge = `<span class="badge badge-warn-rows">${hrs}h left</span>`;
        else if (days <= 7) expBadge = `<span class="badge badge-peach">${days}d left</span>`;
        else expBadge = `<span class="badge badge-slate">${days}d left</span>`;
      }
      const openHref = r.share_token ? `/report/${encodeURIComponent(r.share_token)}` : `/?job=${encodeURIComponent(r.job_id)}`;
      const kpiBadge = r.metrics_count > 0
        ? `<span class="badge badge-mint">${_esc(String(r.metrics_count))} KPI${r.metrics_count === 1 ? '' : 's'}</span>`
        : '<span class="text-muted">—</span>';
      let revokeHtml = '';
      if (canRevoke) {
        revokeHtml = _pendingRevokeReportJobId === r.job_id
          ? `<span class="ws-inline-confirm"><button type="button" class="btn btn-ghost btn-sm" data-cancel-rep="${_esc(r.job_id)}">Cancel</button><button type="button" class="btn btn-danger btn-sm" data-confirm-rep="${_esc(r.job_id)}">Revoke</button></span>`
          : `<button type="button" class="btn btn-danger btn-sm" data-ask-rep="${_esc(r.job_id)}">Revoke</button>`;
      }
      return `
        <tr>
          <td><a href="${openHref}"><bdi dir="ltr"><strong>${_esc(r.filename || 'Report')}</strong></bdi></a><div class="text-xs text-muted"><code dir="ltr">${_esc((r.job_id || '').slice(0, 8))}…</code></div></td>
          <td><code dir="ltr">${_esc(r.created_by || '—')}</code></td>
          <td><bdi dir="auto">${_esc(_fmtDate(r.created_at))}</bdi></td>
          <td>${expBadge}</td>
          <td>${kpiBadge}</td>
          <td class="ws-col-action"><a class="btn btn-secondary btn-sm" href="${openHref}">Open</a> <button type="button" class="btn btn-ghost btn-sm" data-copy-rep="${_esc(openHref)}">Copy link</button> ${revokeHtml}</td>
        </tr>`;
    }).join('');
    host.innerHTML = `<div class="stats-table-wrap"><table class="stats-table"><caption class="sr-only">Saved workspace reports</caption><thead><tr><th scope="col">Report</th><th scope="col">Created by</th><th scope="col">Created</th><th scope="col">Retention</th><th scope="col">KPIs</th><th scope="col" class="ws-col-action">Action</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    moreWrap?.classList.toggle('hidden', !_reportsCursor);

    host.querySelectorAll('[data-copy-rep]').forEach(btn => {
      btn.addEventListener('click', async () => {
        const full = new URL(btn.dataset.copyRep, window.location.origin).href;
        const ok = await _copyText(full);
        _setStatus('ws-reports-status', ok ? 'Report link copied.' : 'Copy failed.', ok ? 'success' : 'error');
      });
    });
    host.querySelectorAll('[data-ask-rep]').forEach(btn => btn.addEventListener('click', () => {
      _pendingRevokeReportJobId = btn.dataset.askRep;
      _renderReportsList();
    }));
    host.querySelectorAll('[data-cancel-rep]').forEach(btn => btn.addEventListener('click', () => {
      _pendingRevokeReportJobId = null;
      _renderReportsList();
    }));
    host.querySelectorAll('[data-confirm-rep]').forEach(btn => btn.addEventListener('click', async () => {
      btn.disabled = true;
      try {
        await _api(`/api/v1/reports/${encodeURIComponent(btn.dataset.confirmRep)}/revoke`, { method: 'POST' });
        _pendingRevokeReportJobId = null;
        _setStatus('ws-reports-status', 'Report revoked and purged.', 'success');
        await loadWorkspaceReports(true);
        await loadAuditLogs();
      } catch (err) {
        btn.disabled = false;
        _setStatus('ws-reports-status', err.message, 'error');
      }
    }));
  }

  async function loadWorkspaceReports(reset = true) {
    if (!_activeWsId) {
      _reportsItems = [];
      _reportsCursor = null;
      _renderReportsList();
      return;
    }
    if (reset) {
      _reportsItems = [];
      _reportsCursor = null;
    }
    _setStatus('ws-reports-status', 'Loading reports…');
    try {
      const qs = new URLSearchParams({ limit: '20' });
      if (!reset && _reportsCursor) qs.set('cursor', _reportsCursor);
      const data = await _api(`/api/v1/workspaces/${encodeURIComponent(_activeWsId)}/reports?${qs.toString()}`);
      const batch = Array.isArray(data.reports) ? data.reports : [];
      _reportsItems = reset ? batch : _reportsItems.concat(batch);
      _reportsCursor = data.next_cursor || null;
      _setStatus('ws-reports-status', '');
      _renderReportsList();
    } catch (err) {
      _setStatus('ws-reports-status', err.message, 'error');
      _renderReportsList();
    }
  }

  // ─── Scoped API Keys ───────────────────────────────────────────────────────
  async function loadApiKeys() {
    const tbody = document.getElementById('ws-keys-tbody');
    const summaryKeys = document.getElementById('ws-summary-key-count');
    _setStatus('ws-keys-status', 'Loading API keys…');
    try {
      const data = await _api('/api/v1/api-keys');
      const keys = Array.isArray(data.api_keys) ? data.api_keys : [];
      const activeCount = keys.filter(k => !k.revoked_at).length;
      if (summaryKeys) {
        summaryKeys.innerHTML = `<bdi dir="ltr">${_esc(_fmtNum(activeCount))}</bdi> active ${activeCount === 1 ? 'key' : 'keys'}`;
      }
      if (!tbody) return;
      if (!keys.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="ws-empty-cell">No API keys created yet.</td></tr>';
        _setStatus('ws-keys-status', '');
        return;
      }
      tbody.innerHTML = keys.map(k => {
        const revoked = Boolean(k.revoked_at);
        const scopes = Array.isArray(k.scopes) ? k.scopes.map(s => `<span class="badge badge-slate"><bdi dir="ltr">${_esc(s)}</bdi></span>`).join(' ') : '—';
        const wsMeta = k.workspace_id
          ? `<div class="text-xs text-muted mt-xs"><span class="badge badge-sky"><bdi dir="ltr">${_esc(_wsById(k.workspace_id)?.name || k.workspace_id)}</bdi></span></div>`
          : `<div class="text-xs text-muted mt-xs"><span class="badge badge-peach">All workspaces</span></div>`;
        const lastUsedCell = k.last_used_at
          ? `<time datetime="${_esc(k.last_used_at)}" title="${_esc(_fmtDate(k.last_used_at))}"><bdi dir="auto">${_esc(_fmtRelative(k.last_used_at))}</bdi></time>`
          : `<span class="text-muted">${_esc(_t('ws_keys_never_used', 'Never used'))}</span>`;
        let actionHtml = '—';
        if (!revoked) {
          if (_pendingRevokeKeyId === k.id) {
            actionHtml = `
              <span class="ws-inline-confirm">
                <button type="button" class="btn btn-ghost btn-sm" data-cancel-revoke="${_esc(k.id)}">Cancel</button>
                <button type="button" class="btn btn-danger btn-sm" data-confirm-revoke="${_esc(k.id)}">Revoke key</button>
              </span>`;
          } else {
            actionHtml = `<button type="button" class="btn btn-danger btn-sm" data-revoke-key="${_esc(k.id)}">Revoke</button>`;
          }
        }
        return `
          <tr>
            <td><strong>${_esc(k.name || 'API Key')}</strong>${wsMeta}</td>
            <td><code dir="ltr">${_esc(k.key_prefix || 'auto_')}…</code></td>
            <td>${scopes}</td>
            <td><bdi dir="auto">${_esc(_fmtDate(k.created_at))}</bdi></td>
            <td>${lastUsedCell}</td>
            <td><span class="badge ${revoked ? 'badge-peach' : 'badge-mint'}">${revoked ? 'Revoked' : 'Active'}</span></td>
            <td class="ws-col-action">${actionHtml}</td>
          </tr>`;
      }).join('');

      tbody.querySelectorAll('[data-revoke-key]').forEach(btn => {
        btn.addEventListener('click', () => {
          _pendingRevokeKeyId = btn.dataset.revokeKey;
          loadApiKeys();
        });
      });
      tbody.querySelectorAll('[data-cancel-revoke]').forEach(btn => {
        btn.addEventListener('click', () => {
          _pendingRevokeKeyId = null;
          loadApiKeys();
        });
      });
      tbody.querySelectorAll('[data-confirm-revoke]').forEach(btn => {
        btn.addEventListener('click', async () => {
          const id = btn.dataset.confirmRevoke;
          btn.disabled = true;
          try {
            await _api(`/api/v1/api-keys/${encodeURIComponent(id)}`, { method: 'DELETE' });
            _pendingRevokeKeyId = null;
            _setStatus('ws-keys-status', 'API key revoked. Any client using it will receive HTTP 401.', 'success');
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

  // ─── Audit Trail (My Activity vs Workspace Log) ────────────────────────────
  async function loadAuditLogs() {
    const tbody = document.getElementById('ws-audit-tbody');
    const limit = Number(document.getElementById('ws-audit-limit')?.value || 50);
    _syncAuditToggle();
    _setStatus('ws-audit-status', 'Loading audit logs…');
    try {
      let url = `/api/v1/audit-logs?view=personal&limit=${encodeURIComponent(limit)}`;
      if (_auditView === 'workspace' && _activeWsId) {
        url = `/api/v1/audit-logs?view=workspace&workspace_id=${encodeURIComponent(_activeWsId)}&limit=${encodeURIComponent(limit)}`;
      }
      const data = await _api(url);
      const events = Array.isArray(data.events) ? data.events : [];
      if (!tbody) return;
      if (!events.length) {
        tbody.innerHTML = '<tr><td colspan="4" class="ws-empty-cell">No audit events recorded yet.</td></tr>';
        _setStatus('ws-audit-status', '');
        return;
      }
      tbody.innerHTML = events.map(ev => {
        const meta = ev.metadata && Object.keys(ev.metadata).length ? JSON.stringify(ev.metadata) : '';
        const metaHtml = meta
          ? `<details class="ws-json-details"><summary>View JSON</summary><code dir="ltr">${_esc(meta.slice(0, 320))}</code></details>`
          : '—';
        return `
          <tr>
            <td style="white-space:nowrap;"><bdi dir="auto">${_esc(_fmtDate(ev.created_at))}</bdi></td>
            <td><code dir="ltr">${_esc(ev.action || '')}</code></td>
            <td><bdi dir="ltr">${_esc(ev.resource_type || '')} ${ev.resource_id ? `(${_esc(ev.resource_id)})` : ''}</bdi></td>
            <td class="ws-meta-cell">${metaHtml}</td>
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
    if (_wsInFlight) return;
    _wsInFlight = true;
    _showErrorBanner('');
    _toggleAuthViews(true);
    try {
      const results = await Promise.allSettled([
        loadUsage(),
        loadWorkspaces({ notify: true }),
        loadApiKeys(),
        loadMyInvites(),
      ]);
      await Promise.allSettled([loadAuditLogs(), loadWorkspaceReports(true)]);
      const failures = results.filter(r => r.status === 'rejected');
      if (failures.length) {
        _showErrorBanner(`${failures.length} workspace section(s) failed to load. Check your connection and retry.`);
      }
    } finally {
      _wsInFlight = false;
    }
  }

  function _wireQuickStart() {
    const curlTab = document.getElementById('ws-qs-tab-curl');
    const pyTab = document.getElementById('ws-qs-tab-python');
    const curlPanel = document.getElementById('ws-qs-panel-curl');
    const pyPanel = document.getElementById('ws-qs-panel-python');
    const copyBtn = document.getElementById('ws-qs-copy-btn');
    const status = document.getElementById('ws-qs-status');
    let activeLang = 'curl';

    const switchLang = (lang) => {
      activeLang = lang;
      if (curlTab) { curlTab.classList.toggle('active', lang === 'curl'); curlTab.setAttribute('aria-selected', String(lang === 'curl')); curlTab.tabIndex = lang === 'curl' ? 0 : -1; }
      if (pyTab) { pyTab.classList.toggle('active', lang === 'python'); pyTab.setAttribute('aria-selected', String(lang === 'python')); pyTab.tabIndex = lang === 'python' ? 0 : -1; }
      if (curlPanel) curlPanel.hidden = lang !== 'curl';
      if (pyPanel) pyPanel.hidden = lang !== 'python';
    };
    curlTab?.addEventListener('click', () => switchLang('curl'));
    pyTab?.addEventListener('click', () => switchLang('python'));
    copyBtn?.addEventListener('click', async () => {
      const target = activeLang === 'python' ? pyPanel : curlPanel;
      const ok = await _copyText(target?.textContent?.trim() || '');
      if (status) {
        status.textContent = '';
        setTimeout(() => { status.textContent = ok ? 'Snippet copied to clipboard.' : 'Copy failed — select and copy manually.'; }, 20);
      }
    });
  }

  // ─── Event Wiring ──────────────────────────────────────────────────────────
  document.addEventListener('DOMContentLoaded', async () => {
    _updateOfflineBanner();
    window.addEventListener('online', _updateOfflineBanner);
    window.addEventListener('offline', _updateOfflineBanner);
    _wireTabs();
    _wireQuickStart();
    // Capture one-time ?invite_token= into memory and strip from URL bar to avoid Referer leaks.
    const urlObj = new URL(window.location.href);
    const invTok = urlObj.searchParams.get('invite_token');
    if (invTok) {
      _urlInviteToken = invTok;
      urlObj.searchParams.delete('invite_token');
      window.history.replaceState(null, '', urlObj.pathname + urlObj.search + urlObj.hash);
    }
    _activateTab(_getInitialTab(), { updateUrl: false });

    document.getElementById('ws-error-retry-btn')?.addEventListener('click', () => {
      _showErrorBanner('');
      refreshAll();
    });

    document.getElementById('ws-active-ws-select')?.addEventListener('change', e => {
      _activeWsId = e.target.value;
      _syncActiveWorkspaceBar();
      loadAuditLogs();
      loadWorkspaceReports(true);
      window.dispatchEvent(new CustomEvent('autolysis:active-workspace-changed', {
        detail: { workspaceId: _activeWsId, role: _wsById(_activeWsId)?.role || 'viewer' },
      }));
    });
    document.getElementById('ws-reports-refresh-btn')?.addEventListener('click', () => loadWorkspaceReports(true));
    document.getElementById('ws-reports-load-more')?.addEventListener('click', () => loadWorkspaceReports(false));

    document.getElementById('ws-audit-view-personal')?.addEventListener('click', () => {
      _auditView = 'personal';
      loadAuditLogs();
    });
    document.getElementById('ws-audit-view-workspace')?.addEventListener('click', () => {
      _auditView = 'workspace';
      loadAuditLogs();
    });

    if (window.AuthModule?.ready) {
      await Promise.race([
        AuthModule.ready.catch(() => null),
        new Promise(resolve => setTimeout(resolve, 10000)),
      ]);
    }
    _wsBootDone = true;
    await refreshAll();

    document.getElementById('ws-refresh-all-btn')?.addEventListener('click', refreshAll);
    document.getElementById('ws-audit-limit')?.addEventListener('change', loadAuditLogs);
    document.getElementById('ws-audit-refresh-btn')?.addEventListener('click', loadAuditLogs);

    document.getElementById('ws-create-form')?.addEventListener('submit', async e => {
      e.preventDefault();
      const btn = document.getElementById('ws-create-btn');
      if (btn) btn.disabled = true;
      try {
        const res = await _api('/api/v1/workspaces', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: document.getElementById('ws-new-name').value.trim(),
            region: document.getElementById('ws-new-region').value,
            retention_days: Number(document.getElementById('ws-new-retention').value),
          }),
        });
        if (res.workspace?.id) _activeWsId = res.workspace.id;
        e.target.reset();
        document.getElementById('ws-new-retention').value = '30';
        _setStatus('ws-list-status', 'Workspace created.', 'success');
        await loadWorkspaces({ notify: true });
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

  window.addEventListener('autolysis:auth-changed', () => {
    if (_wsBootDone) refreshAll();
  });
})();
