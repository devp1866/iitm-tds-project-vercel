/**
 * static/js/workspace_phase3.js — Autolysis Workspace Data & KPIs Module
 * Wires Read-Only Connectors (Google Sheets -> Postgres RO -> Stripe rk_)
 * and Workspace Semantic Metric Dictionary inside /workspace?tab=data,
 * synchronized to the promoted #ws-active-ws-select workspace switcher.
 */
(function () {
  'use strict';

  const REQ_TIMEOUT_MS = 10_000;
  let _activeKind = 'google_sheets';
  let _connectorsEnabled = false;
  let _wsList = [];
  let _p3InFlight = false;
  let _p3BootDone = false;

  function _esc(v) {
    if (window.escapeHtml) return window.escapeHtml(v);
    return String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function _setStatus(id, msg, kind = '') {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = msg || '';
    el.className = `ws-status-line${kind ? ` ws-status-${kind}` : ''}`;
  }

  function _errMsg(err, fallback) {
    if (err && err.name === 'AbortError') return 'Request timed out — please retry.';
    return err?.message || fallback;
  }

  async function _api(url, opts = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), REQ_TIMEOUT_MS);
    try {
      const fn = window.AuthModule?.authenticatedFetch
        ? AuthModule.authenticatedFetch.bind(AuthModule)
        : fetch;
      const res = await fn(url, { ...opts, signal: ctrl.signal });
      const data = await res.json().catch(() => ({}));
      return { ok: res.ok, status: res.status, data };
    } finally {
      clearTimeout(timer);
    }
  }

  function _activeWsId() {
    return window.WorkspaceState?.getActiveWorkspaceId?.()
      || document.getElementById('ws-active-ws-select')?.value
      || '';
  }

  function _activeRole() {
    const id = _activeWsId();
    const found = _wsList.find(w => w.id === id);
    return found?.role || window.WorkspaceState?.getActiveRole?.() || 'viewer';
  }

  function _syncRoleUi() {
    const isViewer = _activeRole() === 'viewer';
    document.getElementById('ws-conn-viewer-badge')?.classList.toggle('hidden', !isViewer);
    document.getElementById('ws-conn-viewer-note')?.classList.toggle('hidden', !isViewer);
    document.getElementById('ws-metrics-viewer-badge')?.classList.toggle('hidden', !isViewer);
    document.getElementById('ws-metrics-viewer-note')?.classList.toggle('hidden', !isViewer);

    const detailsEl = document.getElementById('ws-conn-form-details');
    if (detailsEl && !_connectorsEnabled) {
      detailsEl.removeAttribute('open');
    }

    const disableConn = isViewer || !_connectorsEnabled || !_activeWsId();
    const saveBtn = document.getElementById('ws-conn-save-btn');
    if (saveBtn) {
      saveBtn.disabled = disableConn;
      if (!_connectorsEnabled) saveBtn.setAttribute('aria-describedby', 'ws-conn-disabled-banner');
      else if (isViewer) saveBtn.setAttribute('aria-describedby', 'ws-conn-viewer-note');
      else saveBtn.removeAttribute('aria-describedby');
    }

    const addMetricBtn = document.getElementById('ws-metric-add-btn');
    if (addMetricBtn) {
      addMetricBtn.disabled = isViewer || !_activeWsId();
      const limitHint = document.getElementById('ws-metric-limit-hint');
      if (isViewer) addMetricBtn.setAttribute('aria-describedby', 'ws-metrics-viewer-note');
      else if (limitHint && !limitHint.classList.contains('hidden')) addMetricBtn.setAttribute('aria-describedby', 'ws-metric-limit-hint');
      else addMetricBtn.removeAttribute('aria-describedby');
    }
  }

  async function _loadWorkspaces() {
    if (window.WorkspaceState?.getWorkspaces) {
      const fromShared = window.WorkspaceState.getWorkspaces();
      if (Array.isArray(fromShared) && fromShared.length) {
        _wsList = fromShared;
        _syncRoleUi();
        return;
      }
    }
    let ok = false, data = {};
    try {
      const resp = await _api('/api/v1/workspaces');
      ok = resp.ok;
      data = resp.data || {};
    } catch (err) {
      _setStatus('ws-conn-status', _errMsg(err, 'Could not load workspaces.'), 'error');
      return;
    }
    if (!ok) return;
    _wsList = Array.isArray(data.workspaces) ? data.workspaces : [];
    _syncRoleUi();
  }

  async function _loadConnectors() {
    const wsId = _activeWsId();
    const qs = wsId ? `?workspace_id=${encodeURIComponent(wsId)}` : '';
    let status = 0, data = {};
    try {
      const resp = await _api(`/api/v1/connectors${qs}`);
      status = resp.status;
      data = resp.data || {};
    } catch (err) {
      _setStatus('ws-conn-status', _errMsg(err, 'Could not load connectors.'), 'error');
      return;
    }
    _connectorsEnabled = status !== 503 && Boolean(data.enabled);
    if (!_connectorsEnabled && status !== 503 && status >= 400) {
      _setStatus('ws-conn-status', data.error || 'Could not load connectors.', 'error');
    }
    document.getElementById('ws-conn-disabled-banner')?.classList.toggle('hidden', _connectorsEnabled);
    _syncRoleUi();

    const listEl = document.getElementById('ws-conn-list');
    if (!listEl) return;
    const items = Array.isArray(data.connectors) ? data.connectors : [];
    if (!_connectorsEnabled || !items.length) {
      listEl.innerHTML = _connectorsEnabled
        ? '<p class="text-sm text-muted">No connectors saved in this workspace yet.</p>'
        : '';
      return;
    }
    const isViewer = _activeRole() === 'viewer';
    listEl.innerHTML = items.map(c => `
      <div class="ws-card">
        <div>
          <div class="ws-card-name">${_esc(c.label)}</div>
          <div class="ws-card-badges mt-sm">
            <span class="badge badge-sky"><bdi dir="ltr">${_esc(c.kind)}</bdi></span>
            <span class="badge badge-zero-rows">Credential saved · never shown</span>
          </div>
        </div>
        ${isViewer ? '' : `<button type="button" class="btn btn-danger btn-sm" data-del-conn="${_esc(c.id)}">Delete</button>`}
      </div>`).join('');
    listEl.querySelectorAll('[data-del-conn]').forEach(btn => {
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        try {
          const res = await _api(`/api/v1/connectors/${encodeURIComponent(btn.dataset.delConn)}?workspace_id=${encodeURIComponent(wsId)}`, { method: 'DELETE' });
          if (!res.ok) _setStatus('ws-conn-status', res.data?.error || 'Delete failed', 'error');
          else await _loadConnectors();
        } catch (err) {
          _setStatus('ws-conn-status', _errMsg(err, 'Delete failed'), 'error');
        } finally {
          if (btn.isConnected) btn.disabled = false;
        }
      });
    });
  }

  async function _loadMetrics() {
    const wsId = _activeWsId();
    const tbody = document.getElementById('ws-metrics-tbody');
    const countEl = document.getElementById('ws-metrics-count');
    if (!tbody || !wsId) {
      if (tbody) tbody.innerHTML = '<tr><td colspan="5" class="text-muted">Create or select a workspace to manage KPI metrics.</td></tr>';
      if (countEl) countEl.textContent = '0 / 25 metrics';
      return;
    }
    let ok = false, data = {};
    try {
      const resp = await _api(`/api/v1/workspaces/${encodeURIComponent(wsId)}/metrics`);
      ok = resp.ok;
      data = resp.data || {};
    } catch (err) {
      _setStatus('ws-metrics-status', _errMsg(err, 'Could not load metrics.'), 'error');
      return;
    }
    if (!ok) {
      _setStatus('ws-metrics-status', data?.error || 'Could not load metrics.', 'error');
      return;
    }
    const items = Array.isArray(data.metrics) ? data.metrics : [];
    if (countEl) {
      countEl.textContent = `${items.length} / 25 metrics`;
      countEl.className = `badge ${items.length >= 23 ? 'badge-warn-rows' : 'badge-slate'} metric-count-pill`;
    }
    document.getElementById('ws-metric-limit-hint')?.classList.toggle('hidden', items.length < 25);
    _syncRoleUi();
    const isViewer = _activeRole() === 'viewer';
    if (!items.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="text-muted">No KPI metrics pinned yet. Add one above to prevent silent formula assumptions.</td></tr>';
      return;
    }
    tbody.innerHTML = items.map(m => `
      <tr>
        <td><strong>${_esc(m.label)}</strong><div class="text-xs text-muted"><bdi dir="ltr">${_esc(m.slug)}</bdi></div></td>
        <td><code dir="ltr">${_esc(m.formula_sql)}</code></td>
        <td>${_esc(m.unit || '—')}</td>
        <td>${_esc(m.description || '—')}</td>
        <td class="ws-col-action">${isViewer ? '—' : `<button type="button" class="btn btn-danger btn-sm" data-del-metric="${_esc(m.slug)}">Delete</button>`}</td>
      </tr>`).join('');
    tbody.querySelectorAll('[data-del-metric]').forEach(btn => {
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        try {
          const res = await _api(`/api/v1/workspaces/${encodeURIComponent(wsId)}/metrics/${encodeURIComponent(btn.dataset.delMetric)}`, { method: 'DELETE' });
          if (!res.ok) _setStatus('ws-metrics-status', res.data?.error || 'Delete failed', 'error');
          else await _loadMetrics();
        } catch (err) {
          _setStatus('ws-metrics-status', _errMsg(err, 'Delete failed'), 'error');
        } finally {
          if (btn.isConnected) btn.disabled = false;
        }
      });
    });
  }

  function _switchProviderTab(kind, btn) {
    _activeKind = kind;
    const map = {
      google_sheets: 'conn-panel-sheets',
      postgres_ro: 'conn-panel-postgres',
      stripe_ro: 'conn-panel-stripe',
    };
    document.querySelectorAll('.conn-tabs [role="tab"]').forEach(t => {
      const on = t === btn;
      t.classList.toggle('active', on);
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
    });
    Object.entries(map).forEach(([k, id]) => {
      const panel = document.getElementById(id);
      if (panel) panel.hidden = k !== kind;
    });
  }

  function _wireEvents() {
    document.getElementById('conn-tab-sheets')?.addEventListener('click', e => _switchProviderTab('google_sheets', e.currentTarget));
    document.getElementById('conn-tab-postgres')?.addEventListener('click', e => _switchProviderTab('postgres_ro', e.currentTarget));
    document.getElementById('conn-tab-stripe')?.addEventListener('click', e => _switchProviderTab('stripe_ro', e.currentTarget));

    document.getElementById('ws-conn-form')?.addEventListener('submit', async e => {
      e.preventDefault();
      const wsId = _activeWsId();
      if (!wsId || !_connectorsEnabled) return;
      let label = '', credential = '', meta = {};
      if (_activeKind === 'google_sheets') {
        label = document.getElementById('conn-sheets-label')?.value.trim() || '';
        credential = document.getElementById('conn-sheets-url')?.value.trim() || '';
        meta = { range: document.getElementById('conn-sheets-range')?.value.trim() || '' };
      } else if (_activeKind === 'postgres_ro') {
        label = document.getElementById('conn-pg-label')?.value.trim() || '';
        credential = document.getElementById('conn-pg-uri')?.value || '';
        meta = { sql_preview: (document.getElementById('conn-pg-sql')?.value || '').slice(0, 180) };
      } else {
        label = document.getElementById('conn-stripe-label')?.value.trim() || '';
        credential = document.getElementById('conn-stripe-key')?.value.trim() || '';
        meta = { resource: document.getElementById('conn-stripe-resource')?.value || 'charges' };
      }
      const saveBtn = document.getElementById('ws-conn-save-btn');
      if (saveBtn) saveBtn.disabled = true;
      try {
        const { ok, data } = await _api('/api/v1/connectors', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ workspace_id: wsId, kind: _activeKind, label, credential, config_meta: meta }),
        });
        if (!ok) {
          _setStatus('ws-conn-status', data?.error || 'Could not save connector.', 'error');
          return;
        }
        _setStatus('ws-conn-status', 'Connector saved (credential write-only).', 'success');
        await _loadConnectors();
      } catch (err) {
        _setStatus('ws-conn-status', _errMsg(err, 'Could not save connector.'), 'error');
      } finally {
        ['conn-pg-uri', 'conn-stripe-key'].forEach(id => { const el = document.getElementById(id); if (el) el.value = ''; });
        _syncRoleUi();
      }
    });

    const labelEl = document.getElementById('ws-metric-label');
    const slugEl = document.getElementById('ws-metric-slug');
    let slugTouched = false;
    slugEl?.addEventListener('input', () => { slugTouched = true; });
    labelEl?.addEventListener('input', () => {
      if (!slugTouched && slugEl) {
        slugEl.value = labelEl.value.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 48);
      }
    });

    const KPI_TEMPLATES = {
      net_revenue: { label: 'Net Revenue', slug: 'net_revenue', unit: 'USD', formula: 'SUM(mrr - refunds)', desc: 'Revenue after refunds' },
      arpu: { label: 'ARPU', slug: 'arpu', unit: 'USD', formula: 'SUM(mrr) / NULLIF(COUNT(DISTINCT customer_id), 0)', desc: 'Average revenue per active customer' },
      churn_rate: { label: 'Churn Rate', slug: 'churn_rate', unit: '%', formula: "COUNT(CASE WHEN status = 'churned' THEN 1 END) * 100.0 / NULLIF(COUNT(*), 0)", desc: 'Share of churned accounts' },
    };
    document.querySelectorAll('[data-kpi-template]').forEach(btn => {
      btn.addEventListener('click', () => {
        const tpl = KPI_TEMPLATES[btn.dataset.kpiTemplate];
        if (!tpl) return;
        if (labelEl) labelEl.value = tpl.label;
        if (slugEl) { slugEl.value = tpl.slug; slugTouched = true; }
        const unitEl = document.getElementById('ws-metric-unit');
        const formEl = document.getElementById('ws-metric-formula');
        const descEl = document.getElementById('ws-metric-desc');
        if (unitEl) unitEl.value = tpl.unit;
        if (formEl) { formEl.value = tpl.formula; formEl.focus(); }
        if (descEl) descEl.value = tpl.desc;
        _setStatus('ws-metrics-status', 'Template loaded — adjust column names to match your dataset.', 'info');
      });
    });

    document.getElementById('ws-metric-test-btn')?.addEventListener('click', async e => {
      const wsId = _activeWsId();
      const formula = document.getElementById('ws-metric-formula')?.value.trim() || '';
      if (!formula) {
        _setStatus('ws-metrics-status', 'Enter a SQL expression first to test syntax.', 'error');
        return;
      }
      if (!wsId) {
        _setStatus('ws-metrics-status', 'Select a workspace first.', 'error');
        return;
      }
      const btn = e.currentTarget;
      btn.disabled = true;
      try {
        const { ok, data } = await _api(`/api/v1/workspaces/${encodeURIComponent(wsId)}/metrics/validate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ formula_sql: formula }),
        });
        if (!ok || !data.valid) {
          _setStatus('ws-metrics-status', data?.error || 'Invalid KPI expression.', 'error');
        } else {
          _setStatus('ws-metrics-status', 'Expression syntax is valid (pure read-only expression).', 'success');
        }
      } catch (err) {
        _setStatus('ws-metrics-status', _errMsg(err, 'Could not validate expression.'), 'error');
      } finally {
        btn.disabled = false;
      }
    });

    document.getElementById('ws-metric-form')?.addEventListener('submit', async e => {
      e.preventDefault();
      const wsId = _activeWsId();
      if (!wsId) return;
      const addBtn = document.getElementById('ws-metric-add-btn');
      if (addBtn) addBtn.disabled = true;
      try {
        const { ok, data } = await _api(`/api/v1/workspaces/${encodeURIComponent(wsId)}/metrics`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            label: labelEl?.value.trim() || '',
            slug: slugEl?.value.trim() || '',
            unit: document.getElementById('ws-metric-unit')?.value.trim() || '',
            formula_sql: document.getElementById('ws-metric-formula')?.value.trim() || '',
            description: document.getElementById('ws-metric-desc')?.value.trim() || '',
          }),
        });
        if (!ok) {
          _setStatus('ws-metrics-status', data?.error || 'Could not save metric.', 'error');
          return;
        }
        e.target.reset();
        slugTouched = false;
        _setStatus('ws-metrics-status', 'KPI metric pinned.', 'success');
        await _loadMetrics();
      } catch (err) {
        _setStatus('ws-metrics-status', _errMsg(err, 'Could not save metric.'), 'error');
      } finally {
        _syncRoleUi();
      }
    });
  }

  function _clearPhase3Ui() {
    _wsList = [];
    const cl = document.getElementById('ws-conn-list');
    if (cl) cl.innerHTML = '';
    const mb = document.getElementById('ws-metrics-tbody');
    if (mb) mb.innerHTML = '';
  }

  async function refreshPhase3() {
    if (!window.AuthModule?.getUser?.()) {
      _clearPhase3Ui();
      return;
    }
    if (_p3InFlight) return;
    _p3InFlight = true;
    try {
      await _loadWorkspaces();
      await Promise.allSettled([_loadConnectors(), _loadMetrics()]);
    } finally {
      _p3InFlight = false;
    }
  }

  document.addEventListener('DOMContentLoaded', async () => {
    _wireEvents();
    if (window.AuthModule?.ready) {
      await Promise.race([
        AuthModule.ready.catch(() => null),
        new Promise(r => setTimeout(r, 10000)),
      ]);
    }
    _p3BootDone = true;
    await refreshPhase3();
  });

  window.addEventListener('autolysis:auth-changed', () => {
    if (_p3BootDone) refreshPhase3();
  });
  window.addEventListener('autolysis:workspaces-changed', () => {
    if (_p3BootDone) refreshPhase3();
  });
  window.addEventListener('autolysis:active-workspace-changed', () => {
    if (_p3BootDone) refreshPhase3();
  });
})();
