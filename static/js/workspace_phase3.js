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
  let _previewReturnFocus = null;
  let _confirmDelConnId = '';
  let _confirmAnalyzeConnId = '';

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

  function _fmtShortTime(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '';
    return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
  }

  function _closePreviewModal() {
    const modal = document.getElementById('ws-conn-preview-modal');
    if (modal) modal.classList.add('hidden');
    if (_previewReturnFocus && typeof _previewReturnFocus.focus === 'function') {
      _previewReturnFocus.focus();
      _previewReturnFocus = null;
    }
  }

  function _openPreviewModal(label, preview, triggerBtn) {
    const modal = document.getElementById('ws-conn-preview-modal');
    const titleEl = document.getElementById('ws-conn-preview-title');
    const tbody = document.getElementById('ws-conn-preview-tbody');
    const warnEl = document.getElementById('ws-conn-preview-warnings');
    const metaEl = document.getElementById('ws-conn-preview-meta');
    if (!modal || !tbody) return;
    _previewReturnFocus = triggerBtn || document.activeElement;
    if (titleEl) titleEl.textContent = `Schema Preview · ${label}`;
    const warns = Array.isArray(preview.warnings) ? preview.warnings : [];
    if (warnEl) {
      warnEl.classList.toggle('hidden', !warns.length);
      warnEl.innerHTML = warns.map(w => `<div class="badge badge-warn-rows">${_esc(w)}</div>`).join('');
    }
    const cols = Array.isArray(preview.columns) ? preview.columns : [];
    tbody.innerHTML = cols.length
      ? cols.map(col => `
          <tr>
            <td><code dir="ltr">${_esc(col.name)}</code></td>
            <td><span class="badge badge-slate"><bdi dir="ltr">${_esc(col.dtype)}</bdi></span></td>
            <td>${_esc(col.null_count)}</td>
          </tr>`).join('')
      : '<tr><td colspan="3" class="text-muted">No columns returned in sample.</td></tr>';
    if (metaEl) {
      metaEl.textContent = `${cols.length} columns · ${preview.row_count_sampled ?? 0} rows sampled · ${preview.latency_ms ?? 0} ms · 0 raw rows returned`;
    }
    modal.classList.remove('hidden');
    document.getElementById('ws-conn-preview-close')?.focus();
  }

  function _renderConnList(listEl, items, wsId) {
    const isViewer = _activeRole() === 'viewer';
    const detailsEl = document.getElementById('ws-conn-form-details');
    if (detailsEl && _connectorsEnabled && !items.length) {
      detailsEl.setAttribute('open', '');
    }
    if (!_connectorsEnabled || !items.length) {
      listEl.innerHTML = _connectorsEnabled
        ? '<p class="text-sm text-muted">No connectors saved in this workspace yet.</p>'
        : '';
      return;
    }
    listEl.innerHTML = items.map(c => {
      const testStatus = c.last_test_status;
      const testBadge = testStatus === 'ok'
        ? `<span class="badge badge-mint">OK${c.last_tested_at ? ` · ${_esc(_fmtShortTime(c.last_tested_at))}` : ''}</span>`
        : testStatus === 'error'
          ? `<span class="badge badge-warn-rows">Error${c.last_tested_at ? ` · ${_esc(_fmtShortTime(c.last_tested_at))}` : ''}</span>`
          : '<span class="badge badge-slate">Untested</span>';
      const delBlock = _confirmDelConnId === c.id
        ? `<span class="ws-conn-inline-panel" role="group" aria-label="Confirm delete connector">
             <button type="button" class="btn btn-danger btn-sm" data-confirm-del-conn="${_esc(c.id)}">Confirm delete</button>
             <button type="button" class="btn btn-ghost btn-sm" data-cancel-del-conn="1">Cancel</button>
           </span>`
        : `<button type="button" class="btn btn-danger btn-sm" data-del-conn="${_esc(c.id)}">Delete</button>`;
      const analyzeBlock = _confirmAnalyzeConnId === c.id
        ? `<div class="ws-conn-inline-panel mt-sm" role="group" aria-label="Confirm snapshot analysis">
             <span class="text-xs text-muted">Pull a bounded snapshot into a temporary 2-hour analysis job?</span>
             <button type="button" class="btn btn-primary btn-sm" data-confirm-analyze-conn="${_esc(c.id)}">Run snapshot</button>
             <button type="button" class="btn btn-ghost btn-sm" data-cancel-analyze-conn="1">Cancel</button>
           </div>`
        : '';
      return `
      <div class="ws-card ws-conn-card">
        <div class="ws-grow">
          <div class="ws-card-name">${_esc(c.label)}</div>
          <div class="ws-card-badges mt-sm">
            <span class="badge badge-sky"><bdi dir="ltr">${_esc(c.kind)}</bdi></span>
            ${c.kind === 'google_sheets' ? '<span class="badge badge-warn-rows">Link-shared CSV only</span>' : ''}
            ${testBadge}
            <span class="badge badge-zero-rows">Credential saved · never shown</span>
          </div>
          ${c.last_test_status === 'error' && c.last_test_error
            ? `<p class="ws-conn-error-line text-xs mt-xs" role="note">${_esc(c.last_test_error)}</p>`
            : ''}
          ${isViewer ? '' : analyzeBlock}
        </div>
        ${isViewer ? '' : `
        <div class="ws-conn-actions-row">
          <button type="button" class="btn btn-secondary btn-sm" data-test-conn="${_esc(c.id)}">Test Connection</button>
          <button type="button" class="btn btn-secondary btn-sm" data-preview-conn="${_esc(c.id)}" data-conn-label="${_esc(c.label)}">Preview Schema</button>
          <button type="button" class="btn btn-primary btn-sm" data-analyze-conn="${_esc(c.id)}">Analyze Snapshot</button>
          <span class="ws-conn-sep" aria-hidden="true"></span>
          ${delBlock}
        </div>`}
      </div>`;
    }).join('');

    listEl.querySelectorAll('[data-test-conn]').forEach(btn => {
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        _setStatus('ws-conn-status', 'Testing connector (10s timeout)...', 'info');
        try {
          const res = await _api(`/api/v1/connectors/${encodeURIComponent(btn.dataset.testConn)}/test`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ workspace_id: wsId }),
          });
          const warnTxt = Array.isArray(res.data?.warnings) && res.data.warnings.length
            ? ` Warning: ${res.data.warnings.join(' ')}`
            : '';
          if (!res.ok || !res.data?.ok) {
            _setStatus('ws-conn-status', `${res.data?.message || res.data?.error || 'Connection test failed.'}${warnTxt}`, 'error');
          } else {
            _setStatus('ws-conn-status', `${res.data.message || 'Connection OK.'} (${res.data.latency_ms ?? 0} ms)${warnTxt}`, 'success');
          }
          await _loadConnectors();
        } catch (err) {
          _setStatus('ws-conn-status', _errMsg(err, 'Connection test failed.'), 'error');
        } finally {
          if (btn.isConnected) btn.disabled = false;
        }
      });
    });

    listEl.querySelectorAll('[data-preview-conn]').forEach(btn => {
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        _setStatus('ws-conn-status', 'Fetching schema metadata only...', 'info');
        try {
          const res = await _api(`/api/v1/connectors/${encodeURIComponent(btn.dataset.previewConn)}/preview`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ workspace_id: wsId }),
          });
          if (!res.ok) {
            _setStatus('ws-conn-status', res.data?.error || 'Schema preview failed.', 'error');
            return;
          }
          _setStatus('ws-conn-status', 'Schema preview loaded (0 raw rows returned).', 'success');
          _openPreviewModal(btn.dataset.connLabel || 'Connector', res.data || {}, btn);
        } catch (err) {
          _setStatus('ws-conn-status', _errMsg(err, 'Schema preview failed.'), 'error');
        } finally {
          if (btn.isConnected) btn.disabled = false;
        }
      });
    });

    listEl.querySelectorAll('[data-analyze-conn]').forEach(btn => {
      btn.addEventListener('click', () => {
        _confirmAnalyzeConnId = btn.dataset.analyzeConn;
        _confirmDelConnId = '';
        _renderConnList(listEl, items, wsId);
      });
    });
    listEl.querySelectorAll('[data-cancel-analyze-conn]').forEach(btn => {
      btn.addEventListener('click', () => {
        _confirmAnalyzeConnId = '';
        _renderConnList(listEl, items, wsId);
      });
    });
    listEl.querySelectorAll('[data-confirm-analyze-conn]').forEach(btn => {
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        _setStatus('ws-conn-status', 'Pulling bounded snapshot and starting job...', 'info');
        try {
          const res = await _api(`/api/v1/connectors/${encodeURIComponent(btn.dataset.confirmAnalyzeConn)}/analyze`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ workspace_id: wsId, save_mode: 'ephemeral' }),
          });
          _confirmAnalyzeConnId = '';
          if (!res.ok || !res.data?.job_id) {
            _setStatus('ws-conn-status', res.data?.error || 'Could not start snapshot analysis.', 'error');
            _renderConnList(listEl, items, wsId);
            return;
          }
          const stEl = document.getElementById('ws-conn-status');
          if (stEl) {
            const jid = encodeURIComponent(res.data.job_id);
            stEl.className = 'ws-status-line ws-status-success';
            stEl.innerHTML = `Snapshot analysis queued. <a class="proof-link" href="/?job=${jid}">Open job →</a>`;
          }
          _renderConnList(listEl, items, wsId);
        } catch (err) {
          _confirmAnalyzeConnId = '';
          _setStatus('ws-conn-status', _errMsg(err, 'Could not start snapshot analysis.'), 'error');
          _renderConnList(listEl, items, wsId);
        }
      });
    });

    listEl.querySelectorAll('[data-del-conn]').forEach(btn => {
      btn.addEventListener('click', () => {
        _confirmDelConnId = btn.dataset.delConn;
        _confirmAnalyzeConnId = '';
        _renderConnList(listEl, items, wsId);
      });
    });
    listEl.querySelectorAll('[data-cancel-del-conn]').forEach(btn => {
      btn.addEventListener('click', () => {
        _confirmDelConnId = '';
        _renderConnList(listEl, items, wsId);
      });
    });
    listEl.querySelectorAll('[data-confirm-del-conn]').forEach(btn => {
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        try {
          const res = await _api(`/api/v1/connectors/${encodeURIComponent(btn.dataset.confirmDelConn)}?workspace_id=${encodeURIComponent(wsId)}`, { method: 'DELETE' });
          _confirmDelConnId = '';
          if (!res.ok) _setStatus('ws-conn-status', res.data?.error || 'Delete failed', 'error');
          else await _loadConnectors();
        } catch (err) {
          _confirmDelConnId = '';
          _setStatus('ws-conn-status', _errMsg(err, 'Delete failed'), 'error');
        } finally {
          if (btn.isConnected) btn.disabled = false;
        }
      });
    });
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
    _renderConnList(listEl, items, wsId);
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

    document.getElementById('ws-conn-preview-close')?.addEventListener('click', _closePreviewModal);
    document.getElementById('ws-conn-preview-done')?.addEventListener('click', _closePreviewModal);
    document.getElementById('ws-conn-preview-modal')?.addEventListener('click', e => {
      if (e.target === e.currentTarget) _closePreviewModal();
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape') {
        const modal = document.getElementById('ws-conn-preview-modal');
        if (modal && !modal.classList.contains('hidden')) _closePreviewModal();
      }
    });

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
        const sqlVal = (document.getElementById('conn-pg-sql')?.value || '').trim().slice(0, 2000);
        meta = { sql: sqlVal, sql_preview: sqlVal.slice(0, 180) };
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
