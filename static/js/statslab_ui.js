/**
 * static/js/statslab_ui.js — Autolysis v3 (Phase 3)
 * Wires the strict opt-in Pyodide Stats Lab card inside #panel-stats.
 * Fetches 0 KB of Pyodide until the user explicitly clicks "Load Stats Lab".
 */
(function () {
  'use strict';

  let _selectedTest = 'welch_t';
  let _loaded = false;
  let _localFile = null;
  let _columns = [];

  function _esc(v) {
    if (window.escapeHtml) return window.escapeHtml(v);
    return String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function _setStatus(msg, kind = '') {
    const el = document.getElementById('statslab-status');
    if (!el) return;
    el.textContent = msg || '';
    el.className = `ws-status-line${kind ? ` ws-status-${kind}` : ''}`;
  }

  function _parseHeadersFromFile(file) {
    return new Promise(resolve => {
      const slice = file.slice(0, 8192);
      const reader = new FileReader();
      reader.onload = () => {
        const line = String(reader.result || '').split(/\r?\n/)[0] || '';
        const cols = line.split(',').map(c => c.replace(/^"|"$/g, '').trim()).filter(Boolean);
        resolve(cols);
      };
      reader.onerror = () => resolve([]);
      reader.readAsText(slice);
    });
  }

  function _renderColInputs() {
    const wrap = document.getElementById('statslab-col-inputs');
    if (!wrap) return;
    const labels = {
      welch_t: ['Group column (2 values)', 'Numeric metric column'],
      mannwhitney: ['Group column (2 values)', 'Numeric metric column'],
      chi_square: ['Category column A', 'Category column B'],
      anova: ['Group column (2+ values)', 'Numeric metric column'],
      ols: ['Predictor X (numeric)', 'Outcome Y (numeric)'],
    }[_selectedTest] || ['Column A', 'Column B'];

    const opts = _columns.map(c => `<option value="${_esc(c)}">${_esc(c)}</option>`).join('');
    wrap.innerHTML = `
      <div class="form-group ws-grow">
        <label class="form-label" for="statslab-col-a">${_esc(labels[0])}</label>
        <select id="statslab-col-a" class="form-input">${opts || '<option value="">Load a CSV first</option>'}</select>
      </div>
      <div class="form-group ws-grow">
        <label class="form-label" for="statslab-col-b">${_esc(labels[1])}</label>
        <select id="statslab-col-b" class="form-input">${opts || '<option value="">Load a CSV first</option>'}</select>
      </div>`;
    if (_columns.length >= 2) {
      const b = document.getElementById('statslab-col-b');
      if (b) b.value = _columns[1];
    }
    _syncRunBtn();
  }

  function _syncRunBtn() {
    const btn = document.getElementById('statslab-run-btn');
    const hint = document.getElementById('statslab-run-hint');
    const ready = _loaded && Boolean(_localFile) && _columns.length >= 2;
    if (btn) btn.disabled = !ready;
    if (hint) hint.classList.toggle('hidden', ready);
  }

  function _initDeviceGate() {
    const lab = window.PyodideStatsLab;
    if (!lab) return;
    const sup = lab.checkSupport();
    const loadBtn = document.getElementById('statslab-load-btn');
    const warnBox = document.getElementById('statslab-device-warn');
    const warnText = document.getElementById('statslab-device-warn-text');
    const ack = document.getElementById('statslab-lowram-ack');

    if (sup.blockedNetwork || !sup.supported) {
      if (warnBox) warnBox.classList.remove('hidden');
      if (warnText) warnText.textContent = sup.reasons.join(' ');
      if (loadBtn) loadBtn.disabled = true;
      return;
    }
    if (sup.lowMemory) {
      if (warnBox) warnBox.classList.remove('hidden');
      if (warnText) warnText.textContent = sup.reasons.join(' ');
      if (loadBtn) loadBtn.disabled = true;
      ack?.addEventListener('change', () => {
        if (loadBtn) loadBtn.disabled = !ack.checked;
      });
    }
  }

  function _renderResult(res) {
    const box = document.getElementById('statslab-result');
    if (!box) return;
    document.getElementById('statslab-result-title').textContent = res.test || _selectedTest;
    const pVal = Number(res.p_value);
    const sig = Number.isFinite(pVal) && pVal < 0.05;
    const badge = document.getElementById('statslab-sig-badge');
    if (badge) {
      badge.className = `badge ${sig ? 'badge-mint' : 'badge-slate'}`;
      badge.textContent = sig ? 'Significant (p < 0.05)' : 'Not significant (p >= 0.05)';
    }
    document.getElementById('statslab-result-kpis').innerHTML = [
      { l: 'Statistic', v: String(res.statistic) },
      { l: 'p-value', v: Number.isFinite(pVal) ? (pVal < 0.0001 ? '< 0.0001' : pVal.toFixed(4)) : '—' },
      { l: res.effect_size?.name || 'Effect size', v: String(res.effect_size?.value ?? '—') },
      { l: 'Sample size (n)', v: String(res.n ?? '—') },
    ].map(k => `<div class="ws-kpi"><div class="ws-kpi-val"><bdi dir="ltr">${_esc(k.v)}</bdi></div><div class="ws-kpi-label">${_esc(k.l)}</div></div>`).join('');
    document.getElementById('statslab-assumption-note').textContent = res.assumption_note || '';
    document.getElementById('statslab-plain-summary').textContent = res.summary || '';
    box.classList.remove('hidden');
  }

  document.addEventListener('DOMContentLoaded', () => {
    if (!document.getElementById('statslab-card')) return;
    _initDeviceGate();

    document.getElementById('statslab-load-btn')?.addEventListener('click', () => {
      _loaded = true;
      document.getElementById('statslab-gate')?.classList.add('hidden');
      document.getElementById('statslab-workbench')?.classList.remove('hidden');
      const badge = document.getElementById('statslab-runtime-badge');
      if (badge) {
        badge.className = 'badge badge-sky';
        badge.textContent = 'Ready · downloads SciPy on first test';
      }
      _renderColInputs();
    });

    document.getElementById('statslab-file-input')?.addEventListener('change', async e => {
      const f = e.target.files?.[0];
      if (!f) return;
      if (f.size > 20 * 1024 * 1024) {
        _setStatus('CSV exceeds the 20 MB Stats Lab cap.', 'error');
        _localFile = null;
        _columns = [];
      } else {
        _localFile = f;
        _columns = await _parseHeadersFromFile(f);
        _setStatus(`Loaded ${f.name} locally (${_columns.length} columns).`, 'success');
      }
      _renderColInputs();
    });

    document.querySelectorAll('.statslab-test-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        _selectedTest = btn.dataset.test || 'welch_t';
        document.querySelectorAll('.statslab-test-btn').forEach(b => {
          const on = b === btn;
          b.classList.toggle('active', on);
          b.setAttribute('aria-checked', String(on));
        });
        _renderColInputs();
      });
    });

    document.getElementById('statslab-cancel-run-btn')?.addEventListener('click', () => {
      window.PyodideStatsLab?.cancel?.();
      _setStatus('Computation cancelled.', 'error');
      document.getElementById('statslab-cancel-run-btn')?.classList.add('hidden');
      _syncRunBtn();
    });

    document.getElementById('statslab-run-btn')?.addEventListener('click', async () => {
      const colA = document.getElementById('statslab-col-a')?.value || '';
      const colB = document.getElementById('statslab-col-b')?.value || '';
      const runBtn = document.getElementById('statslab-run-btn');
      const cancelBtn = document.getElementById('statslab-cancel-run-btn');
      if (runBtn) runBtn.disabled = true;
      cancelBtn?.classList.remove('hidden');
      try {
        const res = await window.PyodideStatsLab.runTest({
          file: _localFile,
          testKind: _selectedTest,
          colA,
          colB,
          onStatus: msg => _setStatus(msg),
        });
        _renderResult(res);
        _setStatus('Test completed locally (0 raw rows uploaded).', 'success');
        const badge = document.getElementById('statslab-runtime-badge');
        if (badge) {
          badge.className = 'badge badge-zero-rows';
          badge.textContent = 'Runtime loaded (local worker)';
        }
      } catch (err) {
        _setStatus(err.message || 'Stats Lab error.', 'error');
      } finally {
        cancelBtn?.classList.add('hidden');
        _syncRunBtn();
      }
    });
  });
})();
