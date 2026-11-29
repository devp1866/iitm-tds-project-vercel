/**
 * static/js/app.js
 * Main application logic: upload, job polling, result rendering, tabs.
 * Fixes: job_id propagation, freeze guards, PDF light theme, debounce.
 */

// ─── Toast System ─────────────────────────────────────────────────────────────
const TOAST_ICONS = {
  success: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`,
  error:   `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`,
  info:    `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`,
  warning: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
};

function toast(type, title, message = '', duration = 4500) {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const el = document.createElement('div');
  el.className = `toast toast-${type}`;
  el.innerHTML = `
    <span class="toast-icon">${TOAST_ICONS[type] || TOAST_ICONS.info}</span>
    <div class="toast-content">
      <div class="toast-title"></div>
      ${message ? '<div class="toast-msg"></div>' : ''}
    </div>
  `;
  el.querySelector('.toast-title').textContent = title;
  if (message) el.querySelector('.toast-msg').textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.classList.add('hiding');
    el.addEventListener('animationend', () => el.remove(), { once: true });
  }, duration);
}

// ─── Global State ─────────────────────────────────────────────────────────────
let currentJobId = null;
let currentShareToken = null;
let pollInterval = null;
let currentResults = null;
let _isDemoSelection = false;

function _requiresSignInForUpload() {
  const authConfig = window.AUTOLYSIS_CONFIG || {};
  return Boolean(authConfig.requireAuth && !(window.AuthModule && AuthModule.getUser()));
}

function _promptSignInForCustomUpload() {
  toast('info', 'Sign in required', 'Guests can analyze the Demo CSV below — sign in to upload your own files.');
  if (window.AuthModule?.open) {
    AuthModule.open('Sign in to upload your own datasets — or close to try the Demo CSV.');
  }
}

let _lastAuthUid = null;

// ─── Init ─────────────────────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', async () => {
  if (window.AuthModule?.ready) await AuthModule.ready;
  _lastAuthUid = window.AuthModule?.getUser?.()?.uid || null;
  const params = new URLSearchParams(window.location.search);
  const urlJobId = params.get('job');
  const saved = sessionStorage.getItem('autolysis_result');

  if (urlJobId) {
    try {
      const parsed = saved ? JSON.parse(saved) : null;
      if (parsed && parsed.job_id === urlJobId) {
        currentJobId = parsed.job_id;
        currentShareToken = parsed.share_token || null;
        _applyResults(parsed);
      } else {
        await fetchAndShowResult(urlJobId);
      }
    } catch {
      sessionStorage.removeItem('autolysis_result');
    }
  } else if (saved) {
    try {
      const data = JSON.parse(saved);
      currentJobId = data.job_id || null;
      currentShareToken = data.share_token || null;
      _applyResults(data);
    } catch {
      sessionStorage.removeItem('autolysis_result');
    }
  }
  initUploadZone();
  initTabs();
});

window.addEventListener('autolysis:auth-changed', event => {
  const nextUid = event.detail?.user?.uid || null;
  if (_lastAuthUid === nextUid) return;
  const hadPreviousUser = _lastAuthUid !== null;
  _lastAuthUid = nextUid;
  if (hadPreviousUser || currentResults) {
    try { sessionStorage.removeItem('autolysis_result'); } catch {}
    clearInterval(pollInterval);
    currentJobId = null;
    window.currentJobId = null;
    currentShareToken = null;
    currentResults = null;
    if (window.ChatModule?.reset) window.ChatModule.reset();
    document.getElementById('chat-fab')?.classList.add('hidden');
    const newSessBtn = document.getElementById('new-session-btn');
    if (newSessBtn) newSessBtn.style.display = 'none';
    if (window.history?.replaceState) window.history.replaceState(null, '', '/');
    setSection('hero');
  }
  if (nextUid && event.detail?.user?.email) {
    toast('success', 'Signed in', `Welcome, ${event.detail.user.email}`);
  }
});

// ─── Upload Zone ──────────────────────────────────────────────────────────────
let _selectedFile = null;

function initUploadZone() {
  const zone = document.getElementById('upload-zone');
  const fileInput = document.getElementById('file-input');
  const removeBtn = document.getElementById('remove-file-btn');
  if (!zone || !fileInput) return;

  zone.addEventListener('click', (e) => {
    // Don't open file dialog if the remove button was clicked
    if (removeBtn && removeBtn.contains(e.target)) return;
    if (_requiresSignInForUpload()) {
      _promptSignInForCustomUpload();
      return;
    }
    fileInput.click();
  });
  zone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      if (removeBtn && removeBtn.contains(e.target)) return;
      e.preventDefault();
      if (_requiresSignInForUpload()) {
        _promptSignInForCustomUpload();
        return;
      }
      fileInput.click();
    }
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      const schemaOverlay = document.getElementById('schema-preview-overlay');
      if (schemaOverlay && !schemaOverlay.classList.contains('hidden')) {
        dismissSchemaPreview();
      }
    }
  });
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    if (_requiresSignInForUpload()) {
      _promptSignInForCustomUpload();
      return;
    }
    if (e.dataTransfer.files.length) _previewFile(e.dataTransfer.files[0], false);
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files.length) _previewFile(fileInput.files[0], false);
    fileInput.value = '';
  });

  // Remove file button
  if (removeBtn) {
    removeBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      _clearPreview();
    });
  }
}

function _previewFile(file, isDemo = false) {
  if (!file) return;
  if (!isDemo && _requiresSignInForUpload()) {
    _promptSignInForCustomUpload();
    return;
  }
  _isDemoSelection = Boolean(isDemo);
  const ext = file.name.split('.').pop().toLowerCase();
  if (!ALLOWED_EXTS.includes(ext)) {
    toast('error', 'Unsupported format', `Allowed: ${ALLOWED_EXTS.join(', ')}`);
    return;
  }
  if (file.size > MAX_SIZE_MB * 1024 * 1024) {
    toast('error', 'File too large', `Maximum size is ${MAX_SIZE_MB}MB`);
    return;
  }

  _selectedFile = file;

  // Show preview chip, fade upload prompt
  const preview = document.getElementById('file-preview');
  const title = document.getElementById('upload-title');
  const sub = document.getElementById('upload-sub');
  const icon = document.getElementById('upload-icon');
  const nameEl = document.getElementById('preview-name');
  const sizeEl = document.getElementById('preview-size');

  if (nameEl) nameEl.textContent = file.name;
  if (sizeEl) {
    const mb = (file.size / 1024 / 1024).toFixed(2);
    sizeEl.textContent = mb >= 1 ? `${mb} MB` : `${Math.round(file.size / 1024)} KB`;
  }
  if (preview) preview.classList.remove('hidden');
  if (title) title.style.opacity = '0.4';
  if (sub) sub.style.opacity = '0.4';
  if (icon) icon.style.opacity = '0.4';

  // Show schema preview modal (PapaParse parses first 100 rows client-side)
  _showSchemaPreview(file);
}

// ─── Schema Preview Modal ──────────────────────────────────────────────────────
function _renderPreviewTable(body, fields, rowsData, labelNote = '') {
  const escapeFn = window.escapeHtml || (v => String(v ?? ''));
  const totalRows = rowsData.length;
  const typeInfo = fields.map(col => {
    const vals = rowsData.map(r => r[col]).filter(v => v !== '' && v !== null && v !== undefined);
    const missing = totalRows - vals.length;
    const missingPct = totalRows ? Math.round(missing / totalRows * 100) : 0;
    const isNum = vals.length > 0 && vals.every(v => typeof v === 'number' || !isNaN(Number(v)));
    const isDate = !isNum && vals.length > 0 && vals.slice(0, 5).every(v => !isNaN(Date.parse(v)));
    const type = isNum ? 'number' : isDate ? 'date' : 'text';
    const sample = vals.length ? String(vals[0]).slice(0, 40) : '—';
    return { col, type, sample, missing, missingPct };
  });

  const typeIcon = t => ({ number: '🔢', date: '📅', text: '📝' }[t] || '📝');
  const typeColor = t => ({ number: 'var(--clr-sky)', date: 'var(--clr-mint)', text: 'var(--clr-text-muted)' }[t] || 'var(--clr-text-muted)');

  const rows = typeInfo.map(({ col, type, sample, missing, missingPct }) => {
    const safeCol = escapeFn(col);
    const safeSample = escapeFn(sample);
    return `
    <tr>
      <td style="font-family:monospace;font-size:0.82rem;max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${safeCol}">${safeCol}</td>
      <td style="color:${typeColor(type)};font-size:0.8rem;white-space:nowrap;">${typeIcon(type)} ${type}</td>
      <td style="font-size:0.8rem;color:var(--clr-text-muted);max-width:140px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${safeSample}">${safeSample}</td>
      <td style="font-size:0.8rem;text-align:center;color:${missingPct > 30 ? 'var(--clr-peach)' : 'var(--clr-text-muted)'};">${missing > 0 ? missingPct + '%' : '—'}</td>
    </tr>`;
  }).join('');

  body.innerHTML = `
    <div style="padding:12px 20px 0;">
      <p style="font-size:0.82rem;color:var(--clr-text-muted);margin:0 0 10px;">
        Previewing first <strong>${totalRows}</strong> rows · <strong>${fields.length}</strong> columns
        ${labelNote ? `· ${escapeFn(labelNote)}` : '(full dataset sent for analysis)'}
      </p>
      <div style="overflow-x:auto;">
        <table style="width:100%;border-collapse:collapse;font-size:0.82rem;">
          <thead>
            <tr style="border-bottom:1px solid var(--clr-border);">
              <th style="text-align:left;padding:8px 10px;color:var(--clr-text-muted);font-weight:600;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.04em;">Column</th>
              <th style="text-align:left;padding:8px 10px;color:var(--clr-text-muted);font-weight:600;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.04em;">Type</th>
              <th style="text-align:left;padding:8px 10px;color:var(--clr-text-muted);font-weight:600;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.04em;">Sample</th>
              <th style="text-align:center;padding:8px 10px;color:var(--clr-text-muted);font-weight:600;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.04em;">Missing</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>`;
}

function _showSchemaPreview(file) {
  const ext = file.name.split('.').pop().toLowerCase();
  const overlay = document.getElementById('schema-preview-overlay');
  const body = document.getElementById('schema-preview-body');
  const fileInfo = document.getElementById('schema-file-info');
  if (!overlay || !body) { handleFile(file); return; }

  if (fileInfo) {
    const mb = (file.size / 1024 / 1024).toFixed(2);
    fileInfo.textContent = `${file.name} · ${mb >= 1 ? mb + ' MB' : Math.round(file.size / 1024) + ' KB'} · ${ext.toUpperCase()}`;
  }
  body.innerHTML = '<p style="color:var(--clr-text-muted);padding:16px;">Parsing dataset…</p>';
  overlay.classList.remove('hidden');
  overlay.classList.add('open');
  overlay.setAttribute('aria-hidden', 'false');

  if (ext === 'parquet') {
    body.innerHTML = `
      <div style="padding:18px 20px;">
        <p style="font-size:0.88rem;color:var(--clr-text);margin:0 0 8px;">Apache Parquet binary dataset ready.</p>
        <p style="font-size:0.82rem;color:var(--clr-text-muted);margin:0;">Schema, column types, and statistics will be extracted server-side by Polars upon starting analysis.</p>
      </div>`;
    return;
  }

  if (ext === 'xlsx') {
    _loadXlsxPreview(file, body);
    return;
  }

  if (ext === 'json') {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result || '').trim();
        let parsed = null;
        if (text.startsWith('[')) {
          parsed = JSON.parse(text);
        } else {
          parsed = text.split(/\r?\n/).filter(Boolean).slice(0, 100).map(l => JSON.parse(l));
        }
        const rows = Array.isArray(parsed) ? parsed.slice(0, 100) : [];
        const fields = rows.length ? Object.keys(rows[0]) : [];
        if (!fields.length) {
          body.innerHTML = '<p style="color:var(--clr-error);padding:16px;">Could not find records in JSON array or NDJSON lines.</p>';
          return;
        }
        _renderPreviewTable(body, fields, rows);
      } catch (err) {
        const escapeFn = window.escapeHtml || (v => String(v ?? ''));
        body.innerHTML = `<p style="color:var(--clr-error);padding:16px;">JSON preview error: ${escapeFn(err.message)}</p>`;
      }
    };
    reader.readAsText(file.slice(0, 512 * 1024));
    return;
  }

  if (typeof Papa === 'undefined') {
    handleFile(file);
    return;
  }

  Papa.parse(file, {
    header: true,
    preview: 100,
    skipEmptyLines: true,
    complete(results) {
      if (!results.data || !results.data.length) {
        body.innerHTML = '<p style="color:var(--clr-error);padding:16px;">Could not parse delimited file. Check the file format.</p>';
        return;
      }
      const fields = results.meta.fields || [];
      _renderPreviewTable(body, fields, results.data);
    },
    error(err) {
      const escapeFn = window.escapeHtml || (v => String(v ?? ''));
      body.innerHTML = `<p style="color:var(--clr-error);padding:16px;">Parse error: ${escapeFn(err.message)}</p>`;
    },
  });
}

let _selectedSheet = null;

async function _loadXlsxPreview(file, body, requestedSheet = null) {
  const escapeFn = window.escapeHtml || (v => String(v ?? ''));
  const form = new FormData();
  form.append('file', file);
  if (requestedSheet) form.append('sheet_name', requestedSheet);

  try {
    const res = await (window.AuthModule
      ? AuthModule.authenticatedFetch('/preview/xlsx', { method: 'POST', body: form })
      : fetch('/preview/xlsx', { method: 'POST', body: form }));
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);

    const sheets = data.sheets || [];
    _selectedSheet = data.selected_sheet || sheets[0] || null;

    const sheetBar = sheets.length > 1
      ? `<div style="padding:12px 20px 0;display:flex;align-items:center;gap:10px;">
           <label for="xlsx-sheet-select" style="font-size:0.82rem;color:var(--clr-text-muted);font-weight:600;">Worksheet:</label>
           <select id="xlsx-sheet-select" class="lang-select">
             ${sheets.map(s => `<option value="${escapeFn(s)}" ${s === _selectedSheet ? 'selected' : ''}>${escapeFn(s)}</option>`).join('')}
           </select>
         </div>`
      : '';

    const tableHolder = document.createElement('div');
    _renderPreviewTable(tableHolder, data.columns || [], data.rows || [], _selectedSheet ? `Sheet: ${_selectedSheet}` : '');
    body.innerHTML = sheetBar;
    body.appendChild(tableHolder);

    const sel = body.querySelector('#xlsx-sheet-select');
    if (sel) {
      sel.addEventListener('change', () => _loadXlsxPreview(file, body, sel.value));
    }
  } catch (err) {
    _selectedSheet = null;
    body.innerHTML = `<p style="color:var(--clr-error);padding:16px;">XLSX preview error: ${escapeFn(err.message)}</p>`;
  }
}

function dismissSchemaPreview() {
  _selectedSheet = null;
  _isDemoSelection = false;
  const overlay = document.getElementById('schema-preview-overlay');
  if (overlay) {
    overlay.classList.add('hidden');
    overlay.classList.remove('open');
    overlay.setAttribute('aria-hidden', 'true');
  }
  _clearPreview();
}

function confirmSchemaAndSubmit() {
  const chosenSheet = _selectedSheet;
  const isDemo = _isDemoSelection;
  const overlay = document.getElementById('schema-preview-overlay');
  if (overlay) {
    overlay.classList.add('hidden');
    overlay.classList.remove('open');
    overlay.setAttribute('aria-hidden', 'true');
  }
  if (isDemo) {
    handleFile(_selectedFile, null, true);
  } else if (_selectedFile) {
    handleFile(_selectedFile, chosenSheet, false);
  }
  _selectedSheet = null;
  _isDemoSelection = false;
}

function _clearPreview() {
  _selectedFile = null;
  _selectedSheet = null;
  _isDemoSelection = false;
  const preview = document.getElementById('file-preview');
  const title = document.getElementById('upload-title');
  const sub = document.getElementById('upload-sub');
  const icon = document.getElementById('upload-icon');
  if (preview) preview.classList.add('hidden');
  if (title) title.style.opacity = '';
  if (sub) sub.style.opacity = '';
  if (icon) icon.style.opacity = '';
}

const ALLOWED_EXTS = ['csv', 'tsv', 'json', 'parquet', 'xlsx'];
const MAX_SIZE_MB = 50;

function loadSampleDataset() {
  const sampleCsv = [
    'order_date,region,plan_tier,seats,mrr_usd,churn_risk,support_tickets',
    '2026-01-05,North America,Pro,12,480,0.12,1',
    '2026-01-08,Europe,Starter,3,87,0.34,2',
    '2026-01-12,Asia Pacific,Enterprise,45,2250,0.08,0',
    '2026-01-15,North America,Pro,18,720,0.15,1',
    '2026-01-19,Latin America,Starter,4,116,0.41,3',
    '2026-01-22,Europe,Enterprise,60,3000,0.06,1',
    '2026-01-26,North America,Pro,15,,0.18,2',
    '2026-02-02,Asia Pacific,Pro,22,880,0.11,1',
    '2026-02-05,Europe,Starter,2,58,0.52,4',
    '2026-02-09,North America,Enterprise,85,4250,0.04,0',
    '2026-02-14,Middle East,Pro,14,560,0.20,2',
    '2026-02-18,Europe,Pro,19,760,0.14,1',
    '2026-02-21,North America,Starter,5,145,0.29,2',
    '2026-02-25,Asia Pacific,Enterprise,50,2500,0.07,1',
    '2026-03-01,Latin America,Pro,11,440,,3',
    '2026-03-05,North America,Enterprise,240,18500,0.79,14',
    '2026-03-09,Europe,Pro,16,640,0.13,1',
    '2026-03-14,Asia Pacific,Starter,3,87,0.38,2',
    '2026-03-18,North America,Pro,21,840,0.10,0',
    '2026-03-22,Europe,Enterprise,55,2750,0.05,1',
    '2026-03-27,Middle East,Starter,4,116,0.31,2',
    '2026-04-02,North America,Pro,17,680,0.16,1',
    '2026-04-06,Asia Pacific,Pro,25,1000,0.09,1',
    '2026-04-10,Europe,Starter,2,58,0.47,3',
    '2026-04-15,North America,Enterprise,70,3500,0.05,0',
  ].join('\n');
  const file = new File([sampleCsv], 'sample_saas_orders.csv', { type: 'text/csv' });
  _previewFile(file, true);
}

async function handleFile(file, sheetName = null, isDemo = false) {
  const enableCleaning = document.getElementById('clean-toggle')?.checked || false;

  setSection('progress');
  resetProgress();

  try {
    let res;
    if (isDemo) {
      res = await (window.AuthModule
        ? AuthModule.authenticatedFetch('/submit/demo', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enable_cleaning: enableCleaning }),
          })
        : fetch('/submit/demo', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enable_cleaning: enableCleaning }),
          }));
    } else {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('enable_cleaning', String(enableCleaning));
      if (sheetName) formData.append('sheet_name', sheetName);
      res = await (window.AuthModule
        ? AuthModule.authenticatedFetch('/submit', { method: 'POST', body: formData })
        : fetch('/submit', { method: 'POST', body: formData }));
    }
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || 'Upload failed');

    currentJobId = data.job_id;
    window.currentJobId = currentJobId;
    if (enableCleaning) {
      toast('info', '✨ Auto-cleaning enabled', 'Data will be cleaned before analysis...');
    } else {
      toast('info', 'Analysis started', isDemo ? 'Running demo CSV analysis...' : 'Your file is being processed...');
    }
    startPolling(currentJobId);
  } catch (err) {
    toast('error', 'Upload failed', err.message);
    setSection('hero');
    _clearPreview();
  }
}

// ─── Job Polling ──────────────────────────────────────────────────────────────
let _pollFailures = 0;
let _pendingPolls = 0;
function startPolling(jobId) {
  clearInterval(pollInterval);
  _pollFailures = 0;
  _pendingPolls = 0;
  setTimeout(() => pollStatus(jobId), 300);
  pollInterval = setInterval(() => pollStatus(jobId), 1200);
}

const STAGES = [
  { threshold: 20 }, { threshold: 45 }, { threshold: 65 },
  { threshold: 80 }, { threshold: 95 }, { threshold: 100 },
];

async function pollStatus(jobId) {
  try {
    const res = await (window.AuthModule ? AuthModule.authenticatedFetch(`/status/${jobId}`) : fetch(`/status/${jobId}`));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const job = await res.json();
    if (_pollFailures >= 3) {
      toast('info', 'Connection restored', 'Resuming progress updates.');
    }
    _pollFailures = 0;
    updateProgress(job.progress || 0, job.progress_label || '');
    if (job.status === 'pending' && (job.progress || 0) === 0) {
      _pendingPolls += 1;
      if (_pendingPolls === 20) {
        toast('warning', 'Still queued…', 'No background worker picked up this job yet.');
      }
    } else {
      _pendingPolls = 0;
    }
    if (job.status === 'done') {
      clearInterval(pollInterval);
      await fetchAndShowResult(jobId);
    } else if (job.status === 'error') {
      clearInterval(pollInterval);
      toast('error', 'Analysis failed', job.error_msg || 'Unknown error');
      setSection('hero');
    } else if (job.status === 'cancelled') {
      clearInterval(pollInterval);
      toast('info', 'Analysis cancelled');
      setSection('hero');
    }
  } catch {
    _pollFailures += 1;
    if (_pollFailures === 3) {
      toast('warning', 'Connection unstable', 'Retrying status checks automatically…');
    } else if (_pollFailures >= 15) {
      clearInterval(pollInterval);
      toast('error', 'Lost connection', 'Could not reach server. Please check your network and retry.');
      setSection('hero');
    }
  }
}

// ─── Cancel Current Job ───────────────────────────────────────────────────────
async function cancelCurrentJob() {
  if (!currentJobId) return;
  clearInterval(pollInterval);
  const btn = document.getElementById('cancel-job-btn');
  const originalHtml = btn ? btn.innerHTML : '';
  if (btn) { btn.disabled = true; btn.textContent = 'Cancelling…'; }
  try {
    const res = await (window.AuthModule
      ? AuthModule.authenticatedFetch(`/job/${currentJobId}`, { method: 'DELETE' })
      : fetch(`/job/${currentJobId}`, { method: 'DELETE' }));
    const data = await res.json().catch(() => ({}));
    if (res.ok) {
      toast('info', 'Analysis cancelled');
    } else {
      toast('warning', 'Could not cancel', data.error || 'Try again.');
    }
  } catch {
    toast('warning', 'Could not cancel', 'Network error');
  }
  currentJobId = null;
  window.currentJobId = null;
  if (window.history?.replaceState) window.history.replaceState(null, '', '/');
  setSection('hero');
  if (btn) {
    btn.disabled = false;
    if (originalHtml) btn.innerHTML = originalHtml;
  }
}

function updateProgress(pct, label) {
  const bar = document.getElementById('progress-bar');
  const barWrap = document.getElementById('progress-bar-wrap');
  const labelEl = document.getElementById('progress-label');
  const pctEl = document.getElementById('progress-pct');
  if (bar) bar.style.width = `${pct}%`;
  if (barWrap) barWrap.setAttribute('aria-valuenow', String(pct));
  if (labelEl && label) labelEl.textContent = label;
  if (pctEl) pctEl.textContent = `${pct}%`;

  STAGES.forEach((stage, i) => {
    const dot = document.getElementById(`stage-${i}`);
    if (!dot) return;
    const parent = dot.closest('.stage');
    if (pct >= stage.threshold) {
      parent.classList.remove('active');
      parent.classList.add('done');
    } else if (pct >= (STAGES[i - 1]?.threshold || 0)) {
      parent.classList.add('active');
      parent.classList.remove('done');
    }
  });
}

function resetProgress() {
  const bar = document.getElementById('progress-bar');
  const barWrap = document.getElementById('progress-bar-wrap');
  if (bar) bar.style.width = '0%';
  if (barWrap) barWrap.setAttribute('aria-valuenow', '0');
  const labelEl = document.getElementById('progress-label');
  if (labelEl) labelEl.textContent = 'Starting analysis...';
  const pctEl = document.getElementById('progress-pct');
  if (pctEl) pctEl.textContent = '0%';
  document.querySelectorAll('.stage').forEach(s => s.classList.remove('active', 'done'));
  document.querySelector('.stage')?.classList.add('active');
}

// ─── Fetch & Show Results ─────────────────────────────────────────────────────
async function fetchAndShowResult(jobId) {
  try {
    const res = await (window.AuthModule ? AuthModule.authenticatedFetch(`/result/${jobId}`) : fetch(`/result/${jobId}`));
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || 'Failed to load results');

    currentResults = data;
    currentShareToken = data.share_token;
    currentJobId = jobId;
    window.currentJobId = jobId; // expose for ChartsModule

    try { sessionStorage.setItem('autolysis_result', JSON.stringify(data)); } catch {}

    _applyResults(data);
    toast('success', 'Analysis complete!', `${data.filename} has been analyzed.`);
  } catch (err) {
    toast('error', 'Failed to load results', err.message);
    if (window.history?.replaceState) window.history.replaceState(null, '', '/');
    setSection('hero');
  }
}

function _applyResults(data) {
  // Init chat
  if (window.ChatModule) window.ChatModule.init(data.job_id || currentJobId, data.filename || '');
  // Init charts with job_id
  if (window.ChartsModule) window.ChartsModule.setJobId(data.job_id || currentJobId);
  showResults(data);
}

// ─── Render Results ───────────────────────────────────────────────────────────
function showResults(data) {
  setSection('results');

  const filenameEl = document.getElementById('result-filename');
  if (filenameEl) filenameEl.textContent = data.filename || 'Analysis Report';

  const metaEl = document.getElementById('result-meta');
  if (metaEl && data.created_at) {
    const formatted = window.I18N
      ? I18N.formatDateTime(data.created_at)
      : new Date(data.created_at).toLocaleString();
    metaEl.textContent = `Analyzed on ${formatted}`;
  }

  const activeId = data.job_id || currentJobId;
  if (activeId && window.history?.replaceState) {
    window.history.replaceState(null, '', `/?job=${encodeURIComponent(activeId)}`);
  }

  const shareUrl = data.share_token
    ? `${window.location.origin}/report/${data.share_token}`
    : (activeId ? `${window.location.origin}/?job=${encodeURIComponent(activeId)}` : window.location.href);

  const shareInput = document.getElementById('share-url-input');
  if (shareInput) shareInput.value = shareUrl;

  const openShareLink = document.getElementById('open-share-link');
  if (openShareLink) {
    openShareLink.href = shareUrl;
    openShareLink.classList.toggle('hidden', !data.share_token);
  }

  const shareBar = document.querySelector('.share-bar');
  if (shareBar) shareBar.classList.remove('hidden');

  // Cleaning summary banner & direct CSV export button
  const cleanBanner = document.getElementById('cleaning-summary-banner');
  const cleanBtn = document.getElementById('download-cleaned-btn');
  if (cleanBanner) {
    const cr = data.cleaning_report;
    if (cr && (cr.actions?.length || cr.rows_before !== undefined)) {
      const escapeFn = window.escapeHtml || (v => String(v ?? ''));
      const actionsHtml = (cr.actions || []).length
        ? `<ul style="margin:6px 0 0 18px;font-size:0.8rem;color:var(--clr-text-muted);">${cr.actions.map(a => `<li>${escapeFn(a)}</li>`).join('')}</ul>`
        : '<p style="margin:4px 0 0;font-size:0.8rem;color:var(--clr-text-muted);">No missing values, near-empty columns, or duplicate rows required changes.</p>';
      cleanBanner.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
          <div>
            <strong style="color:var(--clr-mint);font-size:0.88rem;">✨ Auto-Cleaning Summary</strong>
            <span style="margin-left:10px;font-size:0.8rem;color:var(--clr-text-muted);">
              Rows: ${(cr.rows_before ?? '?').toLocaleString()} → ${(cr.rows_after ?? '?').toLocaleString()}
              · Cols: ${cr.cols_before ?? '?'} → ${cr.cols_after ?? '?'}
            </span>
          </div>
        </div>
        ${actionsHtml}`;
      cleanBanner.classList.remove('hidden');
    } else {
      cleanBanner.classList.add('hidden');
      cleanBanner.innerHTML = '';
    }
  }
  if (cleanBtn) {
    cleanBtn.classList.toggle('hidden', !data.has_cleaned_csv);
  }

  // Markdown report
  const reportEl = document.getElementById('tab-report-content');
  if (reportEl && data.readme) {
    reportEl.innerHTML = window.safeMarkdown ? safeMarkdown(data.readme) : escapeHtml(data.readme);
  }

  // Charts
  if (window.ChartsModule && data.charts) {
    window.ChartsModule.renderAll(data.charts);
  }

  // Stats table
  if (data.column_info) renderStatsTable(data.column_info);

  // Anomaly section
  if (data.anomaly_data) renderAnomalySection(data.anomaly_data);

  // Show chat FAB
  document.getElementById('chat-fab')?.classList.remove('hidden');

  // Show "New Session" button
  document.getElementById('new-session-btn')?.style &&
    (document.getElementById('new-session-btn').style.display = 'flex');

  document.getElementById('results-section')?.classList.add('animate-fade-up');
}

// ─── Stats Table ──────────────────────────────────────────────────────────────
function renderStatsTable(columnInfo) {
  const container = document.getElementById('stats-table-body');
  if (!container) return;
  container.innerHTML = '';

  const entries = Object.entries(columnInfo);
  if (entries.length === 0) {
    container.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--clr-text-muted);padding:20px">No column data available.</td></tr>';
    return;
  }

  entries.forEach(([col, info]) => {
    const tr = document.createElement('tr');

    // Stat summary — safely format, never show raw NaN
    let numInfo;
    if (info.is_numeric) {
      const mu = fmt(info.mean ?? null);
      const sigma = fmt(info.std ?? null);
      numInfo = `<span style="color:var(--clr-text-muted)">μ=${mu}</span>&nbsp;<span style="color:var(--clr-text-dim)">σ=${sigma}</span>`;
    } else if (info.top_values && Object.keys(info.top_values).length > 0) {
      numInfo = Object.keys(info.top_values).slice(0, 3)
        .map(v => `<code style="font-size:0.72rem;padding:1px 4px;background:rgba(73,101,128,0.2);border-radius:3px;white-space:nowrap">${escapeHtml(String(v).substring(0, 20))}</code>`)
        .join(' ');
    } else {
      numInfo = '<span style="color:var(--clr-text-dim)">categorical</span>';
    }

    // Missing cell
    const missingCell = (info.n_missing || 0) > 0
      ? `<span style="color:var(--clr-warning)">${info.n_missing} <span style="font-size:0.7rem">(${info.pct_missing ?? 0}%)</span></span>`
      : '<span style="color:var(--clr-mint);font-size:0.8rem">✓ None</span>';

    // dtype badge — truncate long names
    const dtypeShort = (info.dtype || 'unknown').replace('datetime64[ns]', 'datetime').replace('object', 'text').replace('float64', 'float').replace('int64', 'int').replace('int32', 'int');
    const badgeClass = info.is_numeric ? 'badge-sky' : info.is_datetime ? 'badge-mint' : 'badge-slate';

    tr.innerHTML = `
      <td style="max-width:160px">
        <div class="col-name-cell" data-col="${escapeHtml(col)}" title="Click for AI deep-dive: ${escapeHtml(col)}">
          <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:130px;display:inline-block;vertical-align:middle">${escapeHtml(col)}</span>
        </div>
      </td>
      <td style="white-space:nowrap"><span class="badge ${badgeClass}" style="font-size:0.65rem">${escapeHtml(dtypeShort)}</span></td>
      <td style="text-align:right;white-space:nowrap">${(info.n_unique || 0).toLocaleString()}</td>
      <td style="white-space:nowrap">${missingCell}</td>
      <td style="font-size:0.78rem;max-width:200px;overflow:hidden">${numInfo}</td>
    `;
    container.appendChild(tr);
  });

  // Attach click handlers via delegation
  container.querySelectorAll('.col-name-cell').forEach(el => {
    el.addEventListener('click', () => {
      const col = el.dataset.col;
      if (col && window.ChartsModule) window.ChartsModule.openColumnModal(col);
    });
  });
}

// ─── Anomaly Section ──────────────────────────────────────────────────────────
function renderAnomalySection(anomalyData) {
  const container = document.getElementById('anomaly-summary');
  if (!container) return;

  if (anomalyData.error) {
    container.innerHTML = `<p class="text-muted">${escapeHtml(anomalyData.error)}</p>`;
    return;
  }

  const count = anomalyData.anomaly_count || 0;
  const pct = anomalyData.anomaly_pct || 0;
  const contam = anomalyData.contamination_used || '—';

  container.innerHTML = `
    <div style="display:flex; gap:20px; flex-wrap:wrap; margin-bottom:24px;">
      <div class="card card-pad" style="flex:1; min-width:160px; text-align:center;">
        <div style="font-size:2.2rem; font-weight:800; color:var(--clr-error)">${count.toLocaleString()}</div>
        <div class="text-muted text-sm mt-sm">Anomalies Detected</div>
      </div>
      <div class="card card-pad" style="flex:1; min-width:160px; text-align:center;">
        <div style="font-size:2.2rem; font-weight:800; color:var(--clr-peach)">${pct}%</div>
        <div class="text-muted text-sm mt-sm">of Dataset</div>
      </div>
      <div class="card card-pad" style="flex:1; min-width:160px; text-align:center;">
        <div style="font-size:1.3rem; font-weight:700; color:var(--clr-sky); font-family:var(--font-mono)">${contam}</div>
        <div class="text-muted text-sm mt-sm">Contamination Rate</div>
      </div>
    </div>
    <p class="text-muted text-sm">
      <strong style="color:var(--clr-peach)">Isolation Forest</strong> model detected rows that deviate
      significantly from the normal data distribution. These rows appear highlighted in the
      <strong>Anomaly Detection</strong> chart in the Charts tab.
    </p>
  `;
}

// ─── Tab Management ───────────────────────────────────────────────────────────
function initTabs() {
  document.querySelectorAll('[data-tab]').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });
}

function switchTab(tabId) {
  document.querySelectorAll('[data-tab]').forEach(b => {
    const isActive = b.dataset.tab === tabId;
    b.classList.toggle('active', isActive);
    b.setAttribute('aria-selected', String(isActive));
  });
  document.querySelectorAll('[data-panel]').forEach(p => p.classList.toggle('active', p.dataset.panel === tabId));
}

// ─── Section Management ───────────────────────────────────────────────────────
function setSection(name) {
  ['hero', 'progress', 'results'].forEach(s => {
    const el = document.getElementById(`${s}-section`);
    if (el) el.classList.toggle('hidden', s !== name);
  });
}

// ─── New Session ──────────────────────────────────────────────────────────────
function startNewSession() {
  if (!confirm('Clear current analysis and start fresh?')) return;
  sessionStorage.removeItem('autolysis_result');
  currentJobId = null;
  window.currentJobId = null;
  currentShareToken = null;
  currentResults = null;
  clearInterval(pollInterval);
  document.getElementById('chat-fab')?.classList.add('hidden');
  document.getElementById('new-session-btn') &&
    (document.getElementById('new-session-btn').style.display = 'none');
  if (window.ChatModule) window.ChatModule.reset();
  if (window.history?.replaceState) window.history.replaceState(null, '', '/');
  setSection('hero');
}

// ─── Share Link ────────────────────────────────────────────────────────────────
function copyShareLink() {
  const input = document.getElementById('share-url-input');
  if (!input || !input.value) return toast('warning', 'No share link yet', 'Run analysis first.');
  const copied = () => toast('success', 'Link copied!', 'Share it with your team.');
  if (navigator.clipboard?.writeText) {
    navigator.clipboard.writeText(input.value).then(copied).catch(() => toast('error', 'Copy failed', 'Select and copy the link manually.'));
    return;
  }
  input.focus();
  input.select();
  try {
    if (document.execCommand('copy')) copied();
    else throw new Error('copy unsupported');
  } catch {
    toast('error', 'Copy failed', 'Select and copy the link manually.');
  }
}

async function shareReport() {
  const input = document.getElementById('share-url-input');
  const url = (input && input.value) || window.location.href;
  if (!url) return toast('warning', 'No share link yet', 'Run analysis first.');
  if (navigator.share) {
    try {
      await navigator.share({
        title: `${currentResults?.filename || 'Autolysis'} Report`,
        text: 'Interactive data analysis report generated by Autolysis.',
        url,
      });
      return;
    } catch (err) {
      if (err && err.name === 'AbortError') return;
    }
  }
  copyShareLink();
}

// ─── PDF Download — Inline-styled clone (reliable on dark-theme apps) ────────
let _pdfBusy = false;

function _applyPdfStyles(wrapper) {
  // Must set every element's styles explicitly — html2canvas ignores !important CSS
  const s = (el, css) => Object.assign(el.style, css);
  const base = { color: '#1a1a1a', background: 'transparent', webkitTextFillColor: '#1a1a1a' };

  wrapper.querySelectorAll('h1').forEach(el => s(el, { ...base, fontSize: '22px', fontWeight: '800', marginBottom: '14px', marginTop: '0', lineHeight: '1.2' }));
  wrapper.querySelectorAll('h2').forEach(el => s(el, { ...base, fontSize: '16px', fontWeight: '700', marginTop: '26px', marginBottom: '10px', borderBottom: '2px solid #d0d8e0', paddingBottom: '6px', color: '#1a3550' }));
  wrapper.querySelectorAll('h3').forEach(el => s(el, { ...base, fontSize: '13px', fontWeight: '600', marginTop: '16px', marginBottom: '6px', color: '#2a4560' }));
  wrapper.querySelectorAll('p').forEach(el => s(el, { ...base, fontSize: '13px', lineHeight: '1.7', marginBottom: '10px' }));
  wrapper.querySelectorAll('strong').forEach(el => s(el, { color: '#0a1a2a', fontWeight: '700', background: 'transparent', webkitTextFillColor: '#0a1a2a' }));
  wrapper.querySelectorAll('em').forEach(el => s(el, { color: '#2a4060', fontStyle: 'italic', background: 'transparent', webkitTextFillColor: '#2a4060' }));
  wrapper.querySelectorAll('a').forEach(el => s(el, { color: '#1a6aa0', background: 'transparent', webkitTextFillColor: '#1a6aa0' }));
  wrapper.querySelectorAll('code').forEach(el => s(el, { background: '#f0f4f8', color: '#2a3a4a', fontFamily: 'Courier New, monospace', fontSize: '11px', padding: '1px 5px', borderRadius: '3px', webkitTextFillColor: '#2a3a4a' }));
  wrapper.querySelectorAll('pre').forEach(el => s(el, { background: '#f0f4f8', padding: '12px 16px', borderRadius: '6px', overflow: 'auto', marginBottom: '12px' }));
  wrapper.querySelectorAll('hr').forEach(el => s(el, { border: 'none', borderTop: '1px solid #d0d8e0', margin: '20px 0' }));
  wrapper.querySelectorAll('ul, ol').forEach(el => s(el, { ...base, fontSize: '13px', paddingLeft: '22px', marginBottom: '10px' }));
  wrapper.querySelectorAll('li').forEach(el => s(el, { ...base, fontSize: '13px', marginBottom: '4px', lineHeight: '1.6' }));
  wrapper.querySelectorAll('blockquote').forEach(el => s(el, { borderLeft: '3px solid #d0d8e0', paddingLeft: '16px', color: '#3a5060', margin: '12px 0', background: 'transparent' }));
  wrapper.querySelectorAll('table').forEach(el => s(el, { width: '100%', borderCollapse: 'collapse', marginBottom: '16px', fontSize: '12px' }));
  wrapper.querySelectorAll('th').forEach(el => s(el, { background: '#edf2f7', color: '#1a3550', fontWeight: '600', padding: '8px 12px', border: '1px solid #c8d5e0', textAlign: 'left', webkitTextFillColor: '#1a3550' }));
  wrapper.querySelectorAll('td').forEach(el => s(el, { ...base, fontSize: '12px', padding: '7px 12px', border: '1px solid #c8d5e0' }));
  wrapper.querySelectorAll('tr:nth-child(even) td').forEach(el => s(el, { background: '#f8fafc' }));
}

async function downloadPDF() {
  if (_pdfBusy) return;
  if (!currentJobId) {
    return toast('warning', 'No report yet', 'Run analysis first.');
  }

  const btn = document.getElementById('download-pdf-btn');
  _pdfBusy = true;
  if (btn) { btn.disabled = true; btn.textContent = 'Generating PDF…'; }

  try {
    // Server-side PDF generation — professional multi-page branded report
    const res = await (window.AuthModule ? AuthModule.authenticatedFetch(`/export/pdf/${currentJobId}`) : fetch(`/export/pdf/${currentJobId}`));
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: 'PDF generation failed' }));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    const blob = await res.blob();
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    const filename = (currentResults?.filename || 'report').replace(/\.[^/.]+$/, '');
    a.href         = url;
    a.download     = `autolysis_${filename}.pdf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    toast('success', 'PDF downloaded!', 'Professional report saved.');
  } catch (err) {
    console.error('PDF download error:', err);
    toast('error', 'PDF generation failed', err.message);
  } finally {
    _pdfBusy = false;
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg> Download PDF`;
    }
  }
}


async function downloadCleanedCSV() {
  if (!currentJobId) {
    return toast('warning', 'No dataset yet', 'Run analysis with Auto-clean enabled first.');
  }
  const btn = document.getElementById('download-cleaned-btn');
  if (btn) btn.disabled = true;
  try {
    const res = await (window.AuthModule
      ? AuthModule.authenticatedFetch(`/export/cleaned/${currentJobId}`)
      : fetch(`/export/cleaned/${currentJobId}`));
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: 'Cleaned CSV unavailable' }));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const filename = (currentResults?.filename || 'dataset').replace(/\.[^/.]+$/, '');
    a.href = url;
    a.download = `${filename}_cleaned.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    toast('success', 'Cleaned CSV downloaded!');
  } catch (err) {
    toast('error', 'Export failed', err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

// ─── Helpers ──────────────────────────────────────────────────────────────────
function fmt(val) {
  // Guard: null, undefined, and JavaScript NaN all display as dash
  if (val === null || val === undefined) return '\u2014';
  if (typeof val === 'number') {
    if (Number.isNaN(val) || !Number.isFinite(val)) return '\u2014'; // NaN/Infinity → dash
    return window.I18N
      ? I18N.formatNumber(val, { maximumFractionDigits: 3 })
      : val.toLocaleString(undefined, { maximumFractionDigits: 3 });
  }
  return String(val);
}

// Expose globals
window.startNewSession = startNewSession;
window.copyShareLink = copyShareLink;
window.shareReport = shareReport;
window.downloadPDF = downloadPDF;
window.downloadCleanedCSV = downloadCleanedCSV;
window.loadSampleDataset = loadSampleDataset;
window.switchTab = switchTab;
window.cancelCurrentJob = cancelCurrentJob;
window.dismissSchemaPreview = dismissSchemaPreview;
window.confirmSchemaAndSubmit = confirmSchemaAndSubmit;
