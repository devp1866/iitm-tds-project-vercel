/**
 * static/js/app.js — Autolysis v2
 * Main application logic: un-gated local guest schema preview (P1.M4.T1),
 * AI payload transparency modal (P1.M2.T2), job polling, result rendering,
 * exports, tabs, keyboard focus traps, and resilient error recovery.
 */

// ─── Constants & Helpers ──────────────────────────────────────────────────────
const ALLOWED_EXTS = ['csv', 'tsv', 'json', 'parquet', 'xlsx'];
const MAX_SIZE_MB = 50;
const XLSX_PREVIEW_MAX_MB = 10;
const PAYLOAD_TIMEOUT_MS = 20000;

function _t(key, fallback) {
  if (window.I18N?.t) {
    const val = I18N.t(key);
    if (val && val !== key) return val;
  }
  return fallback;
}

function _esc(val) {
  return window.escapeHtml
    ? window.escapeHtml(val)
    : String(val ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function _authFetch(input, options = {}) {
  return window.AuthModule?.authenticatedFetch
    ? AuthModule.authenticatedFetch(input, options)
    : fetch(input, options);
}

function _formatHttpError(res, body, fallback = 'Request failed') {
  const status = res?.status || 0;
  const serverMsg = body?.error || '';
  const retryAfter = res?.headers?.get?.('Retry-After');
  if (status === 413) {
    return serverMsg || `File is too large. Try splitting or sampling your dataset under ${MAX_SIZE_MB} MB (${XLSX_PREVIEW_MAX_MB} MB max for XLSX preview).`;
  }
  if (status === 429) {
    const wait = retryAfter ? ` Please wait ~${retryAfter}s and try again.` : ' Please wait a moment and retry.';
    return `${serverMsg || 'Too many requests right now.'}${wait}`;
  }
  if (status === 401) {
    return serverMsg || 'Session expired or sign-in required. Please sign in and try again.';
  }
  if (status === 403) {
    return serverMsg || 'Access denied for this dataset or action.';
  }
  if (status === 404) {
    return serverMsg || 'This job may have expired (2-hour TTL) or does not exist.';
  }
  if (status === 202) {
    return serverMsg || 'Analysis is still running. Please try again in a few seconds.';
  }
  if (status === 503) {
    return serverMsg || 'Server is temporarily busy. Please wait a moment and retry.';
  }
  return serverMsg || `${fallback} (HTTP ${status})`;
}

async function _copyString(text) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {}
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

function _getFocusableElements(container) {
  if (!container) return [];
  return Array.from(
    container.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')
  ).filter(el => el.getClientRects().length > 0 && window.getComputedStyle(el).visibility !== 'hidden');
}

// Shared modal focus stack (MED-13): handles Tab trapping, Escape dismissal, and focus restoration.
const _modalStack = []; // [{ overlay, trigger, onClose }]

function _isOverlayVisible(overlay) {
  if (!overlay) return false;
  if (overlay.classList.contains('hidden')) return false;
  if (overlay.style?.display === 'none') return false;
  return overlay.classList.contains('open') || overlay.style?.display === 'flex' || overlay.getClientRects().length > 0;
}

window.ModalFocus = {
  open(overlay, { trigger = null, initialFocus = null, onClose = null } = {}) {
    if (!overlay) return;
    const existingIdx = _modalStack.findIndex(item => item.overlay === overlay);
    if (existingIdx !== -1) _modalStack.splice(existingIdx, 1);
    const savedTrigger = trigger || document.activeElement;
    _modalStack.push({ overlay, trigger: savedTrigger, onClose });
    overlay.setAttribute('aria-hidden', 'false');
    setTimeout(() => {
      const target = initialFocus || _getFocusableElements(overlay)[0];
      if (target && typeof target.focus === 'function') target.focus();
    }, 25);
  },
  close(overlay, { restoreFocus = true } = {}) {
    if (!overlay) return;
    const idx = _modalStack.findIndex(item => item.overlay === overlay);
    const entry = idx !== -1 ? _modalStack.splice(idx, 1)[0] : null;
    overlay.setAttribute('aria-hidden', 'true');
    if (restoreFocus && entry?.trigger && typeof entry.trigger.focus === 'function') {
      try { entry.trigger.focus(); } catch {}
    }
  },
  trapTab(e, overlay) {
    if (e.key !== 'Tab' || !_isOverlayVisible(overlay)) return;
    const focusables = _getFocusableElements(overlay);
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (e.shiftKey && (document.activeElement === first || !overlay.contains(document.activeElement))) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && (document.activeElement === last || !overlay.contains(document.activeElement))) {
      e.preventDefault();
      first.focus();
    }
  },
  top() {
    for (let i = _modalStack.length - 1; i >= 0; i--) {
      if (_isOverlayVisible(_modalStack[i].overlay)) return _modalStack[i];
      _modalStack.splice(i, 1);
    }
    return null;
  },
};

function _trapFocusInOverlay(e, overlay) {
  window.ModalFocus.trapTab(e, overlay);
}

// ─── Toast System ─────────────────────────────────────────────────────────────
const TOAST_ICONS = {
  success: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>`,
  error:   `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`,
  info:    `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`,
  warning: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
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
let _isGuestCustomPreview = false;
let _selectedFile = null;
let _selectedSheet = null;
let _lastAuthUid = null;
let _schemaTriggerEl = null;

// Payload Inspector Modal state
let _payloadTriggerEl = null;
let _payloadRawJson = '';
let _payloadAbort = null;
let _payloadLastRawRows = 0;
let _badgeTriggerEl = null;

// Phase 2 cleaning checklist & preview cache
let _previewOriginalRows = [];
let _previewOriginalFields = [];
let _previewSourceFilename = '';
let _cleaningRecipe = null;
let _cleaningChecklistExpanded = true;
let _cleaningRecipeError = '';
let _lastSubmittedPreview = null;
let _lastSubmittedFile = null;

// Phase 4 Messy spreadsheet preflight state
const PREFLIGHT_FIX_KEYS = Object.freeze([
  'unmerge_headers',
  'skip_title_rows',
  'drop_blank_and_footer_rows',
  'strip_currency_symbols',
  'parse_locale_decimals',
  'parse_mixed_dates',
]);
let _preflightIssues = null;
let _preflightFixes = {};
let _preflightExpanded = true;
let _preflightFromServer = false;
let _previewInitialCleanEnabled = false;
let _previewLabelNote = '';

function _getDefaultRecipe() {
  return window.ExportModule?.DEFAULT_RECIPE
    ? { ...ExportModule.DEFAULT_RECIPE }
    : {
        drop_high_null_cols: true,
        null_threshold: 0.85,
        trim_whitespace: true,
        cast_numeric_strings: true,
        parse_dates: true,
        impute_numeric_median: true,
        dedupe_rows: true,
      };
}

function _ruleLabel(ruleKey) {
  const map = {
    drop_high_null_cols: ['clean_rule_drop_nulls', 'Drop high-null columns'],
    trim_whitespace: ['clean_rule_trim', 'Trim whitespace'],
    cast_numeric_strings: ['clean_rule_cast_num', 'Cast numeric text'],
    parse_dates: ['clean_rule_parse_dates', 'Parse ISO dates'],
    impute_numeric_median: ['clean_rule_impute_median', 'Impute numeric median'],
    dedupe_rows: ['clean_rule_dedupe', 'Remove duplicate rows'],
  };
  const entry = map[ruleKey];
  return entry ? _t(entry[0], entry[1]) : ruleKey;
}

function _requiresSignInForUpload() {
  const authConfig = window.AUTOLYSIS_CONFIG || {};
  return Boolean(authConfig.requireAuth && !(window.AuthModule && AuthModule.getUser()));
}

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
        window.currentJobId = currentJobId;
        currentShareToken = parsed.share_token || null;
        currentResults = parsed;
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
      window.currentJobId = currentJobId;
      currentShareToken = data.share_token || null;
      currentResults = data;
      _applyResults(data);
    } catch {
      sessionStorage.removeItem('autolysis_result');
    }
  }

  initUploadZone();
  initTabs();
  initModalHandlers();
  initExportMenu();
  initCurrencyPreset();

  // Deep-link presets from SEO landing pages (?preset=..., ?sample=..., ?open=join)
  const reqPreset = params.get('preset') || params.get('sample');
  if (!urlJobId && !saved && reqPreset && /^(saas_orders|hindi_retail|arabic_sales)$/.test(reqPreset)) {
    loadSampleDataset(reqPreset);
  }
  if (params.get('open') === 'join') {
    window.JoinAssistant?.open?.();
  }
});

window.addEventListener('autolysis:auth-changed', event => {
  const nextUid = event.detail?.user?.uid || null;
  if (_lastAuthUid === nextUid) return;
  const hadPreviousUser = _lastAuthUid !== null;
  _lastAuthUid = nextUid;

  // Close stale modals whose button/auth state changed
  closePayloadModal(false);
  closeBadgeModal(false);
  const schemaOverlay = document.getElementById('schema-preview-overlay');
  if (schemaOverlay && !schemaOverlay.classList.contains('hidden')) {
    dismissSchemaPreview();
  }

  if (hadPreviousUser || currentResults) {
    try { sessionStorage.removeItem('autolysis_result'); } catch {}
    clearInterval(pollInterval);
    currentJobId = null;
    window.currentJobId = null;
    currentShareToken = null;
    currentResults = null;
    _lastSubmittedPreview = null;
    _lastSubmittedFile = null;
    if (window.AUTOLYSIS_CONFIG) window.AUTOLYSIS_CONFIG.unbrandedExports = false;
    if (window.CurrencyPreset?.set) window.CurrencyPreset.set('SOURCE');
    if (window.ChatModule?.reset) window.ChatModule.reset();
    document.getElementById('chat-fab')?.classList.add('hidden');
    document.getElementById('open-badge-btn')?.classList.add('hidden');
    const newSessBtn = document.getElementById('new-session-btn');
    if (newSessBtn) newSessBtn.style.display = 'none';
    if (window.history?.replaceState && (window.location.pathname === '/' || new URLSearchParams(window.location.search).has('job'))) {
      window.history.replaceState(null, '', '/');
    }
    if (window.location.pathname === '/') setSection('hero');
  }
  if (event.detail?.interactive && nextUid && event.detail?.user?.email) {
    toast('success', 'Signed in', `Welcome, ${event.detail.user.email}`);
  }
});

window.addEventListener('autolysis:lang-changed', () => {
  _syncSchemaConfirmButton();
  _syncPayloadZeroBadge(_payloadLastRawRows);
  const panel = document.getElementById('cleaning-checklist-panel');
  if (panel && !panel.classList.contains('hidden')) _renderCleaningChecklist();
  if (currentResults?.cleaning_report) _renderCleaningSummaryBanner(currentResults.cleaning_report);
  if (_preflightIssues?.issues?.length) _renderPreflightPanel(_preflightIssues);
});

function initModalHandlers() {
  const payloadOverlay = document.getElementById('payload-modal-overlay');
  payloadOverlay?.addEventListener('click', e => {
    if (e.target === payloadOverlay) closePayloadModal();
  });

  const badgeOverlay = document.getElementById('badge-modal-overlay');
  badgeOverlay?.addEventListener('click', e => {
    if (e.target === badgeOverlay) closeBadgeModal();
  });

  const schemaOverlay = document.getElementById('schema-preview-overlay');
  schemaOverlay?.addEventListener('click', e => {
    if (e.target === schemaOverlay) dismissSchemaPreview();
  });

  document.addEventListener('keydown', e => {
    const topEntry = window.ModalFocus.top();
    if (topEntry) {
      if (e.key === 'Escape') {
        e.preventDefault();
        if (typeof topEntry.onClose === 'function') topEntry.onClose();
        return;
      }
      if (e.key === 'Tab') {
        window.ModalFocus.trapTab(e, topEntry.overlay);
        return;
      }
    }

    const pOverlay = document.getElementById('payload-modal-overlay');
    if (pOverlay && !pOverlay.classList.contains('hidden')) {
      if (e.key === 'Escape') {
        closePayloadModal();
        return;
      }
      _trapFocusInOverlay(e, pOverlay);
      return;
    }

    const bOverlay = document.getElementById('badge-modal-overlay');
    if (bOverlay && !bOverlay.classList.contains('hidden')) {
      if (e.key === 'Escape') {
        closeBadgeModal();
        return;
      }
      _trapFocusInOverlay(e, bOverlay);
      return;
    }

    const sOverlay = document.getElementById('schema-preview-overlay');
    if (sOverlay && !sOverlay.classList.contains('hidden')) {
      if (e.key === 'Escape') {
        dismissSchemaPreview();
        return;
      }
      _trapFocusInOverlay(e, sOverlay);
    }
  });
}

// ─── Payload Inspector Modal (P1.M2.T2) ───────────────────────────────────────
function _syncPayloadZeroBadge(rawCount) {
  const badge = document.getElementById('payload-zero-badge');
  const textEl = document.getElementById('payload-zero-text');
  if (!badge || !textEl) return;
  const count = Number(rawCount) || 0;
  if (count === 0) {
    badge.className = 'badge badge-zero-rows';
    textEl.textContent = _t('payload_zero_rows', '0 raw rows included');
  } else {
    badge.className = 'badge badge-warn-rows';
    textEl.textContent = `${count} raw rows included`;
  }
}

function _setPayloadStatus(message, isError = false, showRetry = false) {
  const statusEl = document.getElementById('payload-status-area');
  const wrapEl = document.getElementById('payload-json-wrap');
  if (!statusEl || !wrapEl) return;
  wrapEl.classList.add('hidden');
  statusEl.classList.remove('hidden');
  statusEl.classList.toggle('error', isError);
  statusEl.innerHTML = '';

  if (!isError && message.includes('…')) {
    const spinner = document.createElement('div');
    spinner.className = 'payload-spinner';
    spinner.setAttribute('aria-hidden', 'true');
    statusEl.appendChild(spinner);
  }
  const p = document.createElement('p');
  p.style.margin = '0';
  p.textContent = message;
  statusEl.appendChild(p);

  if (showRetry) {
    const retryBtn = document.createElement('button');
    retryBtn.type = 'button';
    retryBtn.className = 'btn btn-secondary btn-sm';
    retryBtn.textContent = 'Retry';
    retryBtn.addEventListener('click', () => _fetchPayload());
    statusEl.appendChild(retryBtn);
  }
}

async function _fetchPayload() {
  const codeEl = document.getElementById('payload-json-code');
  const wrapEl = document.getElementById('payload-json-wrap');
  const statusEl = document.getElementById('payload-status-area');
  const metaPill = document.getElementById('payload-meta-pill');
  const statsEl = document.getElementById('payload-stats-text');
  const copyBtn = document.getElementById('payload-copy-btn');

  _payloadRawJson = '';
  if (copyBtn) copyBtn.disabled = true;

  if (!currentJobId) {
    _setPayloadStatus(_t('payload_no_job', 'Run an analysis first to inspect the aggregate payload sent to Gemini.'), false, false);
    return;
  }

  if (_payloadAbort) _payloadAbort.abort();
  const controller = new AbortController();
  _payloadAbort = controller;
  const timeoutId = setTimeout(() => controller.abort(), PAYLOAD_TIMEOUT_MS);

  _setPayloadStatus(_t('payload_loading', 'Loading sanitized AI payload…'), false, false);

  try {
    const res = await _authFetch(`/api/payload/${encodeURIComponent(currentJobId)}`, {
      cache: 'no-store',
      signal: controller.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.error) {
      throw new Error(_formatHttpError(res, data, _t('payload_error', 'Could not load AI payload.')));
    }

    const cfg = window.AUTOLYSIS_CONFIG || {};
    const llmModel = data.llm_model || cfg.geminiModel || 'gemini-3.5-flash-lite';
    const llmBackend = data.llm_backend || cfg.llmBackend || 'aistudio';
    _payloadLastRawRows = typeof data.raw_rows_included === 'number' ? data.raw_rows_included : 0;

    if (metaPill) metaPill.textContent = `${llmModel} · ${llmBackend}`;
    _syncPayloadZeroBadge(_payloadLastRawRows);

    const payloadObj = data.payload !== undefined ? data.payload : data;
    const pretty = JSON.stringify(payloadObj, null, 2);
    _payloadRawJson = pretty;

    // Strictly textContent — never innerHTML for JSON payloads
    if (codeEl) codeEl.textContent = pretty;
    if (statsEl) {
      const keyCount = payloadObj && typeof payloadObj === 'object' && !Array.isArray(payloadObj)
        ? Object.keys(payloadObj).length
        : 0;
      const kb = (new Blob([pretty]).size / 1024).toFixed(1);
      statsEl.textContent = `${keyCount} top-level keys · ${kb} KB JSON`;
    }
    if (statusEl) statusEl.classList.add('hidden');
    if (wrapEl) wrapEl.classList.remove('hidden');
    if (copyBtn) copyBtn.disabled = false;
  } catch (err) {
    if (err.name === 'AbortError') {
      _setPayloadStatus('Request timed out while loading the AI payload. Please retry.', true, true);
    } else {
      _setPayloadStatus(err.message || _t('payload_error', 'Could not load AI payload.'), true, true);
    }
  } finally {
    clearTimeout(timeoutId);
    if (_payloadAbort === controller) _payloadAbort = null;
  }
}

function openPayloadModal(triggerEl = null) {
  const overlay = document.getElementById('payload-modal-overlay');
  if (!overlay) return;
  _payloadTriggerEl = triggerEl || document.activeElement;
  overlay.classList.remove('hidden');
  overlay.classList.add('open');
  window.ModalFocus.open(overlay, {
    trigger: _payloadTriggerEl,
    initialFocus: document.getElementById('payload-close-btn'),
    onClose: () => closePayloadModal(true),
  });
  _fetchPayload();
}

function closePayloadModal(restoreFocus = true) {
  if (_payloadAbort) {
    _payloadAbort.abort();
    _payloadAbort = null;
  }
  const overlay = document.getElementById('payload-modal-overlay');
  if (!overlay) return;
  overlay.classList.remove('open');
  overlay.classList.add('hidden');
  window.ModalFocus.close(overlay, { restoreFocus });
  _payloadTriggerEl = null;
}

async function copyPayloadJson() {
  if (!_payloadRawJson) return;
  const label = document.getElementById('payload-copy-label');
  const ok = await _copyString(_payloadRawJson);
  if (ok) {
    toast('success', _t('payload_copied', 'Copied!'), 'Sanitized AI payload JSON copied to clipboard.');
    if (label) {
      label.textContent = _t('payload_copied', 'Copied!');
      setTimeout(() => {
        label.textContent = _t('payload_copy_btn', 'Copy JSON');
      }, 2000);
    }
  } else {
    toast('error', 'Copy failed', 'Select and copy the JSON manually.');
  }
}

function openBadgeModal(triggerEl = null) {
  const token = currentShareToken || currentResults?.share_token || '';
  if (!token) {
    toast('info', 'Share token unavailable', 'Run analysis with sharing enabled to generate a badge.');
    return;
  }
  const overlay = document.getElementById('badge-modal-overlay');
  if (!overlay) return;
  _badgeTriggerEl = triggerEl || document.activeElement;

  const origin = window.location.origin;
  const badgeUrl = `${origin}/badge/${encodeURIComponent(token)}.svg`;
  const receiptUrl = `${origin}/receipt/${encodeURIComponent(token)}`;
  const md = `[![Verified by Autolysis](${badgeUrl})](${receiptUrl})`;
  const html = `<a href="${receiptUrl}" target="_blank" rel="noopener noreferrer"><img src="${badgeUrl}" alt="Verified by Autolysis"></a>`;

  const img = document.getElementById('badge-preview-img');
  const link = document.getElementById('badge-receipt-link');
  const mdEl = document.getElementById('badge-embed-md');
  const htmlEl = document.getElementById('badge-embed-html');
  if (img) img.src = badgeUrl;
  if (link) link.href = receiptUrl;
  if (mdEl) mdEl.textContent = md;
  if (htmlEl) htmlEl.textContent = html;

  overlay.classList.remove('hidden');
  overlay.classList.add('open');
  window.ModalFocus.open(overlay, {
    trigger: _badgeTriggerEl,
    initialFocus: document.getElementById('badge-close-btn'),
    onClose: () => closeBadgeModal(true),
  });
}

function closeBadgeModal(restoreFocus = true) {
  const overlay = document.getElementById('badge-modal-overlay');
  if (!overlay) return;
  overlay.classList.remove('open');
  overlay.classList.add('hidden');
  window.ModalFocus.close(overlay, { restoreFocus });
  _badgeTriggerEl = null;
}

async function copyBadgeSnippet(kind) {
  const el = document.getElementById(kind === 'html' ? 'badge-embed-html' : 'badge-embed-md');
  if (!el?.textContent) return;
  const ok = await _copyString(el.textContent);
  toast(ok ? 'success' : 'error', ok ? 'Snippet copied!' : 'Copy failed', ok ? `${kind.toUpperCase()} badge snippet copied.` : 'Select and copy manually.');
}

// ─── Upload Zone (P1.M4.T1: un-gated local preview for guests) ────────────────
function initUploadZone() {
  const zone = document.getElementById('upload-zone');
  const fileInput = document.getElementById('file-input');
  const removeBtn = document.getElementById('remove-file-btn');
  if (!zone || !fileInput) return;

  zone.addEventListener('click', e => {
    if (removeBtn && removeBtn.contains(e.target)) return;
    fileInput.click();
  });
  zone.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') {
      if (removeBtn && removeBtn.contains(e.target)) return;
      e.preventDefault();
      fileInput.click();
    }
  });
  zone.addEventListener('dragover', e => {
    e.preventDefault();
    zone.classList.add('dragover');
  });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    if (e.dataTransfer.files.length) _previewFile(e.dataTransfer.files[0], false);
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files.length) _previewFile(fileInput.files[0], false);
    fileInput.value = '';
  });

  if (removeBtn) {
    removeBtn.addEventListener('click', e => {
      e.stopPropagation();
      _clearPreview();
    });
  }
}

function _previewFile(file, isDemo = false) {
  if (!file) return;
  const ext = (file.name.split('.').pop() || '').toLowerCase();
  if (!ALLOWED_EXTS.includes(ext)) {
    toast('error', 'Unsupported format', `Allowed formats: ${ALLOWED_EXTS.join(', ').toUpperCase()}.`);
    return;
  }
  if (file.size === 0) {
    toast('error', 'Empty file', 'This file contains 0 bytes. Export a non-empty dataset and try again.');
    return;
  }
  if (file.size > MAX_SIZE_MB * 1024 * 1024) {
    toast('error', 'File too large', `Maximum size is ${MAX_SIZE_MB} MB. Try splitting or sampling your dataset first.`);
    return;
  }

  _isDemoSelection = Boolean(isDemo);
  _isGuestCustomPreview = Boolean(!isDemo && _requiresSignInForUpload());
  _selectedFile = file;

  const preview = document.getElementById('file-preview');
  const title = document.getElementById('upload-title');
  const sub = document.getElementById('upload-sub');
  const icon = document.getElementById('upload-icon');
  const nameEl = document.getElementById('preview-name');
  const sizeEl = document.getElementById('preview-size');

  if (nameEl) nameEl.textContent = file.name;
  if (sizeEl) {
    const mb = file.size / 1024 / 1024;
    sizeEl.textContent = mb >= 1 ? `${mb.toFixed(2)} MB` : `${Math.max(1, Math.round(file.size / 1024))} KB`;
  }
  if (preview) preview.classList.remove('hidden');
  if (title) title.style.opacity = '0.45';
  if (sub) sub.style.opacity = '0.45';
  if (icon) icon.style.opacity = '0.45';

  _showSchemaPreview(file);
}

// ─── Schema Preview Modal ─────────────────────────────────────────────────────
function _syncSchemaConfirmButton() {
  const labelEl = document.getElementById('schema-confirm-label');
  const btn = document.getElementById('schema-confirm-btn');
  const text = _isGuestCustomPreview
    ? _t('preview_signin_analyze', 'Sign in to Analyze')
    : _t('preview_start', 'Start Analysis');
  if (labelEl) {
    labelEl.textContent = text;
  } else if (btn) {
    btn.textContent = text;
  }
}

function _buildGuestLocalBannerHtml() {
  if (!_isGuestCustomPreview) return '';
  const msg = _esc(_t('preview_local_only', 'Previewed locally in your browser — 0 bytes uploaded. Sign in to run full AI analysis.'));
  return `
    <div class="preview-guest-notice" role="status">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>
      <span>${msg}</span>
    </div>`;
}

function _buildPreviewTableMarkup(fields, rowsData, labelNote = '') {
  const totalRows = rowsData.length;
  const typeInfo = fields.map(col => {
    const vals = rowsData.map(r => r[col]).filter(v => v !== '' && v !== null && v !== undefined);
    const missing = totalRows - vals.length;
    const missingPct = totalRows ? Math.round((missing / totalRows) * 100) : 0;
    const isNum = vals.length > 0 && vals.every(v => typeof v === 'number' || (String(v).trim() !== '' && !isNaN(Number(v))));
    const isDate = !isNum && vals.length > 0 && vals.slice(0, 5).every(v => !isNaN(Date.parse(String(v))));
    const type = isNum ? 'number' : isDate ? 'date' : 'text';
    const sample = vals.length ? String(vals[0]).slice(0, 40) : '—';
    return { col, type, sample, missing, missingPct };
  });

  const typeBadge = t => {
    if (t === 'number') return 'badge-sky';
    if (t === 'date') return 'badge-mint';
    return 'badge-slate';
  };

  const rowsHtml = typeInfo.map(({ col, type, sample, missing, missingPct }) => {
    const safeCol = _esc(col);
    const safeSample = _esc(sample);
    const missColor = missingPct > 30 ? 'var(--accent-peach)' : 'var(--text-muted)';
    return `
      <tr>
        <td style="font-family:var(--font-mono);font-size:0.8rem;color:var(--text-primary);max-width:170px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${safeCol}">${safeCol}</td>
        <td><span class="badge ${typeBadge(type)}">${_esc(type)}</span></td>
        <td style="max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${safeSample}">${safeSample}</td>
        <td style="text-align:center;color:${missColor};">${missing > 0 ? `${missingPct}%` : '—'}</td>
      </tr>`;
  }).join('');

  return `
    ${_buildGuestLocalBannerHtml()}
    <p style="font-size:0.82rem;color:var(--text-secondary);margin:0 0 12px;">
      Previewing first <strong>${totalRows}</strong> rows · <strong>${fields.length}</strong> columns
      ${labelNote ? `· ${_esc(labelNote)}` : (_isGuestCustomPreview ? '· local browser read only' : '· full dataset analyzed on start')}
    </p>
    <div style="overflow-x:auto;border:1px solid var(--border-subtle);border-radius:var(--radius-md);">
      <table class="preview-table">
        <thead>
          <tr>
            <th>Column</th>
            <th>Type</th>
            <th>Sample</th>
            <th style="text-align:center;">Missing</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>`;
}

function _renderPreviewTable(body, fields, rowsData, labelNote = '') {
  _previewOriginalFields = Array.isArray(fields) ? fields.slice() : [];
  _previewOriginalRows = Array.isArray(rowsData) ? rowsData.map(r => ({ ...r })) : [];
  _previewLabelNote = labelNote || '';
  if (!_cleaningRecipe) _cleaningRecipe = _getDefaultRecipe();

  const cleanEnabled = Boolean(document.getElementById('clean-toggle')?.checked);
  let activeFields = _previewOriginalFields;
  let activeRows = _previewOriginalRows;
  let diff = null;
  if (window.ExportModule?.applyCleaningPreview && _previewOriginalRows.length) {
    diff = ExportModule.applyCleaningPreview(_previewOriginalRows, _previewOriginalFields, _cleaningRecipe);
    if (cleanEnabled) {
      activeFields = diff.cleanedFields;
      activeRows = diff.cleanedRows;
    }
  }

  let mount = body.querySelector?.('#schema-preview-table-wrap');
  if (!mount) {
    body.innerHTML = '<div id="schema-preview-table-wrap"></div>';
    mount = body.querySelector('#schema-preview-table-wrap');
  }
  mount.innerHTML = _buildPreviewTableMarkup(
    activeFields,
    activeRows,
    cleanEnabled && diff ? `${_previewLabelNote ? _previewLabelNote + ' · ' : ''}cleaned preview` : _previewLabelNote
  );
  _renderCleaningChecklist(diff);
  if (!_preflightFromServer) {
    _renderPreflightPanel(_detectClientMessiness(_previewOriginalRows, _previewOriginalFields));
  }
}

function _refreshPreviewAndDiff(rebuildChecklist = false) {
  const body = document.getElementById('schema-preview-body');
  if (!body || !_previewOriginalRows.length || !window.ExportModule?.applyCleaningPreview) return;
  const cleanEnabled = Boolean(document.getElementById('clean-toggle')?.checked);
  const diff = ExportModule.applyCleaningPreview(_previewOriginalRows, _previewOriginalFields, _cleaningRecipe || _getDefaultRecipe());
  const mount = body.querySelector('#schema-preview-table-wrap') || body;
  mount.innerHTML = _buildPreviewTableMarkup(
    cleanEnabled ? diff.cleanedFields : _previewOriginalFields,
    cleanEnabled ? diff.cleanedRows : _previewOriginalRows,
    cleanEnabled ? `${_previewLabelNote ? _previewLabelNote + ' · ' : ''}cleaned preview` : _previewLabelNote
  );
  if (rebuildChecklist) _renderCleaningChecklist(diff);
  else _updateCleaningDiffOnly(diff);
}

function _updateCleaningDiffOnly(diff) {
  const panel = document.getElementById('cleaning-checklist-panel');
  if (!panel || !diff) return;
  const cleanEnabled = Boolean(document.getElementById('clean-toggle')?.checked);
  const enableBox = panel.querySelector('#checklist-enable-toggle');
  if (enableBox) enableBox.checked = cleanEnabled;

  const setPill = (id, label, before, after) => {
    const el = panel.querySelector(`#${id}`);
    if (!el) return;
    const changed = cleanEnabled && before !== after;
    el.className = `diff-pill${changed ? ' diff-pill-changed' : ''}`;
    el.textContent = cleanEnabled ? `${label}: ${before} → ${after}` : `${label}: ${before}`;
  };
  setPill('diff-pill-rows', _t('clean_diff_rows', 'Rows'), diff.rowsBefore, diff.rowsAfter);
  setPill('diff-pill-cols', _t('clean_diff_cols', 'Cols'), diff.colsBefore, diff.colsAfter);
  setPill('diff-pill-nulls', _t('clean_diff_nulls', 'Nulls'), diff.nullsBefore, diff.nullsAfter);

  (diff.perRule || []).forEach(r => {
    const statEl = panel.querySelector(`[data-rule-stat="${r.rule}"]`);
    if (statEl) statEl.textContent = r.summary;
  });
  const thrVal = panel.querySelector('#cleaning-threshold-val');
  if (thrVal) thrVal.textContent = `${Math.round((_cleaningRecipe?.null_threshold ?? 0.85) * 100)}%`;
}

function _renderCleaningChecklist(precomputedDiff = null) {
  const panel = document.getElementById('cleaning-checklist-panel');
  if (!panel) return;
  if (!_previewOriginalRows.length || !window.ExportModule?.applyCleaningPreview) {
    panel.classList.add('hidden');
    panel.innerHTML = '';
    return;
  }
  if (!_cleaningRecipe) _cleaningRecipe = _getDefaultRecipe();
  const diff = precomputedDiff || ExportModule.applyCleaningPreview(_previewOriginalRows, _previewOriginalFields, _cleaningRecipe);
  const cleanEnabled = Boolean(document.getElementById('clean-toggle')?.checked);
  const thrPct = Math.round((_cleaningRecipe.null_threshold ?? 0.85) * 100);

  const rules = [
    'drop_high_null_cols',
    'trim_whitespace',
    'cast_numeric_strings',
    'parse_dates',
    'impute_numeric_median',
    'dedupe_rows',
  ];
  const ruleStats = Object.fromEntries((diff.perRule || []).map(r => [r.rule, r.summary]));

  const ruleItemsHtml = rules.map(key => {
    const checked = _cleaningRecipe[key] ? 'checked' : '';
    return `
      <label class="cleaning-rule-item">
        <input type="checkbox" data-clean-rule="${key}" ${checked}>
        <span class="cleaning-rule-copy">
          <span class="cleaning-rule-name">${_esc(_ruleLabel(key))}</span>
          <span class="cleaning-rule-stat" data-rule-stat="${key}">${_esc(ruleStats[key] || '')}</span>
        </span>
      </label>`;
  }).join('');

  panel.dataset.expanded = String(_cleaningChecklistExpanded);
  panel.innerHTML = `
    <div class="cleaning-checklist-head">
      <button type="button" class="cleaning-checklist-toggle" id="cleaning-expand-btn" aria-expanded="${_cleaningChecklistExpanded}">
        <svg class="cleaning-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>
        <span>${_esc(_t('clean_checklist_title', 'Interactive Cleaning Checklist'))}</span>
      </button>
      <label class="cleaning-enable-inline">
        <input type="checkbox" id="checklist-enable-toggle" ${cleanEnabled ? 'checked' : ''}>
        <span>${_esc(_t('clean_checklist_enable', 'Apply on analysis'))}</span>
      </label>
    </div>
    <div class="cleaning-diff-bar" aria-live="polite">
      <span id="diff-pill-rows" class="diff-pill${cleanEnabled && diff.rowsBefore !== diff.rowsAfter ? ' diff-pill-changed' : ''}">${_esc(_t('clean_diff_rows', 'Rows'))}: ${cleanEnabled ? `${diff.rowsBefore} → ${diff.rowsAfter}` : diff.rowsBefore}</span>
      <span id="diff-pill-cols" class="diff-pill${cleanEnabled && diff.colsBefore !== diff.colsAfter ? ' diff-pill-changed' : ''}">${_esc(_t('clean_diff_cols', 'Cols'))}: ${cleanEnabled ? `${diff.colsBefore} → ${diff.colsAfter}` : diff.colsBefore}</span>
      <span id="diff-pill-nulls" class="diff-pill${cleanEnabled && diff.nullsBefore !== diff.nullsAfter ? ' diff-pill-changed' : ''}">${_esc(_t('clean_diff_nulls', 'Nulls'))}: ${cleanEnabled ? `${diff.nullsBefore} → ${diff.nullsAfter}` : diff.nullsBefore}</span>
    </div>
    <div class="cleaning-checklist-body">
      <div class="cleaning-rule-grid">${ruleItemsHtml}</div>
      <div class="cleaning-threshold-row">
        <label for="cleaning-threshold-slider">${_esc(_t('clean_rule_threshold', 'Missing threshold'))}</label>
        <input type="range" id="cleaning-threshold-slider" class="cleaning-threshold-slider" min="10" max="100" step="1" value="${thrPct}" aria-label="Missing value column drop threshold percentage">
        <span id="cleaning-threshold-val" class="cleaning-threshold-val">${thrPct}%</span>
      </div>
      ${_cleaningRecipeError ? `<div class="cleaning-inline-error" role="alert">${_esc(_cleaningRecipeError)}</div>` : ''}
      <div class="recipe-actions">
        <button type="button" class="btn btn-ghost btn-sm" id="cleaning-reset-btn">${_esc(_t('clean_reset_btn', 'Undo / Reset'))}</button>
        <button type="button" class="btn btn-secondary btn-sm" id="cleaning-export-recipe-btn">${_esc(_t('clean_export_recipe', 'Export JSON Recipe'))}</button>
        <button type="button" class="btn btn-secondary btn-sm" id="cleaning-import-recipe-btn">${_esc(_t('clean_import_recipe', 'Import JSON Recipe'))}</button>
        <input type="file" id="recipe-import-input" class="hidden" accept=".json,application/json">
        <button type="button" class="btn btn-secondary btn-sm" id="cleaning-dl-preview-btn">${_esc(_t('clean_download_preview', 'Download Cleaned Preview CSV'))}</button>
      </div>
    </div>`;
  panel.classList.remove('hidden');

  panel.querySelector('#cleaning-expand-btn')?.addEventListener('click', () => {
    _cleaningChecklistExpanded = !_cleaningChecklistExpanded;
    panel.dataset.expanded = String(_cleaningChecklistExpanded);
    panel.querySelector('#cleaning-expand-btn')?.setAttribute('aria-expanded', String(_cleaningChecklistExpanded));
  });

  panel.querySelector('#checklist-enable-toggle')?.addEventListener('change', e => {
    const heroToggle = document.getElementById('clean-toggle');
    if (heroToggle) heroToggle.checked = Boolean(e.target.checked);
    _refreshPreviewAndDiff(false);
  });

  panel.querySelectorAll('[data-clean-rule]').forEach(input => {
    input.addEventListener('change', e => {
      const rule = e.target.dataset.cleanRule;
      _cleaningRecipe[rule] = Boolean(e.target.checked);
      _cleaningRecipeError = '';
      const heroToggle = document.getElementById('clean-toggle');
      if (heroToggle) heroToggle.checked = true;
      _refreshPreviewAndDiff(false);
    });
  });

  panel.querySelector('#cleaning-threshold-slider')?.addEventListener('input', e => {
    const pct = Math.min(100, Math.max(10, Number(e.target.value) || 85));
    _cleaningRecipe.null_threshold = Math.round((pct / 100) * 10000) / 10000;
    const heroToggle = document.getElementById('clean-toggle');
    if (heroToggle) heroToggle.checked = true;
    _refreshPreviewAndDiff(false);
  });

  panel.querySelector('#cleaning-reset-btn')?.addEventListener('click', () => {
    _cleaningRecipe = _getDefaultRecipe();
    _cleaningRecipeError = '';
    const heroToggle = document.getElementById('clean-toggle');
    if (heroToggle) heroToggle.checked = _previewInitialCleanEnabled;
    _refreshPreviewAndDiff(true);
    toast('info', 'Checklist reset', 'Restored original preview state.');
  });

  panel.querySelector('#cleaning-export-recipe-btn')?.addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(_cleaningRecipe || _getDefaultRecipe(), null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'autolysis_cleaning_recipe.json';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    toast('success', 'Recipe exported', 'Saved autolysis_cleaning_recipe.json');
  });

  const importInput = panel.querySelector('#recipe-import-input');
  panel.querySelector('#cleaning-import-recipe-btn')?.addEventListener('click', () => importInput?.click());
  importInput?.addEventListener('change', async () => {
    const f = importInput.files?.[0];
    importInput.value = '';
    if (!f) return;
    if (f.size > 65536) {
      _cleaningRecipeError = 'Recipe file is too large (max 64 KB).';
      _renderCleaningChecklist();
      toast('error', _t('clean_recipe_invalid', 'Invalid cleaning recipe'), _cleaningRecipeError);
      return;
    }
    const text = await f.text().catch(() => '');
    const check = ExportModule.validateCleaningRecipe(text);
    if (!check.valid) {
      _cleaningRecipeError = check.error;
      _renderCleaningChecklist();
      toast('error', _t('clean_recipe_invalid', 'Invalid cleaning recipe'), check.error);
      return;
    }
    _cleaningRecipe = check.recipe;
    _cleaningRecipeError = '';
    const heroToggle = document.getElementById('clean-toggle');
    if (heroToggle) heroToggle.checked = true;
    _refreshPreviewAndDiff(true);
    toast('success', _t('clean_recipe_applied', 'Recipe loaded'), 'Applied JSON cleaning recipe to preview.');
  });

  panel.querySelector('#cleaning-dl-preview-btn')?.addEventListener('click', () => {
    try {
      const res = ExportModule.downloadClientCleanedCsv({
        rows: _previewOriginalRows,
        fields: _previewOriginalFields,
        recipe: _cleaningRecipe || _getDefaultRecipe(),
        filename: _previewSourceFilename || 'dataset.csv',
      });
      toast('success', 'Cleaned preview CSV saved', `${res.rowsAfter} formula-safe row(s) exported locally.`);
    } catch (err) {
      toast('error', 'Export failed', err.message);
    }
  });
}

function _preflightFixLabel(fixKey) {
  const map = {
    unmerge_headers: ['pf_fix_unmerge', 'Unmerge grouped header cells'],
    skip_title_rows: ['pf_fix_skip_titles', 'Skip top title / metadata rows'],
    drop_blank_and_footer_rows: ['pf_fix_drop_footers', 'Drop blank separator & footer total rows'],
    strip_currency_symbols: ['pf_fix_currency', 'Strip currency symbols ($, ₹, €, £, AED…)'],
    parse_locale_decimals: ['pf_fix_locale_dec', 'Parse European decimals (1.234,56)'],
    parse_mixed_dates: ['pf_fix_mixed_dates', 'Normalize mixed / ambiguous date formats'],
  };
  const e = map[fixKey];
  return e ? _t(e[0], e[1]) : fixKey;
}

function _detectClientMessiness(rows, fields) {
  const issues = [];
  if (!Array.isArray(rows) || !rows.length || !Array.isArray(fields) || !fields.length) {
    return { has_issues: false, recommended_header_row: null, issues };
  }

  const genericHeaderRe = /^(unnamed:|column_\d+$|__parsed_extra$|\s*$)/i;
  const genericCount = fields.filter(f => genericHeaderRe.test(String(f))).length;
  let sparseTopRows = 0;
  for (let i = 0; i < Math.min(3, rows.length); i++) {
    const nonEmpty = fields.filter(f => String(rows[i]?.[f] ?? '').trim() !== '').length;
    if (fields.length >= 3 && nonEmpty > 0 && nonEmpty / fields.length <= 0.4) {
      sparseTopRows += 1;
    } else {
      break;
    }
  }
  if ((fields.length >= 2 && genericCount / fields.length >= 0.5) || sparseTopRows >= 1) {
    const headerIdx = Math.max(1, sparseTopRows);
    issues.push({
      id: 'title_rows',
      kind: 'title_rows',
      severity: 'warn',
      label: _t('pf_issue_titles_label', 'Title / metadata rows detected'),
      detail: _t('pf_issue_titles_detail', `Skip top ${headerIdx} sparse or unnamed row(s) above the header.`),
      columns: [],
      fix_key: 'skip_title_rows',
      recommended: true,
      meta: { header_row_idx: headerIdx },
    });
  }

  const footerRe = /^(grand\s+)?(sub)?total\b|^sum\b|^overall\b|^summary\b/i;
  let blankRows = 0;
  let footerRows = 0;
  rows.forEach(r => {
    const vals = fields.map(f => String(r?.[f] ?? '').trim()).filter(Boolean);
    if (!vals.length) blankRows += 1;
    else if (footerRe.test(vals[0])) footerRows += 1;
  });
  if (blankRows > 0 || footerRows > 0) {
    issues.push({
      id: 'blank_footer_rows',
      kind: 'blank_footer_rows',
      severity: 'warn',
      label: _t('pf_issue_footers_label', 'Blank or footer total rows detected'),
      detail: `${blankRows} blank row(s), ${footerRows} summary/total row(s) found in preview.`,
      columns: [],
      fix_key: 'drop_blank_and_footer_rows',
      recommended: true,
      meta: { blank_rows: blankRows, footer_rows: footerRows },
    });
  }

  const currencyRe = /^\s*(?:[$₹€£¥]|(?:USD|EUR|GBP|INR|AED|SAR|JPY)\s+)[-+]?\d[\d.,\s]*$|^\s*[-+]?\d[\d.,\s]*\s+(?:USD|EUR|GBP|INR|AED|SAR|JPY)\s*$/i;
  const euDecimalRe = /^\s*[+-]?\d{1,3}(?:\.\d{3})*,\d{1,4}\s*$/;
  const isoRe = /^\d{4}-\d{2}-\d{2}/;
  const slashDateRe = /^(\d{1,2})[\/\-](\d{1,2})[\/\-](\d{2,4})$/;

  const currencyCols = [];
  const euDecCols = [];
  const mixedDateCols = [];

  for (const col of fields) {
    const sample = rows.map(r => r?.[col]).filter(v => v !== null && v !== undefined && String(v).trim() !== '').slice(0, 80);
    if (sample.length < 2) continue;

    const currHits = sample.filter(v => currencyRe.test(String(v))).length;
    if (currHits >= 2 && currHits / sample.length >= 0.4) currencyCols.push(col);

    const euHits = sample.filter(v => euDecimalRe.test(String(v))).length;
    if (euHits >= 2 && euHits / sample.length >= 0.4) euDecCols.push(col);

    let isoCount = 0;
    let dmyCount = 0;
    let mdyCount = 0;
    let ambigCount = 0;
    for (const v of sample) {
      const s = String(v).trim();
      if (isoRe.test(s)) { isoCount += 1; continue; }
      const m = slashDateRe.exec(s);
      if (!m) continue;
      const a = Number(m[1]);
      const b = Number(m[2]);
      if (a > 12 && b <= 12) dmyCount += 1;
      else if (b > 12 && a <= 12) mdyCount += 1;
      else if (a <= 12 && b <= 12) ambigCount += 1;
    }
    const fmtKinds = (isoCount > 0 ? 1 : 0) + ((dmyCount > 0 || ambigCount > 0) && mdyCount > 0 ? 2 : (dmyCount > 0 || mdyCount > 0 || ambigCount > 0 ? 1 : 0));
    if (fmtKinds >= 2 || (dmyCount > 0 && ambigCount > 0) || (isoCount > 0 && (dmyCount + mdyCount + ambigCount) > 0)) {
      mixedDateCols.push(col);
    }
  }

  if (currencyCols.length) {
    issues.push({
      id: 'currency_strings',
      kind: 'currency_strings',
      severity: 'info',
      label: _t('pf_issue_currency_label', 'Currency text in numeric columns'),
      detail: _t('pf_issue_currency_detail', 'Strip currency symbols/codes so values analyze as numbers.'),
      columns: currencyCols,
      fix_key: 'strip_currency_symbols',
      recommended: true,
      meta: {},
    });
  }
  if (euDecCols.length) {
    issues.push({
      id: 'locale_decimals',
      kind: 'locale_decimals',
      severity: 'warn',
      label: _t('pf_issue_eu_dec_label', 'European decimal formatting detected'),
      detail: _t('pf_issue_eu_dec_detail', 'Convert 1.234,56 style numbers to standard floats.'),
      columns: euDecCols,
      fix_key: 'parse_locale_decimals',
      recommended: true,
      meta: {},
    });
  }
  if (mixedDateCols.length) {
    issues.push({
      id: 'mixed_dates',
      kind: 'mixed_dates',
      severity: 'warn',
      label: _t('pf_issue_dates_label', 'Mixed or ambiguous date formats'),
      detail: _t('pf_issue_dates_detail', 'Standardize DD/MM, MM/DD, and ISO dates before charting.'),
      columns: mixedDateCols,
      fix_key: 'parse_mixed_dates',
      recommended: true,
      meta: {},
    });
  }

  return {
    has_issues: issues.length > 0,
    recommended_header_row: issues.find(x => x.fix_key === 'skip_title_rows')?.meta?.header_row_idx ?? null,
    issues,
  };
}

function _renderPreflightPanel(messiness) {
  const panel = document.getElementById('preflight-issues-panel');
  if (!panel) return;
  const issues = Array.isArray(messiness?.issues)
    ? messiness.issues.filter(i => i && PREFLIGHT_FIX_KEYS.includes(i.fix_key))
    : [];
  if (!issues.length) {
    _preflightIssues = null;
    panel.classList.add('hidden');
    panel.innerHTML = '';
    return;
  }

  _preflightIssues = { ...messiness, issues };
  issues.forEach(issue => {
    if (!Object.prototype.hasOwnProperty.call(_preflightFixes, issue.fix_key)) {
      _preflightFixes[issue.fix_key] = Boolean(issue.recommended);
    }
  });
  const allRecommendedChecked = issues
    .filter(i => i.recommended)
    .every(i => Boolean(_preflightFixes[i.fix_key]));

  const itemsHtml = issues.map(issue => {
    const sevClass = issue.severity === 'warn' ? 'preflight-sev-warn' : 'preflight-sev-info';
    const checked = _preflightFixes[issue.fix_key] ? 'checked' : '';
    const colChips = (issue.columns || []).slice(0, 6)
      .map(c => `<span class="preflight-col-chip"><bdi dir="ltr">${_esc(c)}</bdi></span>`)
      .join('');
    return `
      <label class="preflight-item ${sevClass}">
        <input type="checkbox" data-preflight-fix="${_esc(issue.fix_key)}" ${checked}>
        <div class="preflight-item-body">
          <div class="preflight-item-head">
            <span class="preflight-item-title">${_esc(issue.label || _preflightFixLabel(issue.fix_key))}</span>
            <span class="preflight-sev-pill">${issue.severity === 'warn' ? 'WARN' : 'INFO'}</span>
          </div>
          <div class="preflight-item-detail">${_esc(issue.detail || _preflightFixLabel(issue.fix_key))}</div>
          ${colChips ? `<div class="preflight-cols">${colChips}</div>` : ''}
        </div>
      </label>`;
  }).join('');

  panel.dataset.expanded = String(_preflightExpanded);
  panel.innerHTML = `
    <div class="preflight-head">
      <button type="button" class="preflight-toggle" id="preflight-expand-btn" aria-expanded="${_preflightExpanded}">
        <svg class="preflight-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="var(--accent-peach)" stroke-width="2.2" aria-hidden="true"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
        <span>${_esc(_t('pf_title', 'Preflight Issues'))}</span>
        <span class="preflight-count">${issues.length}</span>
      </button>
      <label class="preflight-master-toggle">
        <input type="checkbox" id="preflight-master-toggle" ${allRecommendedChecked ? 'checked' : ''}>
        <span>${_esc(_t('pf_apply_recommended', 'Apply recommended fixes'))}</span>
      </label>
    </div>
    <div class="preflight-list">${itemsHtml}</div>`;
  panel.classList.remove('hidden');

  panel.querySelector('#preflight-expand-btn')?.addEventListener('click', () => {
    _preflightExpanded = !_preflightExpanded;
    panel.dataset.expanded = String(_preflightExpanded);
    panel.querySelector('#preflight-expand-btn')?.setAttribute('aria-expanded', String(_preflightExpanded));
  });

  panel.querySelector('#preflight-master-toggle')?.addEventListener('change', e => {
    const on = Boolean(e.target.checked);
    issues.filter(i => i.recommended).forEach(i => { _preflightFixes[i.fix_key] = on; });
    panel.querySelectorAll('[data-preflight-fix]').forEach(cb => {
      const k = cb.dataset.preflightFix;
      if (issues.some(i => i.fix_key === k && i.recommended)) cb.checked = on;
    });
  });

  panel.querySelectorAll('[data-preflight-fix]').forEach(cb => {
    cb.addEventListener('change', e => {
      const key = e.target.dataset.preflightFix;
      if (PREFLIGHT_FIX_KEYS.includes(key)) _preflightFixes[key] = Boolean(e.target.checked);
      const master = panel.querySelector('#preflight-master-toggle');
      if (master) {
        master.checked = issues.filter(i => i.recommended).every(i => Boolean(_preflightFixes[i.fix_key]));
      }
    });
  });
}

function _renderGuestBinaryNotice(body, ext) {
  const msg = _esc(_t(
    'preview_binary_guest',
    'XLSX and Parquet schema preview runs server-side and requires signing in. Sign in to inspect this file — or try the Demo CSV below without an account.'
  ));
  body.innerHTML = `
    <div class="preview-binary-box">
      <div style="display:flex;align-items:center;gap:8px;">
        <span class="badge badge-peach">${_esc(ext.toUpperCase())}</span>
        <strong style="font-size:0.9rem;color:var(--text-primary);">Sign in required for binary preview</strong>
      </div>
      <p style="font-size:0.85rem;color:var(--text-secondary);line-height:1.55;margin:0;">${msg}</p>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button type="button" class="btn btn-secondary btn-sm" id="guest-binary-demo-btn">Try Demo CSV instead</button>
      </div>
    </div>`;
  body.querySelector('#guest-binary-demo-btn')?.addEventListener('click', () => {
    dismissSchemaPreview();
    loadSampleDataset();
  });
}

function _showSchemaPreview(file) {
  _previewOriginalRows = [];
  _previewOriginalFields = [];
  _previewSourceFilename = file.name || 'dataset.csv';
  _previewInitialCleanEnabled = Boolean(document.getElementById('clean-toggle')?.checked);
  _cleaningRecipe = _getDefaultRecipe();
  _cleaningRecipeError = '';
  _preflightIssues = null;
  _preflightFixes = {};
  _preflightFromServer = false;
  const pfPanel = document.getElementById('preflight-issues-panel');
  if (pfPanel) { pfPanel.classList.add('hidden'); pfPanel.innerHTML = ''; }
  const checklistPanel = document.getElementById('cleaning-checklist-panel');
  if (checklistPanel) { checklistPanel.classList.add('hidden'); checklistPanel.innerHTML = ''; }
  _initWorkspaceSaveOptIn();

  const ext = (file.name.split('.').pop() || '').toLowerCase();
  const overlay = document.getElementById('schema-preview-overlay');
  const body = document.getElementById('schema-preview-body');
  const fileInfo = document.getElementById('schema-file-info');

  if (!overlay || !body) {
    if (!_isGuestCustomPreview) handleFile(file);
    return;
  }

  _schemaTriggerEl = document.activeElement;
  _syncSchemaConfirmButton();

  if (fileInfo) {
    const mb = file.size / 1024 / 1024;
    fileInfo.textContent = `${file.name} · ${mb >= 1 ? `${mb.toFixed(2)} MB` : `${Math.max(1, Math.round(file.size / 1024))} KB`} · ${ext.toUpperCase()}`;
  }
  body.innerHTML = '<p class="text-muted" style="padding:12px 0;">Parsing dataset locally…</p>';
  overlay.classList.remove('hidden');
  overlay.classList.add('open');
  window.ModalFocus.open(overlay, {
    trigger: _schemaTriggerEl,
    initialFocus: document.getElementById('schema-confirm-btn'),
    onClose: () => dismissSchemaPreview(),
  });

  if (ext === 'parquet') {
    if (_isGuestCustomPreview) {
      _renderGuestBinaryNotice(body, ext);
    } else {
      body.innerHTML = `
        <div class="preview-binary-box">
          <p style="font-size:0.88rem;color:var(--text-primary);margin:0;">Apache Parquet binary dataset ready.</p>
          <p style="font-size:0.82rem;color:var(--text-secondary);margin:0;">Schema, column types, and statistics will be extracted server-side by Polars when you start analysis.</p>
        </div>`;
    }
    return;
  }

  if (ext === 'xlsx') {
    if (_isGuestCustomPreview) {
      // Never hit auth-gated /preview/xlsx for unsigned guests (0 bytes uploaded)
      _renderGuestBinaryNotice(body, ext);
    } else {
      _loadXlsxPreview(file, body);
    }
    return;
  }

  if (ext === 'json') {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result || '').trim();
        if (!text) throw new Error('File appears to be empty.');
        let parsed = null;
        if (text.startsWith('[')) {
          parsed = JSON.parse(text);
        } else {
          parsed = text.split(/\r?\n/).filter(Boolean).slice(0, 100).map(l => JSON.parse(l));
        }
        const rows = Array.isArray(parsed) ? parsed.slice(0, 100) : [];
        const fields = rows.length && rows[0] && typeof rows[0] === 'object' ? Object.keys(rows[0]) : [];
        if (!fields.length) {
          body.innerHTML = `${_buildGuestLocalBannerHtml()}<p style="color:var(--accent-danger);padding:8px 0;">No tabular records found. Upload a JSON array of objects or newline-delimited JSON (NDJSON) saved in UTF-8.</p>`;
          return;
        }
        _renderPreviewTable(body, fields, rows);
      } catch (err) {
        body.innerHTML = `${_buildGuestLocalBannerHtml()}<p style="color:var(--accent-danger);padding:8px 0;">JSON preview error: ${_esc(err.message)}. Ensure valid UTF-8 JSON array or NDJSON (files larger than 512 KB are sampled from the top).</p>`;
      }
    };
    reader.onerror = () => {
      body.innerHTML = `${_buildGuestLocalBannerHtml()}<p style="color:var(--accent-danger);padding:8px 0;">Could not read file locally. Verify file permissions and UTF-8 encoding.</p>`;
    };
    reader.readAsText(file.slice(0, 512 * 1024));
    return;
  }

  if (typeof Papa === 'undefined') {
    body.innerHTML = `${_buildGuestLocalBannerHtml()}<p class="text-muted" style="padding:10px 0;">Local CSV parser is still loading. Please close and re-select your file in a moment.</p>`;
    return;
  }

  Papa.parse(file, {
    header: true,
    preview: 100,
    skipEmptyLines: true,
    complete(results) {
      const fields = results.meta?.fields || [];
      if (!results.data || !results.data.length || !fields.length) {
        body.innerHTML = `${_buildGuestLocalBannerHtml()}<p style="color:var(--accent-danger);padding:8px 0;">Could not parse rows from this file. Try re-saving as UTF-8 CSV and verify the delimiter.</p>`;
        return;
      }
      _renderPreviewTable(body, fields, results.data);
    },
    error(err) {
      body.innerHTML = `${_buildGuestLocalBannerHtml()}<p style="color:var(--accent-danger);padding:8px 0;">Parse error: ${_esc(err.message)}. Try re-saving as UTF-8 CSV.</p>`;
    },
  });
}

async function _loadXlsxPreview(file, body, requestedSheet = null) {
  if (file.size > XLSX_PREVIEW_MAX_MB * 1024 * 1024) {
    body.innerHTML = `<p style="color:var(--accent-peach);padding:8px 0;">Excel preview is capped at ${XLSX_PREVIEW_MAX_MB} MB. You can still start analysis directly (up to ${MAX_SIZE_MB} MB) or convert the worksheet to UTF-8 CSV.</p>`;
    return;
  }

  const form = new FormData();
  form.append('file', file);
  if (requestedSheet) form.append('sheet_name', requestedSheet);

  try {
    const res = await _authFetch('/preview/xlsx', { method: 'POST', body: form });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.error) {
      throw new Error(_formatHttpError(res, data, 'XLSX preview failed'));
    }

    const sheets = data.sheets || [];
    _selectedSheet = data.selected_sheet || sheets[0] || null;

    const sheetBar = sheets.length > 1
      ? `<div style="padding-bottom:12px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
           <label for="xlsx-sheet-select" style="font-size:0.82rem;color:var(--text-secondary);font-weight:600;">Worksheet:</label>
           <select id="xlsx-sheet-select" class="lang-select">
             ${sheets.map(s => `<option value="${_esc(s)}" ${s === _selectedSheet ? 'selected' : ''}>${_esc(s)}</option>`).join('')}
           </select>
         </div>`
      : '';

    const tableHolder = document.createElement('div');
    _preflightFromServer = Boolean(data.messiness_issues);
    _renderPreviewTable(tableHolder, data.columns || [], data.rows || [], _selectedSheet ? `Sheet: ${_selectedSheet}` : '');
    _renderPreflightPanel(data.messiness_issues || null);
    body.innerHTML = sheetBar;
    body.appendChild(tableHolder);

    body.querySelector('#xlsx-sheet-select')?.addEventListener('change', e => {
      _loadXlsxPreview(file, body, e.target.value);
    });
  } catch (err) {
    _selectedSheet = null;
    body.innerHTML = `<p style="color:var(--accent-danger);padding:8px 0;">XLSX preview error: ${_esc(err.message)}</p>`;
  }
}

function dismissSchemaPreview() {
  _previewOriginalRows = [];
  _previewOriginalFields = [];
  _cleaningRecipeError = '';
  _preflightIssues = null;
  _preflightFixes = {};
  _preflightFromServer = false;
  const pfPanel = document.getElementById('preflight-issues-panel');
  if (pfPanel) { pfPanel.classList.add('hidden'); pfPanel.innerHTML = ''; }
  const checklistPanel = document.getElementById('cleaning-checklist-panel');
  if (checklistPanel) { checklistPanel.classList.add('hidden'); checklistPanel.innerHTML = ''; }
  _initWorkspaceSaveOptIn();
  _selectedSheet = null;
  _isDemoSelection = false;
  _isGuestCustomPreview = false;
  const overlay = document.getElementById('schema-preview-overlay');
  if (overlay) {
    overlay.classList.add('hidden');
    overlay.classList.remove('open');
    window.ModalFocus.close(overlay, { restoreFocus: true });
  }
  _clearPreview();
  _schemaTriggerEl = null;
}

function confirmSchemaAndSubmit() {
  const chosenSheet = _selectedSheet;
  const isDemo = _isDemoSelection;
  const wasGuestCustom = _isGuestCustomPreview;
  const fileToSend = _selectedFile;
  const activeRecipe = _cleaningRecipe ? { ..._cleaningRecipe } : _getDefaultRecipe();
  if (!wasGuestCustom && fileToSend) {
    _lastSubmittedFile = fileToSend;
  }
  if (!wasGuestCustom && _previewOriginalRows.length) {
    _lastSubmittedPreview = {
      rows: _previewOriginalRows.map(r => ({ ...r })),
      fields: _previewOriginalFields.slice(),
      recipe: activeRecipe,
      filename: _previewSourceFilename || fileToSend?.name || 'dataset.csv',
    };
  }

  const overlay = document.getElementById('schema-preview-overlay');
  if (overlay) {
    overlay.classList.add('hidden');
    overlay.classList.remove('open');
    window.ModalFocus.close(overlay, { restoreFocus: false });
  }

  _selectedSheet = null;
  _isDemoSelection = false;
  _isGuestCustomPreview = false;

  if (wasGuestCustom) {
    // Unsigned guest reviewing their own file: never call /submit!
    _clearPreview();
    if (window.AuthModule?.open) {
      AuthModule.open('Sign in to analyze your uploaded dataset.');
    } else {
      toast('info', 'Sign in required', 'Sign in to analyze your uploaded dataset.');
    }
    return;
  }

  if (isDemo) {
    handleFile(fileToSend, null, true);
  } else if (fileToSend) {
    handleFile(fileToSend, chosenSheet, false);
  }
}

function _clearPreview() {
  _selectedFile = null;
  _selectedSheet = null;
  _isDemoSelection = false;
  _isGuestCustomPreview = false;
  const preview = document.getElementById('file-preview');
  const title = document.getElementById('upload-title');
  const sub = document.getElementById('upload-sub');
  const icon = document.getElementById('upload-icon');
  if (preview) preview.classList.add('hidden');
  if (title) title.style.opacity = '';
  if (sub) sub.style.opacity = '';
  if (icon) icon.style.opacity = '';
}

let _activeDemoPreset = 'saas_orders';

const CURRENCY_LOCALES = {
  USD: 'en-US',
  INR: 'en-IN',
  AED: 'en-AE',
  SAR: 'ar-SA',
  EUR: 'de-DE',
  BRL: 'pt-BR',
};

let _displayCurrency = 'SOURCE';

window.CurrencyPreset = {
  get() { return _displayCurrency; },
  set(code) {
    _displayCurrency = (code && code !== 'SOURCE' && CURRENCY_LOCALES[code]) ? code : 'SOURCE';
    const sel = document.getElementById('currency-select');
    if (sel && sel.value !== _displayCurrency) sel.value = _displayCurrency;
    const note = document.getElementById('currency-note');
    if (note) {
      note.textContent = _displayCurrency === 'SOURCE'
        ? 'Display only · raw data unchanged'
        : `Formatted as ${_displayCurrency} · raw values unchanged`;
    }
    const badgeWrap = document.getElementById('stats-currency-badge');
    const badgeText = document.getElementById('stats-currency-badge-text');
    const live = document.getElementById('stats-currency-live');
    if (badgeWrap && badgeText) {
      if (_displayCurrency === 'SOURCE') {
        badgeWrap.classList.add('hidden');
        badgeText.textContent = '';
      } else {
        badgeText.innerHTML = `Display: <bdi dir="ltr">${_esc(_displayCurrency)}</bdi> · symbol only (no FX)`;
        badgeWrap.classList.remove('hidden');
      }
    }
    if (live) {
      live.textContent = _displayCurrency === 'SOURCE'
        ? 'Column stats restored to original formatting.'
        : `Column stats displayed in ${_displayCurrency}. Raw CSV download unchanged.`;
    }
    if (currentResults?.column_info) {
      renderStatsTable(currentResults.column_info, _displayCurrency !== 'SOURCE');
    }
  },
  isMonetaryColumn(name) {
    return /(?:^|_)(price|cost|rev|revenue|amount|mrr|arr|sales|fee|spend|budget|salary|income|profit|usd|inr|eur|aed|sar|brl)(?:_|$)|[₹$€]|(المبيعات|مبيعات|बिक्री|लागत|मूल्य)/i.test(String(name || ''));
  },
  format(val) {
    if (typeof val !== 'number' || !Number.isFinite(val)) return '—';
    if (_displayCurrency === 'SOURCE') {
      if (window.I18N?.formatNumber) return I18N.formatNumber(val, { maximumFractionDigits: 2 });
      return Number.isInteger(val) ? val.toLocaleString() : val.toFixed(2);
    }
    try {
      return new Intl.NumberFormat(CURRENCY_LOCALES[_displayCurrency], {
        style: 'currency',
        currency: _displayCurrency,
        maximumFractionDigits: 2,
      }).format(val);
    } catch {
      return `${_displayCurrency} ${val.toFixed(2)}`;
    }
  },
};

function initCurrencyPreset() {
  const sel = document.getElementById('currency-select');
  if (!sel) return;
  sel.addEventListener('change', () => {
    window.CurrencyPreset.set(sel.value);
    toast('info', 'Display currency updated', sel.value === 'SOURCE'
      ? 'Showing original numeric formatting.'
      : `Exports & raw data remain unchanged — display formatted as ${sel.value}.`);
  });
  document.getElementById('stats-currency-reset-btn')?.addEventListener('click', () => {
    window.CurrencyPreset.set('SOURCE');
  });
}

async function loadSampleDataset(preset = 'saas_orders') {
  const safePreset = /^(saas_orders|hindi_retail|arabic_sales)$/.test(preset) ? preset : 'saas_orders';
  _activeDemoPreset = safePreset;
  document.querySelectorAll('.sample-chip').forEach(btn => {
    const active = btn.dataset.sample === safePreset;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  });
  const presetNames = {
    saas_orders: 'sample_saas_orders.csv',
    hindi_retail: 'sample_hindi_retail.csv',
    arabic_sales: 'sample_arabic_sales.csv',
  };
  try {
    const resp = await fetch(`/sample/${safePreset}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const csvText = await resp.text();
    const file = new File([csvText], presetNames[safePreset], { type: 'text/csv' });
    _previewFile(file, true);
  } catch (err) {
    toast('error', 'Sample unavailable', `Could not load ${safePreset}: ${err.message || err}`);
  }
}

async function handleFile(file, sheetName = null, isDemo = false) {
  const enableCleaning = document.getElementById('clean-toggle')?.checked || false;
  const activeRecipe = _cleaningRecipe ? { ..._cleaningRecipe } : _getDefaultRecipe();

  setSection('progress');
  resetProgress();

  try {
    let res;
    if (isDemo) {
      res = await _authFetch('/submit/demo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(
          enableCleaning
            ? { preset: _activeDemoPreset, enable_cleaning: true, cleaning_recipe: activeRecipe }
            : { preset: _activeDemoPreset, enable_cleaning: false }
        ),
      });
    } else {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('enable_cleaning', String(enableCleaning));
      if (enableCleaning) formData.append('cleaning_recipe', JSON.stringify(activeRecipe));
      if (Object.keys(_preflightFixes).length > 0) {
        formData.append('preflight_fixes', JSON.stringify(_preflightFixes));
      }
      if (sheetName) formData.append('sheet_name', sheetName);
      const saveMode = document.querySelector('input[name="ws-save-mode"]:checked')?.value || 'ephemeral';
      const destWs = document.getElementById('ws-save-dest-select')?.value || '';
      const applyKpis = document.getElementById('ws-save-apply-kpis')?.checked !== false;
      if (saveMode === 'workspace' && destWs) {
        formData.append('save_mode', 'workspace');
        formData.append('workspace_id', destWs);
        formData.append('apply_metrics', String(applyKpis));
      }
      res = await _authFetch('/submit', { method: 'POST', body: formData });
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.error) {
      throw new Error(_formatHttpError(res, data, 'Upload failed'));
    }

    currentJobId = data.job_id;
    window.currentJobId = currentJobId;
    if (enableCleaning) {
      toast('info', 'Auto-cleaning enabled', 'Data will be cleaned before analysis...');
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

async function _initWorkspaceSaveOptIn() {
  const wrap = document.getElementById('ws-save-optin');
  const fields = document.getElementById('ws-save-fields');
  const sel = document.getElementById('ws-save-dest-select');
  const note = document.getElementById('ws-save-note');
  if (!wrap) return;
  const ephRadio = wrap.querySelector('input[name="ws-save-mode"][value="ephemeral"]');
  const wsRadio = wrap.querySelector('input[name="ws-save-mode"][value="workspace"]');
  // Always reset strictly to ephemeral (2h) on every preview open.
  if (ephRadio) ephRadio.checked = true;
  if (wsRadio) wsRadio.checked = false;
  fields?.classList.add('hidden');
  note?.classList.add('hidden');
  wrap.classList.add('hidden');

  if (!window.AuthModule?.getUser?.()) return;
  try {
    const res = await _authFetch('/api/v1/workspaces');
    if (!res.ok) return;
    const data = await res.json().catch(() => ({}));
    const writable = (Array.isArray(data.workspaces) ? data.workspaces : []).filter(w =>
      ['owner', 'admin', 'editor'].includes(w.role)
    );
    if (!writable.length) return;
    if (sel) {
      sel.innerHTML = writable.map(w =>
        `<option value="${escapeHtml(w.id)}">${escapeHtml(w.name)} (${escapeHtml(String(w.retention_days ?? 7))}d max)</option>`
      ).join('');
    }
    wrap.classList.remove('hidden');
    if (!wrap._wsWired) {
      wrap._wsWired = true;
      wrap.querySelectorAll('input[name="ws-save-mode"]').forEach(radio => {
        radio.addEventListener('change', () => {
          const isWs = radio.value === 'workspace' && radio.checked;
          fields?.classList.toggle('hidden', !isWs);
          const lbl = document.getElementById('schema-confirm-label');
          if (lbl) lbl.textContent = isWs ? 'Analyze & Save to Workspace' : (window.I18N?.t ? I18N.t('preview_confirm') : 'Analyze Dataset');
          if (note) {
            note.textContent = isWs ? 'Saved reports remain visible to workspace members within your plan retention cap.' : '';
            note.classList.toggle('hidden', !isWs);
          }
        });
      });
    }
  } catch {
    wrap.classList.add('hidden');
  }
}

// ─── Job Polling ──────────────────────────────────────────────────────────────
let _pollFailures = 0;
let _pendingPolls = 0;
const STAGES = [
  { threshold: 20 }, { threshold: 45 }, { threshold: 65 },
  { threshold: 80 }, { threshold: 95 }, { threshold: 100 },
];

function startPolling(jobId) {
  clearInterval(pollInterval);
  _pollFailures = 0;
  _pendingPolls = 0;
  setTimeout(() => pollStatus(jobId), 300);
  pollInterval = setInterval(() => pollStatus(jobId), 1200);
}

async function pollStatus(jobId) {
  try {
    const res = await _authFetch(`/status/${encodeURIComponent(jobId)}`);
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
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Cancelling…';
  }
  try {
    const res = await _authFetch(`/job/${encodeURIComponent(currentJobId)}`, { method: 'DELETE' });
    const data = await res.json().catch(() => ({}));
    if (res.ok) {
      toast('info', 'Analysis cancelled');
    } else {
      toast('warning', 'Could not cancel', _formatHttpError(res, data, 'Try again.'));
    }
  } catch {
    toast('warning', 'Could not cancel', 'Network error while cancelling job.');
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
    if (!parent) return;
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
    const res = await _authFetch(`/result/${encodeURIComponent(jobId)}`);
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.error) {
      throw new Error(_formatHttpError(res, data, 'Failed to load results'));
    }

    currentResults = data;
    currentShareToken = data.share_token;
    currentJobId = jobId;
    window.currentJobId = jobId;
    if (window.AUTOLYSIS_CONFIG && typeof data.unbranded_exports === 'boolean') {
      window.AUTOLYSIS_CONFIG.unbrandedExports = data.unbranded_exports;
    }

    try { sessionStorage.setItem('autolysis_result', JSON.stringify(data)); } catch {}

    _applyResults(data);
    toast('success', 'Analysis complete!', `${data.filename} has been analyzed.`);
  } catch (err) {
    toast('error', 'Failed to load results', err.message);
    if (window.history?.replaceState && (window.location.pathname === '/' || new URLSearchParams(window.location.search).has('job'))) {
      window.history.replaceState(null, '', '/');
    }
    if (window.location.pathname === '/') setSection('hero');
  }
}

function _applyResults(data) {
  if (window.ChatModule) window.ChatModule.init(data.job_id || currentJobId, data.filename || '');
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

  const badgeBtn = document.getElementById('open-badge-btn');
  if (badgeBtn) badgeBtn.classList.toggle('hidden', !data.share_token);

  // Transparency popover for workspace KPIs applied deterministically to this run.
  const kpiBtn = document.getElementById('applied-kpis-btn');
  const kpiLabel = document.getElementById('applied-kpis-label');
  const appliedKpis = Array.isArray(data.metrics_applied) ? data.metrics_applied : [];
  if (kpiBtn) {
    kpiBtn.classList.toggle('hidden', appliedKpis.length === 0);
    if (kpiLabel) kpiLabel.textContent = `KPIs applied (${appliedKpis.length})`;
    kpiBtn.onclick = () => {
      if (!appliedKpis.length) return;
      const items = appliedKpis.map(m =>
        `<li><strong>${escapeHtml(m.label || m.slug)}</strong>${m.unit ? ` (${escapeHtml(m.unit)})` : ''}<br><code dir="ltr">${escapeHtml(m.formula_sql || '')}</code></li>`
      ).join('');
      const pop = document.createElement('div');
      pop.id = 'applied-kpis-popover';
      pop.className = 'modal-overlay open';
      pop.setAttribute('role', 'dialog');
      pop.setAttribute('aria-modal', 'true');
      pop.innerHTML = `<div class="modal" style="max-width:520px;"><div class="modal-header"><h3 class="modal-title">KPIs applied (${appliedKpis.length})</h3><button type="button" class="btn btn-ghost btn-sm" id="akpi-close" aria-label="Close">×</button></div><div class="modal-body"><p class="text-sm text-muted mb-sm">Pinned workspace KPI definitions included as reference metadata in this analysis and chat.</p><ul style="padding-inline-start:18px;display:flex;flex-direction:column;gap:8px;">${items}</ul></div></div>`;
      document.body.appendChild(pop);
      const close = () => pop.remove();
      pop.querySelector('#akpi-close')?.addEventListener('click', close);
      pop.addEventListener('click', e => { if (e.target === pop) close(); });
      pop.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
    };
  }

  const shareBar = document.querySelector('.share-bar');
  if (shareBar) shareBar.classList.remove('hidden');

  _renderCleaningSummaryBanner(data.cleaning_report);
  const cleanBtn = document.getElementById('download-cleaned-btn');
  if (cleanBtn) {
    const canClientFallback = Boolean(data.cleaning_report && _lastSubmittedPreview && _lastSubmittedPreview.rows.length);
    cleanBtn.classList.toggle('hidden', !data.has_cleaned_csv && !canClientFallback);
  }

  const reportEl = document.getElementById('tab-report-content');
  if (reportEl && data.readme) {
    reportEl.innerHTML = window.safeMarkdown ? safeMarkdown(data.readme) : _esc(data.readme);
    reportEl.querySelectorAll('blockquote').forEach(bq => {
      if (/unverified\s*[—–-]\s*check stats|unverified numeric claims/i.test(bq.textContent || '')) {
        bq.classList.add('callout-unverified');
      }
    });
  }

  if (window.ChartsModule && data.charts) {
    window.ChartsModule.renderAll(data.charts);
  }

  if (data.column_info) renderStatsTable(data.column_info);
  if (data.anomaly_data) renderAnomalySection(data.anomaly_data);

  document.getElementById('chat-fab')?.classList.remove('hidden');
  const newSessBtn = document.getElementById('new-session-btn');
  if (newSessBtn) newSessBtn.style.display = 'inline-flex';
  document.getElementById('results-section')?.classList.add('animate-fade-up');
}

// ─── Stats Table ──────────────────────────────────────────────────────────────
function renderStatsTable(columnInfo, pulseCurrency = false) {
  const container = document.getElementById('stats-table-body');
  if (!container) return;
  container.innerHTML = '';

  const entries = Object.entries(columnInfo);
  if (entries.length === 0) {
    container.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:20px">No column data available.</td></tr>';
    return;
  }

  const useCurrency = window.CurrencyPreset && window.CurrencyPreset.get() !== 'SOURCE';
  const fadeCls = pulseCurrency ? ' currency-fade' : '';

  entries.forEach(([col, info]) => {
    const tr = document.createElement('tr');

    let numInfo;
    if (info.is_numeric) {
      const fmtCurrency = useCurrency && window.CurrencyPreset.isMonetaryColumn(col);
      const muRaw = fmtCurrency && typeof info.mean === 'number'
        ? window.CurrencyPreset.format(info.mean)
        : fmt(info.mean ?? null);
      const sigmaRaw = fmtCurrency && typeof info.std === 'number'
        ? window.CurrencyPreset.format(info.std)
        : fmt(info.std ?? null);
      const mu = _esc(muRaw);
      const sigma = _esc(sigmaRaw);
      const cls = fmtCurrency ? fadeCls : '';
      numInfo = `<span class="${cls}" style="color:var(--text-secondary);white-space:nowrap;"><bdi dir="ltr">μ=${mu}</bdi></span>&nbsp;<span class="${cls}" style="color:var(--text-muted);white-space:nowrap;"><bdi dir="ltr">σ=${sigma}</bdi></span>`;
    } else if (info.top_values && Object.keys(info.top_values).length > 0) {
      numInfo = Object.keys(info.top_values).slice(0, 3)
        .map(v => `<code style="font-size:0.74rem;padding:2px 5px;background:var(--bg-elevated);border:1px solid var(--border-subtle);border-radius:4px;white-space:nowrap;color:var(--text-secondary);">${_esc(String(v).substring(0, 20))}</code>`)
        .join(' ');
    } else {
      numInfo = '<span style="color:var(--text-muted)">categorical</span>';
    }

    const nMissing = Number(info.n_missing || 0);
    const missingCell = nMissing > 0
      ? `<span style="color:var(--accent-peach)">${_esc(fmt(nMissing))} <span style="font-size:0.72rem">(${_esc(String(info.pct_missing ?? 0))}%)</span></span>`
      : '<span style="color:var(--accent-mint);font-size:0.8rem">None</span>';

    const dtypeShort = String(info.dtype || 'unknown')
      .replace('datetime64[ns]', 'datetime')
      .replace('object', 'text')
      .replace('float64', 'float')
      .replace('int64', 'int')
      .replace('int32', 'int');
    const badgeClass = info.is_numeric ? 'badge-sky' : info.is_datetime ? 'badge-mint' : 'badge-slate';
    const safeCol = _esc(col);

    tr.innerHTML = `
      <td>
        <div class="col-name-cell" role="button" tabindex="0" data-col="${safeCol}" title="Inspect column: ${safeCol}" aria-label="Analyze column ${safeCol} with AI">
          <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
          <span>${safeCol}</span>
        </div>
      </td>
      <td><span class="badge ${badgeClass}">${_esc(dtypeShort)}</span></td>
      <td style="text-align:end;">${_esc(fmt(info.n_unique || 0))}</td>
      <td>${missingCell}</td>
      <td style="font-size:0.8rem;">${numInfo}</td>
    `;
    container.appendChild(tr);
  });

  container.querySelectorAll('.col-name-cell').forEach(el => {
    const open = () => {
      const col = el.dataset.col;
      if (col && window.ChartsModule) window.ChartsModule.openColumnModal(col);
    };
    el.addEventListener('click', open);
    el.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        open();
      }
    });
  });
}

// ─── Anomaly Section ──────────────────────────────────────────────────────────
function renderAnomalySection(anomalyData) {
  const container = document.getElementById('anomaly-summary');
  if (!container) return;

  if (anomalyData.error) {
    container.innerHTML = `<p class="text-muted">${_esc(anomalyData.error)}</p>`;
    return;
  }

  const count = Number(anomalyData.anomaly_count || 0);
  const pct = anomalyData.anomaly_pct ?? 0;
  const contam = anomalyData.contamination_used ?? '—';

  container.innerHTML = `
    <div class="anomaly-section-head">
      <h3 class="anomaly-section-title">Anomaly Detection Summary</h3>
      <button type="button" class="info-icon-btn" id="anomaly-info-btn" aria-haspopup="dialog" aria-expanded="false" aria-controls="autolysis-info-popover" title="About anomalies" aria-label="Explain Isolation Forest anomalies">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>
      </button>
    </div>
    <div class="anomaly-kpi-grid">
      <div class="anomaly-kpi">
        <div class="anomaly-kpi-val" style="color:var(--accent-danger)">${_esc(fmt(count))}</div>
        <div class="anomaly-kpi-label">Anomalies Detected</div>
      </div>
      <div class="anomaly-kpi">
        <div class="anomaly-kpi-val" style="color:var(--accent-peach)">${_esc(String(pct))}%</div>
        <div class="anomaly-kpi-label">of Dataset</div>
      </div>
      <div class="anomaly-kpi">
        <div class="anomaly-kpi-val mono" style="color:var(--accent-sky)">${_esc(String(contam))}</div>
        <div class="anomaly-kpi-label">Contamination Rate</div>
      </div>
    </div>
    <p style="color:var(--text-secondary);font-size:0.88rem;line-height:1.6;">
      <strong style="color:var(--text-primary)">Isolation Forest</strong> flags rows that deviate significantly from the normal distribution. These points are highlighted inside the <strong>Anomaly Detection</strong> chart under the Charts tab.
    </p>
  `;
  container.querySelector('#anomaly-info-btn')?.addEventListener('click', e => {
    e.stopPropagation();
    window.InfoPopover?.toggle('anomalies', e.currentTarget);
  });
}

// ─── Tab & Section Management ─────────────────────────────────────────────────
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
  document.querySelectorAll('[data-panel]').forEach(p => {
    p.classList.toggle('active', p.dataset.panel === tabId);
  });
}

function setSection(name) {
  ['hero', 'progress', 'results'].forEach(s => {
    const el = document.getElementById(`${s}-section`);
    if (el) el.classList.toggle('hidden', s !== name);
  });
  const proofStrip = document.getElementById('proof-strip');
  if (proofStrip) proofStrip.classList.toggle('hidden', name !== 'hero');
}

// ─── New Session ──────────────────────────────────────────────────────────────
function startNewSession() {
  if (!confirm('Clear current analysis and start fresh?')) return;
  closePayloadModal(false);
  closeBadgeModal(false);
  sessionStorage.removeItem('autolysis_result');
  currentJobId = null;
  window.currentJobId = null;
  currentShareToken = null;
  currentResults = null;
  _lastSubmittedPreview = null;
  _lastSubmittedFile = null;
  if (window.AUTOLYSIS_CONFIG) window.AUTOLYSIS_CONFIG.unbrandedExports = false;
  if (window.CurrencyPreset?.set) window.CurrencyPreset.set('SOURCE');
  _setExportMenuOpen(false);
  clearInterval(pollInterval);
  document.getElementById('chat-fab')?.classList.add('hidden');
  document.getElementById('open-badge-btn')?.classList.add('hidden');
  const newSessBtn = document.getElementById('new-session-btn');
  if (newSessBtn) newSessBtn.style.display = 'none';
  if (window.ChatModule) window.ChatModule.reset();
  if (window.history?.replaceState) window.history.replaceState(null, '', '/');
  setSection('hero');
}

// ─── Share & Exports ──────────────────────────────────────────────────────────
async function copyShareLink() {
  const input = document.getElementById('share-url-input');
  if (!input || !input.value) return toast('warning', 'No share link yet', 'Run analysis first.');
  const ok = await _copyString(input.value);
  if (ok) toast('success', 'Link copied!', 'Share it with your team.');
  else toast('error', 'Copy failed', 'Select and copy the link manually.');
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

// ─── Export Menu Controller (Phase 2) ─────────────────────────────────────────
function _getExportMenuItems() {
  const menu = document.getElementById('export-menu-dropdown');
  if (!menu) return [];
  return Array.from(menu.querySelectorAll('[role="menuitem"]'))
    .filter(el => !el.classList.contains('hidden') && !el.disabled);
}

function _setExportMenuOpen(open, restoreFocus = false) {
  const btn = document.getElementById('export-menu-btn');
  const menu = document.getElementById('export-menu-dropdown');
  if (!btn || !menu) return;
  menu.classList.toggle('hidden', !open);
  btn.setAttribute('aria-expanded', open ? 'true' : 'false');
  if (restoreFocus) btn.focus();
}

function initExportMenu() {
  const wrap = document.getElementById('export-menu-wrap');
  const btn = document.getElementById('export-menu-btn');
  const menu = document.getElementById('export-menu-dropdown');
  if (!wrap || !btn || !menu) return;

  btn.addEventListener('click', e => {
    e.stopPropagation();
    const isClosed = menu.classList.contains('hidden');
    _setExportMenuOpen(isClosed);
    if (isClosed) _getExportMenuItems()[0]?.focus();
  });

  btn.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      _setExportMenuOpen(true);
      _getExportMenuItems()[0]?.focus();
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      _setExportMenuOpen(true);
      const items = _getExportMenuItems();
      items[items.length - 1]?.focus();
    } else if (e.key === 'Escape') {
      _setExportMenuOpen(false);
    }
  });

  menu.addEventListener('keydown', e => {
    const items = _getExportMenuItems();
    const idx = items.indexOf(document.activeElement);
    if (e.key === 'Escape') {
      e.preventDefault();
      _setExportMenuOpen(false, true);
    } else if (e.key === 'ArrowDown' && items.length) {
      e.preventDefault();
      items[(idx + 1) % items.length].focus();
    } else if (e.key === 'ArrowUp' && items.length) {
      e.preventDefault();
      items[(idx - 1 + items.length) % items.length].focus();
    } else if (e.key === 'Home' && items.length) {
      e.preventDefault();
      items[0].focus();
    } else if (e.key === 'End' && items.length) {
      e.preventDefault();
      items[items.length - 1].focus();
    } else if (e.key === 'Tab') {
      _setExportMenuOpen(false);
    }
  });

  document.addEventListener('click', e => {
    if (!wrap.contains(e.target)) _setExportMenuOpen(false);
  });
}

function _renderCleaningSummaryBanner(cr) {
  const cleanBanner = document.getElementById('cleaning-summary-banner');
  if (!cleanBanner) return;
  if (!cr || (!cr.actions?.length && !cr.rule_results?.length && cr.rows_before === undefined)) {
    cleanBanner.classList.add('hidden');
    cleanBanner.innerHTML = '';
    return;
  }
  const hasRules = Array.isArray(cr.rule_results) && cr.rule_results.length > 0;
  let bodyHtml = '';
  if (hasRules) {
    const ruleCards = cr.rule_results.map(r => {
      const enabled = Boolean(r.enabled);
      const badgeText = enabled ? 'ON' : 'OFF';
      const label = _esc(_ruleLabel(r.rule));
      const summary = _esc(r.summary || '');
      const rowDelta = (r.rows_before !== r.rows_after)
        ? ` · ${_esc(String(r.rows_before))}→${_esc(String(r.rows_after))} rows`
        : '';
      const nullDelta = (r.nulls_before !== r.nulls_after)
        ? ` · ${_esc(String(r.nulls_before))}→${_esc(String(r.nulls_after))} nulls`
        : '';
      return `
        <div class="cleaning-rule-result-row">
          <span class="cleaning-rule-badge${enabled ? ' on' : ''}">${badgeText}</span>
          <div style="min-width:0;">
            <div style="font-weight:600;color:var(--text-primary);">${label}</div>
            <div style="color:var(--text-muted);font-size:0.74rem;overflow-wrap:anywhere;">${summary}${rowDelta}${nullDelta}</div>
          </div>
        </div>`;
    }).join('');
    bodyHtml = `
      <div style="margin-top:8px;font-size:0.76rem;color:var(--text-muted);font-weight:600;">${_esc(_t('clean_per_rule_heading', 'Per-rule results'))}</div>
      <div class="cleaning-rule-results">${ruleCards}</div>`;
  } else if ((cr.actions || []).length) {
    bodyHtml = `<ul style="margin:6px 0 0 18px;font-size:0.82rem;color:var(--text-secondary);">${cr.actions.map(a => `<li>${_esc(a)}</li>`).join('')}</ul>`;
  } else {
    bodyHtml = '<p style="margin:4px 0 0;font-size:0.82rem;color:var(--text-secondary);">No missing values, near-empty columns, or duplicate rows required changes.</p>';
  }

  cleanBanner.innerHTML = `
    <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
      <div>
        <strong style="color:var(--accent-mint);font-size:0.88rem;">Auto-Cleaning Summary</strong>
        <span style="margin-inline-start:10px;font-size:0.8rem;color:var(--text-secondary);font-variant-numeric:tabular-nums;">
          ${_esc(_t('clean_diff_rows', 'Rows'))}: ${_esc(fmt(cr.rows_before ?? null))} → ${_esc(fmt(cr.rows_after ?? null))}
          · ${_esc(_t('clean_diff_cols', 'Cols'))}: ${_esc(String(cr.cols_before ?? '—'))} → ${_esc(String(cr.cols_after ?? '—'))}
        </span>
      </div>
    </div>
    ${bodyHtml}`;
  cleanBanner.classList.remove('hidden');
}

let _pdfBusy = false;

async function downloadPDF() {
  _setExportMenuOpen(false);
  if (_pdfBusy) return;
  if (!currentResults && !currentJobId) return toast('warning', 'No report yet', 'Run analysis first.');

  const menuBtn = document.getElementById('export-menu-btn');
  const labelSpan = menuBtn?.querySelector('span[data-i18n="export_menu_btn"]');
  _pdfBusy = true;
  if (menuBtn) menuBtn.disabled = true;
  if (labelSpan) labelSpan.textContent = 'Exporting…';

  try {
    if (window.ExportModule?.exportChartPdf) {
      const stats = await ExportModule.exportChartPdf({
        results: currentResults,
        jobId: currentJobId,
        authFetch: _authFetch,
      });
      if (stats.mode === 'server') {
        toast('success', 'PDF downloaded!', 'Generated via server fallback.');
      } else {
        const chartNote = stats.chartsFailed
          ? `${stats.chartsEmbedded} chart(s) embedded (${stats.chartsFailed} skipped) · ${(stats.durationMs / 1000).toFixed(1)}s`
          : `${stats.chartsEmbedded} chart(s) embedded · ${(stats.durationMs / 1000).toFixed(1)}s`;
        toast('success', 'PDF downloaded!', chartNote);
      }
      return;
    }
    await downloadServerPDF();
  } catch (err) {
    toast('error', 'PDF generation failed', err.message);
  } finally {
    _pdfBusy = false;
    if (menuBtn) menuBtn.disabled = false;
    if (labelSpan) labelSpan.textContent = _t('export_menu_btn', 'Export');
  }
}

async function downloadServerPDF() {
  _setExportMenuOpen(false);
  if (!currentJobId) return toast('warning', 'No report yet', 'Run analysis first.');
  const btn = document.getElementById('export-server-pdf-btn');
  if (btn) btn.disabled = true;
  try {
    const res = await _authFetch(`/export/pdf/${encodeURIComponent(currentJobId)}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: 'PDF generation failed' }));
      throw new Error(_formatHttpError(res, err, 'PDF generation failed'));
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const filename = (currentResults?.filename || 'report').replace(/\.[^/.]+$/, '');
    a.href = url;
    a.download = `autolysis_${filename}.pdf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    toast('success', 'Server PDF downloaded!', 'Executive report saved.');
  } catch (err) {
    toast('error', 'Server PDF failed', err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function exportExecutivePPTX() {
  _setExportMenuOpen(false);
  if (!currentResults) return toast('warning', 'No report yet', 'Run analysis first.');
  const btn = document.getElementById('export-pptx-btn');
  if (btn) btn.disabled = true;
  try {
    toast('info', 'Building .pptx deck…', 'Lazy-loading PptxGenJS in your browser (0 bytes server RAM).', 2500);
    const res = await window.PptxExportModule.exportPptxDeck(currentResults);
    toast('success', 'Executive deck downloaded!', `${res.slides} slides generated client-side.`);
  } catch (err) {
    toast('error', 'PPTX export failed', err.message || 'Could not generate PowerPoint deck.');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function exportStandaloneHtml() {
  _setExportMenuOpen(false);
  if (!currentResults) return toast('warning', 'No report yet', 'Run analysis first.');
  try {
    ExportModule.exportStandaloneHtml({ results: currentResults });
    toast('success', 'HTML report downloaded!', 'Open it anytime — works offline for tables & narrative.');
  } catch (err) {
    toast('error', 'HTML export failed', err.message);
  }
}

async function downloadCodeRecipe(format) {
  _setExportMenuOpen(false);
  if (!currentJobId) return toast('warning', 'No report yet', 'Run analysis first.');
  const btnId = format === 'py' ? 'export-py-btn' : format === 'ipynb' ? 'export-ipynb-btn' : 'export-sql-btn';
  const btn = document.getElementById(btnId);
  if (btn) btn.disabled = true;
  try {
    await ExportModule.downloadRecipe({
      jobId: currentJobId,
      format,
      filename: currentResults?.filename,
      authFetch: _authFetch,
    });
    toast('success', `Exported .${format} recipe`, 'Deterministic, reproducible code (0 LLM tokens).');
  } catch (err) {
    toast('error', 'Recipe export failed', err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function downloadCleanedCSV() {
  _setExportMenuOpen(false);
  if (!currentJobId && !_lastSubmittedPreview?.rows?.length) {
    return toast('warning', 'No dataset yet', 'Run analysis with Auto-clean enabled first.');
  }
  const btn = document.getElementById('download-cleaned-btn');
  if (btn) btn.disabled = true;
  try {
    if (currentResults?.has_cleaned_csv && currentJobId) {
      const res = await _authFetch(`/export/cleaned/${encodeURIComponent(currentJobId)}`);
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: 'Cleaned CSV unavailable' }));
        throw new Error(_formatHttpError(res, err, 'Cleaned CSV unavailable'));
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
      return;
    }
    if (_lastSubmittedPreview?.rows?.length && window.ExportModule?.downloadClientCleanedCsv) {
      const res = ExportModule.downloadClientCleanedCsv(_lastSubmittedPreview);
      toast('info', 'Cleaned preview CSV exported', `Server CSV buffer unavailable — saved ${res.rowsAfter} sanitized preview row(s).`);
      return;
    }
    throw new Error('Cleaned CSV is not available for this job.');
  } catch (err) {
    if (_lastSubmittedPreview?.rows?.length && window.ExportModule?.downloadClientCleanedCsv) {
      const res = ExportModule.downloadClientCleanedCsv(_lastSubmittedPreview);
      toast('warning', 'Used local preview fallback', `Saved ${res.rowsAfter} sanitized preview row(s).`);
    } else {
      toast('error', 'Export failed', err.message);
    }
  } finally {
    if (btn) btn.disabled = false;
  }
}

function fmt(val) {
  if (val === null || val === undefined) return '\u2014';
  if (typeof val === 'number') {
    if (Number.isNaN(val) || !Number.isFinite(val)) return '\u2014';
    return window.I18N
      ? I18N.formatNumber(val, { maximumFractionDigits: 3 })
      : val.toLocaleString(undefined, { maximumFractionDigits: 3 });
  }
  return String(val);
}

// Public globals
window.startNewSession = startNewSession;
window.copyShareLink = copyShareLink;
window.shareReport = shareReport;
window.downloadPDF = downloadPDF;
window.downloadServerPDF = downloadServerPDF;
window.exportStandaloneHtml = exportStandaloneHtml;
window.downloadCodeRecipe = downloadCodeRecipe;
window.downloadCleanedCSV = downloadCleanedCSV;
window.loadSampleDataset = loadSampleDataset;
window.switchTab = switchTab;
window.cancelCurrentJob = cancelCurrentJob;
window.dismissSchemaPreview = dismissSchemaPreview;
window.confirmSchemaAndSubmit = confirmSchemaAndSubmit;
window.openPayloadModal = openPayloadModal;
window.closePayloadModal = closePayloadModal;
window.copyPayloadJson = copyPayloadJson;
window.openBadgeModal = openBadgeModal;
window.closeBadgeModal = closeBadgeModal;
window.copyBadgeSnippet = copyBadgeSnippet;
window.AutolysisLocalData = {
  getLocalFile: () => _lastSubmittedFile || _selectedFile || null,
  getPreviewSnapshot: () => _lastSubmittedPreview || null,
  getColumnInfo: () => currentResults?.column_info || {},
  getFilename: () => currentResults?.filename || _lastSubmittedFile?.name || '',
  submitJoinedFile: file => {
    if (!file) return;
    dismissSchemaPreview();
    _previewFile(file, false);
  },
};
