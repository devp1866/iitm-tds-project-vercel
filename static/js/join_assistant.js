/**
 * static/js/join_assistant.js — Autolysis v2 (Phase 3)
 * Client-side multi-file (2–3 files) join assistant powered by lazy DuckDB-WASM.
 *
 * No raw files leave the browser until the user explicitly clicks
 * "Analyze Joined Data". "Query in Local SQL" runs 100% locally.
 */
(function () {
  'use strict';

  const MAX_FILES = 3;
  const XLSX_MAX_MB = 10;
  const REQUEST_TIMEOUT_MS = 15000;
  const ALLOWED_EXT_RE = /\.(csv|tsv|json|parquet|xlsx)$/i;
  let _pendingXlsx = null; // { file, sheets: string[] }

  let _entries = []; // [{ tableName, filename, sizeBytes, rowCount, columns }]
  let _joinType = 'LEFT';
  let _lastPreview = null;
  let _candidates = [];
  let _activeTab = 'single';
  let _busy = false;
  let _bound = false;

  function _esc(val) {
    if (window.escapeHtml) return window.escapeHtml(val);
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function _jt(key, fallback) {
    if (window.I18N?.t) {
      const v = I18N.t(key);
      if (v && v !== key) return v;
    }
    return fallback;
  }

  function _setNotice(kind, text) {
    const el = document.getElementById('join-wasm-notice');
    if (!el) return;
    if (!text) {
      el.classList.add('hidden');
      el.textContent = '';
      return;
    }
    el.className = `wasm-notice wasm-notice-${kind}`;
    el.textContent = text;
    el.classList.remove('hidden');
  }

  function _setActionButtons(enabled) {
    const qBtn = document.getElementById('join-query-sql-btn');
    const aBtn = document.getElementById('join-analyze-btn');
    if (qBtn) qBtn.disabled = !enabled || _busy;
    if (aBtn) aBtn.disabled = !enabled || _busy;
  }

  function setPreviewTab(tab) {
    _activeTab = tab === 'join' ? 'join' : 'single';
    const singleTab = document.getElementById('preview-tab-single');
    const joinTab = document.getElementById('preview-tab-join');
    const singlePane = document.getElementById('preview-single-pane');
    const joinPane = document.getElementById('join-assistant-panel');
    const modal = document.querySelector('#schema-preview-overlay .modal');
    const confirmBtn = document.getElementById('schema-confirm-btn');

    if (singleTab) {
      singleTab.classList.toggle('active', _activeTab === 'single');
      singleTab.setAttribute('aria-selected', String(_activeTab === 'single'));
    }
    if (joinTab) {
      joinTab.classList.toggle('active', _activeTab === 'join');
      joinTab.setAttribute('aria-selected', String(_activeTab === 'join'));
    }
    if (singlePane) singlePane.classList.toggle('hidden', _activeTab !== 'single');
    if (joinPane) joinPane.classList.toggle('hidden', _activeTab !== 'join');
    if (modal) modal.classList.toggle('modal-join-wide', _activeTab === 'join');
    if (confirmBtn) confirmBtn.classList.toggle('hidden', _activeTab === 'join');

    if (_activeTab === 'join') {
      _bindEvents();
      const support = window.DuckDBClient?.checkSupport?.();
      if (support && !support.supported) {
        _setNotice('warn', `${_jt('sql_wasm_unsupported', 'WebAssembly is unavailable in this browser.')} ${(support.reasons || []).join(' ')}`);
      } else if (support?.constrained) {
        _setNotice('warn', `${_jt('sql_constrained_warn', 'Low-memory or slow network detected')}: ${(support.reasons || []).join(' ')} First use downloads ${support.wasmSizeNote}.`);
      } else if (!_entries.length) {
        _setNotice('info', _jt('sql_wasm_size_note', 'Adding files loads ~5.0 MB DuckDB-WASM locally (cached). 0 raw rows are uploaded.'));
      }
    }
  }

  function open() {
    const overlay = document.getElementById('schema-preview-overlay');
    const fileInfo = document.getElementById('schema-file-info');
    if (!overlay) return;
    if (fileInfo) fileInfo.textContent = _jt('join_modal_subtitle', 'In-browser DuckDB-WASM join (2–3 files)');
    overlay.classList.remove('hidden');
    overlay.classList.add('open');
    window.ModalFocus?.open(overlay, {
      onClose: () => window.dismissSchemaPreview?.(),
    });
    setPreviewTab('join');
  }

  function _authFetch(url, options = {}) {
    const fn = window.AuthModule?.authenticatedFetch
      ? AuthModule.authenticatedFetch.bind(AuthModule)
      : fetch;
    return fn(url, options);
  }

  async function _fetchWithTimeout(url, options = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), REQUEST_TIMEOUT_MS);
    try {
      return await _authFetch(url, { ...options, signal: ctrl.signal });
    } finally {
      clearTimeout(timer);
    }
  }

  function _safeNamePart(raw, fallback = 'sheet') {
    const cleaned = String(raw || fallback).replace(/[\\/:*?"<>|]+/g, '_').trim();
    return cleaned.slice(0, 64) || fallback;
  }

  function _closeXlsxPicker() {
    _pendingXlsx = null;
    const picker = document.getElementById('join-xlsx-picker');
    if (!picker) return;
    picker.classList.add('hidden');
    picker.innerHTML = '';
  }

  function _renderXlsxPicker(file, sheets) {
    const picker = document.getElementById('join-xlsx-picker');
    if (!picker) return;
    const remaining = Math.max(0, MAX_FILES - _entries.length);
    _pendingXlsx = { file, sheets };

    picker.innerHTML = '';
    const head = document.createElement('div');
    head.className = 'join-xlsx-head';
    const title = document.createElement('strong');
    title.textContent = `${_jt('join_xlsx_pick_title', 'Select Excel sheets to add')}: ${file.name}`;
    const limit = document.createElement('span');
    limit.className = 'join-xlsx-limit';
    limit.textContent = `${_jt('join_xlsx_pick_limit', 'Slots remaining')}: ${remaining}`;
    head.appendChild(title);
    head.appendChild(limit);

    const note = document.createElement('p');
    note.className = 'join-xlsx-note';
    note.textContent = _jt(
      'join_xlsx_privacy_note',
      'XLSX sheet extraction uses /preview/xlsx on the server temporarily (deleted immediately). CSV, TSV, JSON, and Parquet stay 100% in your browser.'
    );

    const list = document.createElement('div');
    list.className = 'join-xlsx-list';
    const boxes = [];
    sheets.forEach((sheetName, idx) => {
      const label = document.createElement('label');
      label.className = 'join-xlsx-sheet-chip';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.value = sheetName;
      cb.checked = idx < Math.min(remaining, sheets.length);
      const text = document.createElement('span');
      text.textContent = sheetName;
      label.appendChild(cb);
      label.appendChild(text);
      list.appendChild(label);
      boxes.push(cb);
    });

    const actions = document.createElement('div');
    actions.className = 'join-xlsx-actions';
    const addBtn = document.createElement('button');
    addBtn.type = 'button';
    addBtn.className = 'btn btn-primary btn-sm';
    addBtn.textContent = _jt('join_xlsx_add_btn', 'Add selected sheets');
    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.className = 'btn btn-ghost btn-sm';
    cancelBtn.textContent = _jt('join_xlsx_cancel_btn', 'Cancel');

    const syncChecks = () => {
      const checked = boxes.filter(b => b.checked);
      boxes.forEach(b => { b.disabled = !b.checked && checked.length >= remaining; });
      addBtn.disabled = _busy || checked.length === 0 || remaining === 0;
    };
    boxes.forEach(b => b.addEventListener('change', syncChecks));
    cancelBtn.addEventListener('click', _closeXlsxPicker);
    addBtn.addEventListener('click', async () => {
      const selected = boxes.filter(b => b.checked).map(b => b.value);
      if (!selected.length) return;
      _busy = true;
      syncChecks();
      addBtn.textContent = _jt('join_xlsx_adding', 'Adding sheets…');
      try {
        const stem = _safeNamePart(file.name.replace(/\.xlsx$/i, ''), 'workbook');
        for (const sheetName of selected) {
          const fd = new FormData();
          fd.append('file', file);
          fd.append('sheet_name', sheetName);
          const resp = await _fetchWithTimeout('/preview/xlsx/csv', { method: 'POST', body: fd });
          if (resp.status === 401) {
            _setNotice('warn', _jt('join_xlsx_guest_msg', 'Sign in to extract Excel worksheets for joining.'));
            window.AuthModule?.open?.(_jt('join_xlsx_guest_msg', 'Sign in to extract Excel worksheets for joining.'));
            return;
          }
          if (!resp.ok) {
            let errMsg = `HTTP ${resp.status}`;
            try {
              const j = await resp.json();
              if (j?.error) errMsg = j.error;
            } catch {}
            throw new Error(errMsg);
          }
          const csvBlob = await resp.blob();
          const outName = `${stem}__${_safeNamePart(sheetName)}.csv`;
          const csvFile = new File([csvBlob], outName, { type: 'text/csv' });
          const tableName = _uniqueTableName(outName);
          const info = await DuckDBClient.registerFile(tableName, csvFile, msg => _setNotice('info', String(msg)));
          _entries.push({
            tableName: info.name,
            filename: `${file.name} [${sheetName}]`,
            sizeBytes: csvFile.size,
            rowCount: info.rowCount,
            columns: info.columns,
          });
        }
        _closeXlsxPicker();
        _renderFilesList();
        _syncTableSelectors();
        _setNotice('ok', _entries.length >= 2
          ? `${_entries.length} tables loaded locally. Review join keys & fan-out warning below.`
          : 'Loaded 1 sheet. Add at least 1 more file or sheet to configure a join.');
        if (_entries.length >= 2) await _detectAndPreview();
      } catch (err) {
        _setNotice('warn', `${_jt('join_xlsx_error', 'Could not extract Excel sheets')}: ${err.message || err}`);
      } finally {
        _busy = false;
        addBtn.textContent = _jt('join_xlsx_add_btn', 'Add selected sheets');
        syncChecks();
        _setActionButtons(Boolean(_lastPreview));
      }
    });

    picker.onkeydown = e => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        _closeXlsxPicker();
      }
    };

    actions.appendChild(addBtn);
    actions.appendChild(cancelBtn);
    picker.appendChild(head);
    picker.appendChild(note);
    picker.appendChild(list);
    picker.appendChild(actions);
    picker.classList.remove('hidden');
    syncChecks();
    (boxes[0] || cancelBtn).focus();
  }

  async function _handleXlsxFile(file) {
    if (file.size > XLSX_MAX_MB * 1024 * 1024) {
      _setNotice('warn', _jt('join_xlsx_too_large', `Excel file exceeds the ${XLSX_MAX_MB} MB preview limit. Export target sheets to CSV instead.`));
      return;
    }
    if (window.AUTOLYSIS_CONFIG?.requireAuth && !window.AuthModule?.getUser?.()) {
      const msg = _jt('join_xlsx_guest_msg', 'Sign in to extract Excel worksheets for multi-sheet joining (or export sheets to CSV to stay 100% local).');
      _setNotice('warn', msg);
      window.AuthModule?.open?.(msg);
      return;
    }
    _setNotice('info', _jt('join_xlsx_loading', `Scanning worksheets in "${file.name}"…`));
    const fd = new FormData();
    fd.append('file', file);
    const resp = await _fetchWithTimeout('/preview/xlsx', { method: 'POST', body: fd });
    if (resp.status === 401) {
      const msg = _jt('join_xlsx_guest_msg', 'Sign in to extract Excel worksheets for multi-sheet joining.');
      _setNotice('warn', msg);
      window.AuthModule?.open?.(msg);
      return;
    }
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data?.error || `HTTP ${resp.status}`);
    }
    const sheets = Array.isArray(data.sheets) ? data.sheets : [];
    if (!sheets.length) {
      _setNotice('warn', _jt('join_xlsx_empty', 'This Excel workbook contains no readable worksheets.'));
      return;
    }
    _setNotice('info', _jt('join_xlsx_privacy_note', 'Choose worksheets below to register locally in DuckDB-WASM.'));
    _renderXlsxPicker(file, sheets);
  }

  function _uniqueTableName(filename) {
    const base = window.DuckDBClient?.sanitizeTableName
      ? DuckDBClient.sanitizeTableName(filename, 'table')
      : 'table';
    const used = new Set(_entries.map(e => e.tableName));
    if (!used.has(base)) return base;
    let i = 2;
    while (used.has(`${base}_${i}`)) i += 1;
    return `${base}_${i}`;
  }

  async function _addFiles(fileList) {
    const incoming = Array.from(fileList || []);
    if (!incoming.length) return;
    if (!window.DuckDBClient) {
      _setNotice('warn', 'Local SQL engine script is unavailable.');
      return;
    }
    const support = DuckDBClient.checkSupport();
    if (!support.supported) {
      _setNotice('warn', _jt('sql_wasm_unsupported', 'WebAssembly is unavailable in this browser.'));
      return;
    }
    if (_entries.length >= MAX_FILES) {
      _setNotice('warn', `You can join up to ${MAX_FILES} files at a time. Remove one before adding another.`);
      return;
    }

    _busy = true;
    _setActionButtons(false);
    try {
      for (const file of incoming) {
        if (!ALLOWED_EXT_RE.test(file.name)) {
          _setNotice('warn', `Skipped "${file.name}". Supported formats: CSV, TSV, JSON, Parquet, XLSX.`);
          continue;
        }
        if (/\.xlsx$/i.test(file.name)) {
          await _handleXlsxFile(file);
          continue;
        }
        if (_entries.length >= MAX_FILES) {
          _setNotice('warn', `Reached the ${MAX_FILES}-table join limit. Remove one to add more.`);
          break;
        }
        const tableName = _uniqueTableName(file.name);
        _setNotice('info', `Loading "${file.name}" into DuckDB-WASM…`);
        const info = await DuckDBClient.registerFile(tableName, file, msg => _setNotice('info', String(msg)));
        _entries.push({
          tableName: info.name,
          filename: file.name,
          sizeBytes: file.size,
          rowCount: info.rowCount,
          columns: info.columns,
        });
      }
      if (!_pendingXlsx) {
        _setNotice('ok', _entries.length >= 2
          ? `${_entries.length} tables loaded locally. Review join keys & fan-out warning below.`
          : `Loaded 1 table. Add at least 1 more file to configure a join.`);
      }
      _renderFilesList();
      _syncTableSelectors();
      if (_entries.length >= 2) {
        await _detectAndPreview();
      }
    } catch (err) {
      _setNotice('warn', `Could not load file: ${err.message || err}`);
    } finally {
      _busy = false;
      _setActionButtons(Boolean(_lastPreview));
    }
  }

  function _removeTable(tableName) {
    _entries = _entries.filter(e => e.tableName !== tableName);
    window.DuckDBClient?.dropTable?.(tableName);
    _lastPreview = null;
    _candidates = [];
    _renderFilesList();
    _syncTableSelectors();
    if (_entries.length < 2) {
      document.getElementById('join-controls')?.classList.add('hidden');
      _setActionButtons(false);
    } else {
      _detectAndPreview();
    }
  }

  function _renderFilesList() {
    const list = document.getElementById('join-files-list');
    if (!list) return;
    list.innerHTML = '';
    for (const entry of _entries) {
      const chip = document.createElement('div');
      chip.className = 'join-file-chip';
      const nameEl = document.createElement('span');
      nameEl.className = 'join-file-chip-name';
      nameEl.textContent = entry.filename;
      nameEl.title = entry.filename;
      const metaEl = document.createElement('span');
      metaEl.className = 'join-file-chip-meta';
      metaEl.textContent = `${entry.rowCount.toLocaleString()} rows · ${entry.columns.length} cols`;
      const rmBtn = document.createElement('button');
      rmBtn.type = 'button';
      rmBtn.className = 'join-file-remove';
      rmBtn.setAttribute('aria-label', `Remove ${entry.filename}`);
      rmBtn.textContent = '×';
      rmBtn.addEventListener('click', () => _removeTable(entry.tableName));
      chip.appendChild(nameEl);
      chip.appendChild(metaEl);
      chip.appendChild(rmBtn);
      list.appendChild(chip);
    }
  }

  function _fillSelect(selectEl, options, preferredVal = '') {
    if (!selectEl) return;
    selectEl.innerHTML = '';
    for (const opt of options) {
      const o = document.createElement('option');
      o.value = opt.value;
      o.textContent = opt.label;
      selectEl.appendChild(o);
    }
    if (preferredVal && options.some(o => o.value === preferredVal)) {
      selectEl.value = preferredVal;
    }
  }

  function _syncTableSelectors() {
    const controls = document.getElementById('join-controls');
    if (!controls) return;
    if (_entries.length < 2) {
      controls.classList.add('hidden');
      return;
    }
    controls.classList.remove('hidden');

    const leftSel = document.getElementById('join-left-table');
    const rightSel = document.getElementById('join-right-table');
    const opts = _entries.map(e => ({ value: e.tableName, label: `${e.filename} (${e.rowCount} rows)` }));
    const prevLeft = leftSel?.value || _entries[0].tableName;
    const prevRight = rightSel?.value || _entries[1].tableName;
    _fillSelect(leftSel, opts, _entries.some(e => e.tableName === prevLeft) ? prevLeft : _entries[0].tableName);
    let targetRight = _entries.some(e => e.tableName === prevRight) ? prevRight : _entries[1].tableName;
    if (targetRight === leftSel.value) {
      targetRight = (_entries.find(e => e.tableName !== leftSel.value) || _entries[0]).tableName;
    }
    _fillSelect(rightSel, opts, targetRight);
    _syncKeySelectors();
  }

  function _syncKeySelectors(preferredLeftKey = '', preferredRightKey = '') {
    const leftTbl = document.getElementById('join-left-table')?.value;
    const rightTbl = document.getElementById('join-right-table')?.value;
    const leftEntry = _entries.find(e => e.tableName === leftTbl);
    const rightEntry = _entries.find(e => e.tableName === rightTbl);
    if (!leftEntry || !rightEntry) return;
    _fillSelect(
      document.getElementById('join-left-key'),
      leftEntry.columns.map(c => ({ value: c.name, label: `${c.name} (${c.type})` })),
      preferredLeftKey || leftEntry.columns[0]?.name || ''
    );
    _fillSelect(
      document.getElementById('join-right-key'),
      rightEntry.columns.map(c => ({ value: c.name, label: `${c.name} (${c.type})` })),
      preferredRightKey || rightEntry.columns[0]?.name || ''
    );
  }

  function _renderCandidates(candidates) {
    const wrap = document.getElementById('join-candidates-wrap');
    const list = document.getElementById('join-candidates-list');
    if (!wrap || !list) return;
    list.innerHTML = '';
    if (!candidates.length) {
      wrap.classList.add('hidden');
      return;
    }
    wrap.classList.remove('hidden');
    const curL = document.getElementById('join-left-key')?.value;
    const curR = document.getElementById('join-right-key')?.value;
    candidates.forEach(c => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'join-candidate-pill' + (c.leftKey === curL && c.rightKey === curR ? ' active' : '');
      btn.textContent = `${c.leftKey} = ${c.rightKey} · ${c.overlapPct}%`;
      btn.addEventListener('click', () => {
        const lk = document.getElementById('join-left-key');
        const rk = document.getElementById('join-right-key');
        if (lk) lk.value = c.leftKey;
        if (rk) rk.value = c.rightKey;
        _renderCandidates(candidates);
        _runPreview();
      });
      list.appendChild(btn);
    });
  }

  async function _detectAndPreview() {
    const leftTable = document.getElementById('join-left-table')?.value;
    const rightTable = document.getElementById('join-right-table')?.value;
    if (!leftTable || !rightTable || leftTable === rightTable) {
      _setActionButtons(false);
      return;
    }
    _candidates = await DuckDBClient.detectJoinCandidates(leftTable, rightTable);
    if (_candidates.length) {
      _syncKeySelectors(_candidates[0].leftKey, _candidates[0].rightKey);
    } else {
      _syncKeySelectors();
    }
    _renderCandidates(_candidates);
    await _runPreview();
  }

  async function _runPreview() {
    const leftTable = document.getElementById('join-left-table')?.value;
    const rightTable = document.getElementById('join-right-table')?.value;
    const leftKey = document.getElementById('join-left-key')?.value;
    const rightKey = document.getElementById('join-right-key')?.value;
    if (!leftTable || !rightTable || !leftKey || !rightKey || leftTable === rightTable) {
      _setActionButtons(false);
      return;
    }

    const fanoutEl = document.getElementById('join-fanout-alert');
    const kpiEl = document.getElementById('join-preview-kpis');
    const tableWrap = document.getElementById('join-preview-table-wrap');
    _setActionButtons(false);

    try {
      const p = await DuckDBClient.previewJoin({
        leftTable,
        rightTable,
        leftKey,
        rightKey,
        joinType: _joinType,
        sampleLimit: 20,
      });
      _lastPreview = p;

      if (fanoutEl) {
        if (p.fanOutWarning) {
          fanoutEl.textContent = `Fan-out / duplicate-key warning: ${p.joinedRows.toLocaleString()} joined rows (${p.multiplier}x max input). Duplicates — left key: ${p.leftDuplicates.toLocaleString()}, right key: ${p.rightDuplicates.toLocaleString()}. Consider deduplicating keys or switching join type.`;
          fanoutEl.classList.remove('hidden');
        } else {
          fanoutEl.classList.add('hidden');
          fanoutEl.textContent = '';
        }
      }

      if (kpiEl) {
        kpiEl.innerHTML = [
          { v: p.leftRows.toLocaleString(), l: _jt('join_kpi_left', 'Left rows') },
          { v: p.rightRows.toLocaleString(), l: _jt('join_kpi_right', 'Right rows') },
          { v: p.joinedRows.toLocaleString(), l: _jt('join_kpi_joined', 'Joined rows') },
          { v: `${p.multiplier}×`, l: _jt('join_kpi_mult', 'Row multiplier') },
        ].map(k => `<div class="join-kpi"><div class="join-kpi-val">${_esc(k.v)}</div><div class="join-kpi-label">${_esc(k.l)}</div></div>`).join('');
        kpiEl.classList.remove('hidden');
      }

      if (tableWrap) {
        const ths = p.columns.map(c => `<th>${_esc(c)}</th>`).join('');
        const trs = p.sampleRows.map(row =>
          `<tr>${p.columns.map(c => `<td>${_esc(row[c] === null || row[c] === undefined ? '—' : String(row[c]))}</td>`).join('')}</tr>`
        ).join('');
        tableWrap.innerHTML = `<table class="sql-result-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
        tableWrap.classList.remove('hidden');
      }

      _setActionButtons(true);
    } catch (err) {
      _lastPreview = null;
      _setNotice('warn', `Join preview failed: ${err.message || err}`);
      _setActionButtons(false);
    }
  }

  async function _queryInLocalSql() {
    if (!_lastPreview || _busy) return;
    _busy = true;
    _setActionButtons(false);
    try {
      const { table } = await DuckDBClient.materializeJoinedTable({
        leftTable: _lastPreview.leftTable,
        rightTable: _lastPreview.rightTable,
        leftKey: _lastPreview.leftKey,
        rightKey: _lastPreview.rightKey,
        joinType: _lastPreview.joinType,
        targetTable: 'joined_dataset',
      });
      window.dismissSchemaPreview?.();
      document.getElementById('chat-fab')?.classList.remove('hidden');
      const drawer = document.getElementById('chat-drawer');
      if (drawer && !drawer.classList.contains('open')) window.ChatModule?.toggleDrawer?.();
      window.ChatModule?.setAgentMode?.(true);
      const sub = document.getElementById('chat-dataset-name');
      if (sub) sub.textContent = `${table.name} (${table.rowCount} rows)`;
      const notice = document.getElementById('chat-wasm-notice');
      if (notice) {
        notice.className = 'wasm-notice wasm-notice-ok';
        notice.textContent = `Joined table "${table.name}" ready locally (${table.rowCount.toLocaleString()} rows). Ask any question — 0 raw rows sent to AI.`;
        notice.classList.remove('hidden');
      }
    } catch (err) {
      _setNotice('warn', `Could not materialize joined table: ${err.message || err}`);
    } finally {
      _busy = false;
      _setActionButtons(Boolean(_lastPreview));
    }
  }

  async function _analyzeJoinedData() {
    if (!_lastPreview || _busy) return;
    _busy = true;
    _setActionButtons(false);
    try {
      _setNotice('info', 'Building formula-safe joined CSV locally…');
      const out = await DuckDBClient.exportJoinedCsv({
        leftTable: _lastPreview.leftTable,
        rightTable: _lastPreview.rightTable,
        leftKey: _lastPreview.leftKey,
        rightKey: _lastPreview.rightKey,
        joinType: _lastPreview.joinType,
        filename: `${_lastPreview.leftTable}_${_lastPreview.joinType.toLowerCase()}_${_lastPreview.rightTable}.csv`,
      });
      setPreviewTab('single');
      if (window.AutolysisLocalData?.submitJoinedFile) {
        window.AutolysisLocalData.submitJoinedFile(out.file);
      }
    } catch (err) {
      _setNotice('warn', `Could not prepare joined CSV: ${err.message || err}`);
    } finally {
      _busy = false;
      _setActionButtons(Boolean(_lastPreview));
    }
  }

  function _bindEvents() {
    if (_bound) return;
    _bound = true;

    const drop = document.getElementById('join-files-drop');
    const input = document.getElementById('join-file-input');
    if (drop && input) {
      drop.addEventListener('click', () => input.click());
      drop.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          input.click();
        }
      });
      drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('dragover'); });
      drop.addEventListener('dragleave', () => drop.classList.remove('dragover'));
      drop.addEventListener('drop', e => {
        e.preventDefault();
        drop.classList.remove('dragover');
        _addFiles(e.dataTransfer?.files);
      });
      input.addEventListener('change', () => {
        _addFiles(input.files);
        input.value = '';
      });
    }

    document.getElementById('join-left-table')?.addEventListener('change', _detectAndPreview);
    document.getElementById('join-right-table')?.addEventListener('change', _detectAndPreview);
    document.getElementById('join-left-key')?.addEventListener('change', () => {
      _renderCandidates(_candidates);
      _runPreview();
    });
    document.getElementById('join-right-key')?.addEventListener('change', () => {
      _renderCandidates(_candidates);
      _runPreview();
    });
    document.querySelectorAll('.join-type-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        _joinType = btn.dataset.joinType || 'LEFT';
        document.querySelectorAll('.join-type-btn').forEach(b => {
          const active = b === btn;
          b.classList.toggle('active', active);
          b.setAttribute('aria-checked', String(active));
        });
        _runPreview();
      });
    });

    document.getElementById('join-query-sql-btn')?.addEventListener('click', _queryInLocalSql);
    document.getElementById('join-analyze-btn')?.addEventListener('click', _analyzeJoinedData);
  }

  document.addEventListener('DOMContentLoaded', _bindEvents);

  window.JoinAssistant = {
    open,
    setPreviewTab,
    addFiles: _addFiles,
    getTables: () => _entries.slice(),
  };
})();
