/**
 * static/js/export.js — Autolysis v2 (Phase 2)
 * Client-side chart-embedded PDF (jsPDF + Plotly.toImage), XSS-safe standalone
 * interactive HTML export, reproducible recipe downloads, 6-rule client-side
 * cleaning preview engine, and formula-safe CSV export.
 */
(function () {
  'use strict';

  const DEFAULT_RECIPE = Object.freeze({
    drop_high_null_cols: true,
    null_threshold: 0.85,
    trim_whitespace: true,
    cast_numeric_strings: true,
    parse_dates: true,
    impute_numeric_median: true,
    dedupe_rows: true,
  });

  const BOOL_RULE_KEYS = Object.freeze([
    'drop_high_null_cols',
    'trim_whitespace',
    'cast_numeric_strings',
    'parse_dates',
    'impute_numeric_median',
    'dedupe_rows',
  ]);

  const FORMULA_PREFIXES = ['=', '+', '-', '@', '\t', '\r'];
  const NUMERIC_STR_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)$/;
  const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?$/;

  function _esc(val) {
    if (window.escapeHtml) return window.escapeHtml(val);
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function _safeStem(name, fallback = 'autolysis_report') {
    const base = String(name || fallback).replace(/\.[^/.]+$/, '');
    const cleaned = base.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[._]+|[._]+$/g, '');
    return (cleaned.slice(0, 100) || fallback);
  }

  function _triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /**
   * Escape JSON safely for embedding inside <script type="application/json">.
   * Prevents </script>, line separator, and HTML comment breakouts.
   */
  function safeJsonForScript(value) {
    return (JSON.stringify(value) ?? 'null')
      .replace(/</g, '\\u003c')
      .replace(/>/g, '\\u003e')
      .replace(/&/g, '\\u0026')
      .replace(/\u2028/g, '\\u2028')
      .replace(/\u2029/g, '\\u2029');
  }

  /**
   * Validate and normalize a cleaning recipe object or JSON string.
   * Mirrors services/cleaning.py parse_cleaning_recipe() exactly.
   * Unknown keys are ignored; invalid types or ranges return { valid: false, error }.
   */
  function validateCleaningRecipe(raw) {
    if (raw === null || raw === undefined || raw === '') {
      return { valid: true, recipe: { ...DEFAULT_RECIPE } };
    }
    let data = raw;
    if (typeof raw === 'string') {
      if (raw.length > 8192) {
        return { valid: false, error: 'Cleaning recipe JSON is too large (max 8 KB).' };
      }
      try {
        data = JSON.parse(raw);
      } catch (err) {
        return { valid: false, error: `Invalid JSON syntax: ${err.message}` };
      }
    }
    if (!data || typeof data !== 'object' || Array.isArray(data)) {
      return { valid: false, error: 'Cleaning recipe must be a JSON object.' };
    }
    const recipe = { ...DEFAULT_RECIPE };
    for (const key of BOOL_RULE_KEYS) {
      if (Object.prototype.hasOwnProperty.call(data, key)) {
        if (typeof data[key] !== 'boolean') {
          return { valid: false, error: `Field "${key}" must be a boolean (true/false).` };
        }
        recipe[key] = data[key];
      }
    }
    if (Object.prototype.hasOwnProperty.call(data, 'null_threshold')) {
      const val = data.null_threshold;
      if (typeof val !== 'number' || !Number.isFinite(val) || val < 0.1 || val > 1.0) {
        return { valid: false, error: 'Field "null_threshold" must be a number between 0.1 and 1.0.' };
      }
      recipe.null_threshold = Math.round(val * 10000) / 10000;
    }
    return { valid: true, recipe };
  }

  function _isNullCell(val) {
    return val === null || val === undefined || val === '';
  }

  function _countNulls(rows, fields) {
    let total = 0;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      for (let j = 0; j < fields.length; j++) {
        if (_isNullCell(r[fields[j]])) total += 1;
      }
    }
    return total;
  }

  function _isValidIsoDate(str) {
    if (!ISO_DATE_RE.test(str)) return false;
    const datePart = str.slice(0, 10);
    const [y, m, d] = datePart.split('-').map(Number);
    const dt = new Date(Date.UTC(y, m - 1, d));
    return dt.getUTCFullYear() === y && dt.getUTCMonth() === m - 1 && dt.getUTCDate() === d;
  }

  function _median(nums) {
    if (!nums.length) return null;
    const sorted = nums.slice().sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
  }

  /**
   * Apply the 6 exact Autolysis cleaning rules to preview rows client-side.
   * Does not mutate input rows or fields.
   */
  function applyCleaningPreview(rows, fields, recipeInput) {
    const check = validateCleaningRecipe(recipeInput);
    const cfg = check.valid ? check.recipe : { ...DEFAULT_RECIPE };
    const srcFields = Array.isArray(fields) ? fields.slice() : [];
    const srcRows = Array.isArray(rows) ? rows.map(r => (r && typeof r === 'object' ? { ...r } : {})) : [];

    const rowsBefore = srcRows.length;
    const colsBefore = srcFields.length;
    const nullsBefore = _countNulls(srcRows, srcFields);

    let activeFields = srcFields.slice();
    let activeRows = srcRows;
    const droppedColumns = [];
    const imputedColumns = [];
    const perRule = [];
    let duplicatesRemoved = 0;

    const pushRule = (rule, enabled, rB, nB, affected, summary) => {
      perRule.push({
        rule,
        enabled,
        rows_before: rB,
        rows_after: activeRows.length,
        nulls_before: nB,
        nulls_after: _countNulls(activeRows, activeFields),
        affected_columns: affected,
        summary,
      });
    };

    if (!rowsBefore || !colsBefore) {
      return {
        cleanedRows: activeRows,
        cleanedFields: activeFields,
        rowsBefore,
        rowsAfter: rowsBefore,
        colsBefore,
        colsAfter: colsBefore,
        nullsBefore,
        nullsAfter: nullsBefore,
        duplicatesRemoved: 0,
        droppedColumns,
        imputedColumns,
        recipe: cfg,
        perRule,
      };
    }

    // Rule 1: Drop high-null columns (strictly > null_threshold)
    let rB = activeRows.length;
    let nB = _countNulls(activeRows, activeFields);
    if (cfg.drop_high_null_cols) {
      const toDrop = activeFields.filter(col => {
        let missing = 0;
        for (let i = 0; i < activeRows.length; i++) {
          if (_isNullCell(activeRows[i][col])) missing += 1;
        }
        return (missing / activeRows.length) > cfg.null_threshold;
      });
      if (toDrop.length) {
        const dropSet = new Set(toDrop);
        activeFields = activeFields.filter(c => !dropSet.has(c));
        droppedColumns.push(...toDrop);
      }
      const pct = Math.round(cfg.null_threshold * 100);
      pushRule(
        'drop_high_null_cols',
        true,
        rB,
        nB,
        toDrop,
        toDrop.length ? `Dropped ${toDrop.length} col(s) >${pct}% missing` : `No cols >${pct}% missing`
      );
    } else {
      pushRule('drop_high_null_cols', false, rB, nB, [], 'Skipped (disabled)');
    }

    // Rule 2: Trim whitespace; empty trimmed strings normalize to null
    rB = activeRows.length;
    nB = _countNulls(activeRows, activeFields);
    if (cfg.trim_whitespace) {
      const trimmedCols = [];
      for (const col of activeFields) {
        let changed = false;
        for (let i = 0; i < activeRows.length; i++) {
          const val = activeRows[i][col];
          if (typeof val === 'string') {
            const stripped = val.trim();
            if (stripped !== val) {
              activeRows[i][col] = stripped === '' ? null : stripped;
              changed = true;
            }
          }
        }
        if (changed) trimmedCols.push(col);
      }
      pushRule(
        'trim_whitespace',
        true,
        rB,
        nB,
        trimmedCols,
        trimmedCols.length ? `Trimmed ${trimmedCols.length} col(s)` : 'No trimming needed'
      );
    } else {
      pushRule('trim_whitespace', false, rB, nB, [], 'Skipped (disabled)');
    }

    // Rule 3: Cast numeric strings to Number (90% threshold over first 200 non-nulls)
    rB = activeRows.length;
    nB = _countNulls(activeRows, activeFields);
    if (cfg.cast_numeric_strings) {
      const castCols = [];
      for (const col of activeFields) {
        const nonNull = [];
        let hasString = false;
        for (let i = 0; i < activeRows.length; i++) {
          const v = activeRows[i][col];
          if (!_isNullCell(v)) {
            if (typeof v === 'string') hasString = true;
            nonNull.push(v);
          }
        }
        if (!hasString || !nonNull.length) continue;
        const sample = nonNull.slice(0, 200);
        const matched = sample.filter(v => typeof v === 'number' || NUMERIC_STR_RE.test(String(v).replace(/,/g, ''))).length;
        if (matched / sample.length >= 0.9) {
          for (let i = 0; i < activeRows.length; i++) {
            const v = activeRows[i][col];
            if (_isNullCell(v)) continue;
            const num = Number(String(v).replace(/,/g, ''));
            activeRows[i][col] = Number.isFinite(num) ? num : null;
          }
          castCols.push(col);
        }
      }
      pushRule(
        'cast_numeric_strings',
        true,
        rB,
        nB,
        castCols,
        castCols.length ? `Cast ${castCols.length} col(s) to number` : 'No numeric-text cols'
      );
    } else {
      pushRule('cast_numeric_strings', false, rB, nB, [], 'Skipped (disabled)');
    }

    // Rule 4: Parse ISO date strings (90% threshold over first 200 non-nulls)
    rB = activeRows.length;
    nB = _countNulls(activeRows, activeFields);
    if (cfg.parse_dates) {
      const dateCols = [];
      for (const col of activeFields) {
        const nonNull = [];
        let hasString = false;
        for (let i = 0; i < activeRows.length; i++) {
          const v = activeRows[i][col];
          if (!_isNullCell(v)) {
            if (typeof v === 'string') hasString = true;
            nonNull.push(v);
          }
        }
        if (!hasString || !nonNull.length) continue;
        const sample = nonNull.slice(0, 200);
        const matched = sample.filter(v => typeof v === 'string' && _isValidIsoDate(v)).length;
        if (matched / sample.length >= 0.9) {
          for (let i = 0; i < activeRows.length; i++) {
            const v = activeRows[i][col];
            if (_isNullCell(v)) continue;
            activeRows[i][col] = (typeof v === 'string' && _isValidIsoDate(v)) ? v : null;
          }
          dateCols.push(col);
        }
      }
      pushRule(
        'parse_dates',
        true,
        rB,
        nB,
        dateCols,
        dateCols.length ? `Parsed ${dateCols.length} ISO date col(s)` : 'No ISO date cols'
      );
    } else {
      pushRule('parse_dates', false, rB, nB, [], 'Skipped (disabled)');
    }

    // Rule 5: Impute numeric nulls with median
    rB = activeRows.length;
    nB = _countNulls(activeRows, activeFields);
    if (cfg.impute_numeric_median) {
      for (const col of activeFields) {
        const nums = [];
        let nullCount = 0;
        let allNumeric = true;
        for (let i = 0; i < activeRows.length; i++) {
          const v = activeRows[i][col];
          if (_isNullCell(v)) {
            nullCount += 1;
          } else if (typeof v === 'number' && Number.isFinite(v)) {
            nums.push(v);
          } else {
            allNumeric = false;
            break;
          }
        }
        if (!allNumeric || !nums.length || nullCount === 0) continue;
        const med = _median(nums);
        if (med !== null) {
          for (let i = 0; i < activeRows.length; i++) {
            if (_isNullCell(activeRows[i][col])) activeRows[i][col] = med;
          }
          imputedColumns.push(col);
        }
      }
      pushRule(
        'impute_numeric_median',
        true,
        rB,
        nB,
        imputedColumns,
        imputedColumns.length ? `Imputed ${imputedColumns.length} col(s)` : 'No numeric nulls'
      );
    } else {
      pushRule('impute_numeric_median', false, rB, nB, [], 'Skipped (disabled)');
    }

    // Rule 6: Remove fully duplicate rows (maintain order)
    rB = activeRows.length;
    nB = _countNulls(activeRows, activeFields);
    if (cfg.dedupe_rows && activeFields.length) {
      const seen = new Set();
      const deduped = [];
      for (let i = 0; i < activeRows.length; i++) {
        const row = activeRows[i];
        const key = JSON.stringify(activeFields.map(f => (_isNullCell(row[f]) ? null : row[f])));
        if (seen.has(key)) {
          duplicatesRemoved += 1;
        } else {
          seen.add(key);
          deduped.push(row);
        }
      }
      activeRows = deduped;
      pushRule(
        'dedupe_rows',
        true,
        rB,
        nB,
        [],
        duplicatesRemoved ? `Removed ${duplicatesRemoved} duplicate row(s)` : 'No duplicates found'
      );
    } else {
      pushRule('dedupe_rows', false, rB, nB, [], 'Skipped (disabled)');
    }

    return {
      cleanedRows: activeRows,
      cleanedFields: activeFields,
      rowsBefore,
      rowsAfter: activeRows.length,
      colsBefore,
      colsAfter: activeFields.length,
      nullsBefore,
      nullsAfter: _countNulls(activeRows, activeFields),
      duplicatesRemoved,
      droppedColumns,
      imputedColumns,
      recipe: cfg,
      perRule,
    };
  }

  /**
   * Neutralize spreadsheet formula injection matching services/analysis.py.
   * Numbers/booleans pass through unchanged; dangerous string prefixes get "'".
   */
  function sanitizeCsvCell(val) {
    if (val === null || val === undefined) return '';
    if (typeof val === 'number') return Number.isFinite(val) ? String(val) : '';
    if (typeof val === 'boolean') return val ? 'true' : 'false';
    const str = String(val);
    if (str === '') return '';
    const stripped = str.replace(/^ +/, '');
    if (
      FORMULA_PREFIXES.some(p => str.startsWith(p)) ||
      FORMULA_PREFIXES.some(p => stripped.startsWith(p))
    ) {
      return "'" + str;
    }
    return str;
  }

  function _csvQuote(val) {
    const safe = sanitizeCsvCell(val);
    if (/[",\r\n]/.test(safe)) return `"${safe.replace(/"/g, '""')}"`;
    return safe;
  }

  function downloadClientCleanedCsv({ rows, fields, recipe, filename }) {
    const result = applyCleaningPreview(rows, fields, recipe);
    const lines = [result.cleanedFields.map(_csvQuote).join(',')];
    for (const row of result.cleanedRows) {
      lines.push(result.cleanedFields.map(col => _csvQuote(row[col])).join(','));
    }
    const blob = new Blob([lines.join('\r\n') + '\r\n'], { type: 'text/csv;charset=utf-8' });
    _triggerBlobDownload(blob, `${_safeStem(filename, 'dataset')}_cleaned_preview.csv`);
    return result;
  }

  async function downloadRecipe({ jobId, format, filename, authFetch }) {
    const fmt = String(format || '').toLowerCase();
    if (!['py', 'ipynb', 'sql'].includes(fmt)) {
      throw new Error(`Unsupported recipe format: ${format}`);
    }
    if (!jobId) throw new Error('Run an analysis first to export a recipe.');
    const fetcher = authFetch || (window.AuthModule?.authenticatedFetch || fetch);
    const res = await fetcher(`/export/recipe/${encodeURIComponent(jobId)}?format=${encodeURIComponent(fmt)}`);
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.error || `Recipe export failed (HTTP ${res.status})`);
    }
    const blob = await res.blob();
    _triggerBlobDownload(blob, `${_safeStem(filename, 'autolysis')}_recipe.${fmt}`);
    return fmt;
  }

  // ─── PDF Helpers (jsPDF 4.2.1 + Plotly.toImage) ────────────────────────────
  function _pdfSafeText(input) {
    return String(input ?? '')
      .replace(/[\u2018\u2019]/g, "'")
      .replace(/[\u201C\u201D]/g, '"')
      .replace(/\u2014/g, ' -- ')
      .replace(/\u2013/g, '-')
      .replace(/\u2192/g, '->')
      .replace(/\u2265/g, '>=')
      .replace(/\u2264/g, '<=')
      .replace(/\u03BC/g, 'mean')
      .replace(/\u03C3/g, 'std')
      .replace(/\u00B7/g, '|')
      .replace(/\u2026/g, '...')
      .replace(/\u2022/g, '-')
      .replace(/[^\x09\x0A\x0D\x20-\x7E\xA0-\xFF]/g, '');
  }

  function _stripInlineMd(line) {
    return String(line || '')
      .replace(/\*\*([^*]+)\*\*/g, '$1')
      .replace(/__([^_]+)__/g, '$1')
      .replace(/\*([^*]+)\*/g, '$1')
      .replace(/_([^_]+)_/g, '$1')
      .replace(/`([^`]+)`/g, '$1')
      .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
  }

  function _markdownToBlocks(md) {
    const blocks = [];
    const lines = String(md || '').replace(/\r\n/g, '\n').split('\n');
    let inCode = false;
    let i = 0;
    while (i < lines.length) {
      const trimmed = lines[i].trim();
      if (trimmed.startsWith('```')) { inCode = !inCode; i += 1; continue; }
      if (!trimmed) { i += 1; continue; }
      if (inCode) { blocks.push({ type: 'code', text: trimmed }); i += 1; continue; }
      if (/^---+$/.test(trimmed)) { blocks.push({ type: 'hr' }); i += 1; continue; }
      if (trimmed.startsWith('### ')) { blocks.push({ type: 'h3', text: _stripInlineMd(trimmed.slice(4)) }); i += 1; continue; }
      if (trimmed.startsWith('## ')) { blocks.push({ type: 'h2', text: _stripInlineMd(trimmed.slice(3)) }); i += 1; continue; }
      if (trimmed.startsWith('# ')) { blocks.push({ type: 'h1', text: _stripInlineMd(trimmed.slice(2)) }); i += 1; continue; }
      if (/^[-*+]\s+/.test(trimmed)) { blocks.push({ type: 'li', text: `- ${_stripInlineMd(trimmed.replace(/^[-*+]\s+/, ''))}` }); i += 1; continue; }
      if (/^\d+\.\s+/.test(trimmed)) { blocks.push({ type: 'li', text: _stripInlineMd(trimmed) }); i += 1; continue; }
      if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
        const tableLines = [];
        while (i < lines.length) {
          const cur = lines[i].trim();
          if (cur.startsWith('|') && cur.endsWith('|')) { tableLines.push(cur); i += 1; }
          else break;
        }
        const parsedRows = [];
        for (const tl of tableLines) {
          if (/^\|[\s|:-]+\|$/.test(tl)) continue;
          parsedRows.push(tl.slice(1, -1).split('|').map(c => _stripInlineMd(c.trim())));
        }
        if (parsedRows.length >= 1) {
          blocks.push({ type: 'table', headers: parsedRows[0], rows: parsedRows.slice(1) });
        }
        continue;
      }
      blocks.push({ type: 'p', text: _stripInlineMd(trimmed.replace(/^>\s*/, '')) });
      i += 1;
    }
    return blocks;
  }

  // ─── Bidi / Indic Canvas Text Rasterizer (Arabic shaping + Devanagari ligatures) ───
  const BIDI_OR_INDIC_RE = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF\u0900-\u097F]/;
  const RTL_SCRIPT_RE = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]/;
  const PDF_BIDI_FONT = '"Noto Sans Arabic", "Noto Sans Devanagari", "Inter", system-ui, sans-serif';
  const RTL_REVERSED_CHART_TYPES = new Set(['bar', 'boxplot', 'corr_bar', 'histogram']);

  function _needsBidiRaster(text) {
    const lang = document.documentElement.lang || '';
    return lang === 'ar' || lang === 'hi' || BIDI_OR_INDIC_RE.test(String(text || ''));
  }

  async function _waitFontsSafe(timeoutMs = 1500) {
    if (!document.fonts?.ready) return;
    await Promise.race([
      document.fonts.ready.catch(() => {}),
      new Promise(resolve => setTimeout(resolve, timeoutMs)),
    ]);
  }

  function _wrapCanvasLines(ctx, text, maxPx) {
    const words = String(text || '').split(/\s+/).filter(Boolean);
    if (!words.length) return [''];
    const lines = [];
    let current = '';
    for (const word of words) {
      const candidate = current ? `${current} ${word}` : word;
      if (ctx.measureText(candidate).width <= maxPx) {
        current = candidate;
      } else {
        if (current) lines.push(current);
        if (ctx.measureText(word).width <= maxPx) {
          current = word;
        } else {
          let chunk = '';
          for (const ch of word) {
            if (ctx.measureText(chunk + ch).width > maxPx && chunk) {
              lines.push(chunk);
              chunk = ch;
            } else {
              chunk += ch;
            }
          }
          current = chunk;
        }
      }
    }
    if (current) lines.push(current);
    return lines;
  }

  function _renderBidiTextBlockPng(text, opts = {}) {
    const fontSize = opts.fontSize || 10;
    const bold = Boolean(opts.bold);
    const color = opts.color || '#334155';
    const widthPt = Math.max(40, opts.widthPt || 511);
    const lineHeight = opts.lineHeight || 1.44;
    const isRtl = opts.dir === 'rtl' || (opts.dir !== 'ltr' && (document.documentElement.dir === 'rtl' || RTL_SCRIPT_RE.test(String(text || ''))));
    const align = opts.align || (isRtl ? 'right' : 'left');
    const scale = 2;
    const padPx = 2;
    const widthPx = Math.ceil(widthPt);

    const canvas = document.createElement('canvas');
    canvas.dir = isRtl ? 'rtl' : 'ltr';
    const ctx = canvas.getContext('2d');
    const fontSpec = `${bold ? '700' : '400'} ${fontSize}px ${PDF_BIDI_FONT}`;
    ctx.font = fontSpec;

    const lines = _wrapCanvasLines(ctx, text, Math.max(20, widthPx - padPx * 2));
    const linePx = Math.ceil(fontSize * lineHeight);
    const heightPx = Math.max(linePx, lines.length * linePx) + padPx * 2;

    canvas.width = widthPx * scale;
    canvas.height = heightPx * scale;
    ctx.scale(scale, scale);
    ctx.clearRect(0, 0, widthPx, heightPx);
    ctx.font = fontSpec;
    ctx.fillStyle = color;
    ctx.textBaseline = 'top';
    ctx.direction = isRtl ? 'rtl' : 'ltr';
    ctx.textAlign = align === 'right' ? 'right' : (align === 'center' ? 'center' : 'left');

    const drawX = align === 'right' ? widthPx - padPx : (align === 'center' ? widthPx / 2 : padPx);
    lines.forEach((ln, idx) => {
      ctx.fillText(ln, drawX, padPx + idx * linePx);
    });
    return { dataUrl: canvas.toDataURL('image/png'), widthPt: widthPx, heightPt: heightPx };
  }

  function _preparePdfText(doc, text, opts = {}) {
    const str = String(text ?? '');
    if (_needsBidiRaster(str) && typeof document.createElement === 'function') {
      try {
        const img = _renderBidiTextBlockPng(str, opts);
        return { raster: true, img, heightPt: img.heightPt };
      } catch {
        // Fall through cleanly to vector text if Canvas is unavailable
      }
    }
    const fontSize = opts.fontSize || 9.5;
    const step = opts.stepPt || Math.round(fontSize * 1.35 * 10) / 10;
    const safe = _pdfSafeText(str);
    doc.setFont(opts.mono ? 'courier' : 'helvetica', opts.bold ? 'bold' : 'normal');
    doc.setFontSize(fontSize);
    const lines = doc.splitTextToSize(safe, opts.widthPt || 511);
    return { raster: false, lines, step, heightPt: Math.max(step, lines.length * step) };
  }

  function _drawPreparedText(doc, prep, x, y, opts = {}) {
    if (prep.raster) {
      const offsetTop = (opts.fontSize || 10) * 0.82;
      doc.addImage(prep.img.dataUrl, 'PNG', x, y - offsetTop, prep.img.widthPt, prep.img.heightPt, undefined, 'FAST');
      return;
    }
    const rgb = opts.rgb || [51, 65, 85];
    doc.setFont(opts.mono ? 'courier' : 'helvetica', opts.bold ? 'bold' : 'normal');
    doc.setFontSize(opts.fontSize || 9.5);
    doc.setTextColor(rgb[0], rgb[1], rgb[2]);
    const textOpts = opts.align ? { align: opts.align } : undefined;
    doc.text(prep.lines, x, y, textOpts);
  }

  function _buildLightLayout(srcLayout, chartType = null, traces = null) {
    const base = srcLayout ? JSON.parse(JSON.stringify(srcLayout)) : {};
    const isRtl = document.documentElement.dir === 'rtl';
    const isHorizBar = Array.isArray(traces) && traces.some(tr => tr?.type === 'bar' && tr?.orientation === 'h');
    const axisStyle = {
      gridcolor: '#e2e8f0',
      zerolinecolor: '#cbd5e1',
      linecolor: '#cbd5e1',
      tickfont: { color: '#334155', size: 11 },
      titlefont: { color: '#0f172a', size: 12 },
      automargin: true,
    };
    const merged = Object.assign({}, base, {
      width: 800,
      height: 420,
      paper_bgcolor: '#ffffff',
      plot_bgcolor: '#f8fafc',
      title: undefined,
      font: { family: PDF_BIDI_FONT, color: '#0f172a', size: 12 },
      colorway: ['#0284c7', '#0d9488', '#d97706', '#475569', '#2563eb', '#059669', '#dc2626'],
      margin: isRtl ? { l: 28, r: 68, t: 24, b: 64 } : { l: 64, r: 28, t: 24, b: 64 },
      legend: Object.assign({}, base.legend || {}, {
        font: { color: '#334155', size: 11 },
        orientation: 'h',
        y: -0.22,
        ...(isRtl ? { x: 1, xanchor: 'right' } : {}),
      }),
      xaxis: Object.assign({}, base.xaxis || {}, axisStyle, (isRtl && RTL_REVERSED_CHART_TYPES.has(chartType) && !isHorizBar) ? { autorange: 'reversed' } : {}),
      yaxis: Object.assign({}, base.yaxis || {}, axisStyle, isRtl ? { side: 'right' } : {}),
    });
    if (merged.xaxis?.title && typeof merged.xaxis.title === 'object') {
      merged.xaxis.title = Object.assign({}, merged.xaxis.title, { font: { color: '#0f172a', size: 12 } });
    }
    if (merged.yaxis?.title && typeof merged.yaxis.title === 'object') {
      merged.yaxis.title = Object.assign({}, merged.yaxis.title, { font: { color: '#0f172a', size: 12 } });
    }
    return merged;
  }

  function _cloneLightTraces(rawData) {
    const traces = rawData ? JSON.parse(JSON.stringify(rawData)) : [];
    const lightHex = new Set(['#e4f2fb', '#eaf3fa', '#d5e6f2', '#badfff', '#bafff5', '#fff', '#ffffff']);
    for (const tr of traces) {
      if (tr?.textfont?.color && lightHex.has(String(tr.textfont.color).toLowerCase())) {
        tr.textfont.color = '#0f172a';
      }
      if (tr?.marker?.line?.color && lightHex.has(String(tr.marker.line.color).toLowerCase())) {
        tr.marker.line.color = '#ffffff';
      }
    }
    return traces;
  }

  async function _stampChartWatermark(dataUrl) {
    if (window.AUTOLYSIS_CONFIG?.unbrandedExports === true) return dataUrl;
    if (typeof document.createElement !== 'function' || typeof Image === 'undefined') return dataUrl;
    return await new Promise(resolve => {
      const img = new Image();
      img.onload = () => {
        try {
          const canvas = document.createElement('canvas');
          canvas.width = img.width || 1600;
          canvas.height = img.height || 840;
          const ctx = canvas.getContext('2d');
          ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

          // Bake diagonal semi-transparent Autolysis watermark into chart pixels
          ctx.save();
          ctx.translate(canvas.width / 2, canvas.height / 2);
          ctx.rotate(-Math.PI / 6);
          ctx.font = `700 ${Math.round(canvas.width * 0.032)}px Helvetica, Arial, sans-serif`;
          ctx.fillStyle = 'rgba(14, 26, 38, 0.065)';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('AUTOLYSIS  •  VERIFIED EDA', 0, 0);
          ctx.restore();

          // Crisp corner brand mark
          ctx.save();
          ctx.font = `600 ${Math.round(canvas.width * 0.0125)}px Helvetica, Arial, sans-serif`;
          ctx.fillStyle = 'rgba(14, 26, 38, 0.42)';
          ctx.textAlign = 'right';
          ctx.fillText('autolysis.report', canvas.width - 18, canvas.height - 10);
          ctx.restore();

          resolve(canvas.toDataURL('image/png'));
        } catch {
          resolve(dataUrl);
        }
      };
      img.onerror = () => resolve(dataUrl);
      img.src = dataUrl;
    });
  }

  async function _renderChartLightPng(chart) {
    if (!chart?.figure) throw new Error('Chart figure unavailable');
    if (!window.Plotly && typeof window.ensurePlotly === 'function') {
      await window.ensurePlotly();
    }
    if (!window.Plotly) throw new Error('Plotly unavailable');
    const div = document.createElement('div');
    div.style.cssText = 'position:fixed;left:-10000px;top:0;width:800px;height:420px;opacity:0;pointer-events:none;';
    document.body.appendChild(div);
    try {
      const data = _cloneLightTraces(chart.figure.data);
      const layout = _buildLightLayout(chart.figure.layout, chart.type, data);
      await window.Plotly.newPlot(div, data, layout, { staticPlot: true, responsive: false });
      const rawUrl = await window.Plotly.toImage(div, { format: 'png', scale: 2, width: 800, height: 420 });
      return await _stampChartWatermark(rawUrl);
    } finally {
      try { window.Plotly.purge(div); } catch {}
      div.remove();
    }
  }

  async function _downloadServerPdf(jobId, filename, authFetch) {
    const fetcher = authFetch || (window.AuthModule?.authenticatedFetch || fetch);
    const res = await fetcher(`/export/pdf/${encodeURIComponent(jobId)}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: 'PDF generation failed' }));
      throw new Error(err.error || `PDF generation failed (HTTP ${res.status})`);
    }
    const blob = await res.blob();
    _triggerBlobDownload(blob, `autolysis_${_safeStem(filename, 'report')}.pdf`);
  }

  function _computeColWidths(headers, rows, contentW) {
    const colCount = Math.max(1, headers.length);
    const weights = headers.map((h, ci) => {
      let maxLen = String(h || '').length;
      for (let ri = 0; ri < Math.min(rows.length, 40); ri++) {
        maxLen = Math.max(maxLen, String(rows[ri]?.[ci] ?? '').length);
      }
      return Math.max(6, Math.min(maxLen, 36));
    });
    const sumW = weights.reduce((a, b) => a + b, 0) || colCount;
    const minColW = Math.min(34, contentW / colCount);
    let widths = weights.map(w => Math.max(minColW, (w / sumW) * contentW));
    const total = widths.reduce((a, b) => a + b, 0);
    if (total > 0) widths = widths.map(w => (w / total) * contentW);
    return widths;
  }

  function _drawPdfTable(doc, headers, rows, state, opts = {}) {
    if (!Array.isArray(headers) || !headers.length) return;
    const { margin, contentW, pageH } = state;
    const safeHeaders = headers.map(h => String(h ?? ''));
    const safeRows = (Array.isArray(rows) ? rows : []).map(r => safeHeaders.map((_, ci) => String(r?.[ci] ?? '')));
    // Split very wide tables (>8 cols) into crisp side-by-side column chunks so text never crushes
    const chunkSize = safeHeaders.length > 8 ? 6 : safeHeaders.length;
    for (let startCol = 0; startCol < safeHeaders.length; startCol += chunkSize) {
      const endCol = Math.min(safeHeaders.length, startCol + chunkSize);
      const subHeaders = startCol > 0
        ? [safeHeaders[0], ...safeHeaders.slice(startCol, endCol)]
        : safeHeaders.slice(startCol, endCol);
      const subRows = safeRows.map(r => startCol > 0
        ? [r[0], ...r.slice(startCol, endCol)]
        : r.slice(startCol, endCol));

      const colWidths = opts.fixedWidths && startCol === 0 && subHeaders.length === opts.fixedWidths.length
        ? opts.fixedWidths
        : _computeColWidths(subHeaders, subRows, contentW);
      const fontSize = subHeaders.length >= 7 ? 7.2 : 8.0;
      const lineStep = Math.round(fontSize * 1.32 * 10) / 10;
      const padX = 4.5;
      const padY = 4.5;

      const measureRow = (cells, isHeader) => {
        const preps = cells.map((cell, ci) => _preparePdfText(doc, cell, {
          fontSize: isHeader ? fontSize : fontSize,
          bold: isHeader,
          color: isHeader ? '#eaf3fa' : '#1e293b',
          rgb: isHeader ? [234, 243, 250] : [30, 41, 59],
          widthPt: Math.max(18, colWidths[ci] - padX * 2),
          stepPt: lineStep,
          align: 'left',
        }));
        const maxH = Math.max(fontSize + 4, ...preps.map(p => p.heightPt));
        return { preps, rowH: maxH + padY * 2 };
      };

      const renderRow = (measured, bgRgb, isHeader) => {
        let cx = margin;
        if (bgRgb) {
          doc.setFillColor(bgRgb[0], bgRgb[1], bgRgb[2]);
        } else {
          doc.setFillColor(255, 255, 255);
        }
        doc.setDrawColor(isHeader ? 14 : 203, isHeader ? 26 : 213, isHeader ? 38 : 225);
        doc.setLineWidth(0.5);
        doc.rect(margin, state.y, contentW, measured.rowH, 'FD');

        colWidths.forEach((cw, ci) => {
          if (ci > 0) {
            doc.setDrawColor(isHeader ? 41 : 226, isHeader ? 65 : 232, isHeader ? 88 : 240);
            doc.line(cx, state.y, cx, state.y + measured.rowH);
          }
          const prep = measured.preps[ci];
          _drawPreparedText(doc, prep, cx + padX, state.y + padY + fontSize * 0.78, {
            fontSize,
            bold: isHeader,
            rgb: isHeader ? [234, 243, 250] : [30, 41, 59],
          });
          cx += cw;
        });
        state.y += measured.rowH;
      };

      const headerMeasured = measureRow(subHeaders, true);
      if (state.y + headerMeasured.rowH + 24 > pageH - 46) {
        doc.addPage();
        state.y = state.topY;
      }
      if (startCol > 0) {
        doc.setFont('helvetica', 'italic');
        doc.setFontSize(7.5);
        doc.setTextColor(100, 116, 139);
        doc.text(`(continued columns ${startCol + 1}–${endCol} of ${safeHeaders.length})`, margin, state.y - 3);
      }
      renderRow(headerMeasured, [14, 26, 38], true);

      subRows.forEach((rowCells, rIdx) => {
        const measured = measureRow(rowCells, false);
        if (state.y + measured.rowH > pageH - 46) {
          doc.addPage();
          state.y = state.topY;
          renderRow(headerMeasured, [14, 26, 38], true);
        }
        renderRow(measured, rIdx % 2 === 1 ? [248, 250, 252] : [255, 255, 255], false);
      });
      state.y += 12;
    }
  }

  function _applyPdfBrandingAndWatermark(doc, { filename, reportId, analyzedAt, pageW, pageH, margin }) {
    const unbranded = window.AUTOLYSIS_CONFIG?.unbrandedExports === true;
    if (unbranded) {
      const totalPages = doc.getNumberOfPages();
      for (let p = 1; p <= totalPages; p++) {
        doc.setPage(p);
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(8);
        doc.setTextColor(100, 116, 139);
        doc.text(`Page ${p} of ${totalPages}`, pageW - margin, pageH - 18, { align: 'right' });
      }
      return;
    }
    const totalPages = doc.getNumberOfPages();
    const safeFn = _pdfSafeText(filename || 'Dataset Report').slice(0, 48);
    for (let p = 1; p <= totalPages; p++) {
      doc.setPage(p);

      // Persistent diagonal watermark stamped across every page
      doc.saveGraphicsState();
      if (typeof doc.GState === 'function') {
        doc.setGState(new doc.GState({ opacity: 0.065 }));
      }
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(28);
      doc.setTextColor(14, 26, 38);
      const positions = [
        [pageW * 0.5, pageH * 0.30],
        [pageW * 0.5, pageH * 0.58],
        [pageW * 0.5, pageH * 0.82],
      ];
      positions.forEach(([wx, wy]) => {
        doc.text('AUTOLYSIS  •  VERIFIED REPORT', wx, wy, { align: 'center', angle: 30 });
      });
      doc.restoreGraphicsState();

      // Branded running header on content pages (pages 2+)
      if (p > 1) {
        doc.setFillColor(14, 26, 38);
        doc.rect(0, 0, pageW, 28, 'F');
        doc.setFillColor(92, 176, 245);
        doc.rect(0, 28, pageW, 2, 'F');
        doc.setFont('helvetica', 'bold');
        doc.setFontSize(8);
        doc.setTextColor(234, 243, 250);
        doc.text('AUTOLYSIS  //  DATA OBSERVATORY', margin, 17.5);
        doc.setFont('helvetica', 'normal');
        doc.setTextColor(168, 195, 216);
        doc.text(safeFn, pageW - margin, 17.5, { align: 'right' });
      }

      // Solid branded running footer on every page
      doc.setFillColor(241, 245, 249);
      doc.rect(0, pageH - 34, pageW, 34, 'F');
      doc.setDrawColor(92, 176, 245);
      doc.setLineWidth(0.8);
      doc.line(0, pageH - 34, pageW, pageH - 34);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(7.5);
      doc.setTextColor(14, 26, 38);
      doc.text('Autolysis v2', margin, pageH - 18);
      doc.setFont('helvetica', 'normal');
      doc.setTextColor(71, 85, 105);
      doc.text(`Aggregate-only AI | ID: ${reportId} | ${_pdfSafeText(analyzedAt).slice(0, 20)}`, margin + 54, pageH - 18);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(14, 26, 38);
      doc.text(`Page ${p} of ${totalPages}`, pageW - margin, pageH - 18, { align: 'right' });
    }
  }

  async function exportChartPdf({ results, jobId, authFetch }) {
    const started = performance.now();
    if (!jobId && !results) throw new Error('No analysis report available.');
    if (!window.jspdf?.jsPDF) {
      if (!jobId) throw new Error('PDF library is still loading. Please try again.');
      await _downloadServerPdf(jobId, results?.filename, authFetch);
      return { mode: 'server', chartsEmbedded: 0, chartsFailed: 0, durationMs: Math.round(performance.now() - started) };
    }

    const { jsPDF } = window.jspdf;
    if (_needsBidiRaster(results?.filename || '') || _needsBidiRaster(results?.readme || '')) {
      await _waitFontsSafe(1500);
    }
    const isRtl = document.documentElement.dir === 'rtl';
    const textAlign = isRtl ? 'right' : 'left';
    const doc = new jsPDF({ orientation: 'portrait', unit: 'pt', format: 'a4' });
    const pageW = doc.internal.pageSize.getWidth();
    const pageH = doc.internal.pageSize.getHeight();
    const margin = 40;
    const contentW = pageW - margin * 2;
    const contentTopY = 50; // clears branded running header on pages 2+
    const state = { y: margin, margin, contentW, pageH, topY: contentTopY };

    const ensureSpace = needed => {
      if (state.y + needed > pageH - 48) {
        doc.addPage();
        state.y = contentTopY;
      }
    };

    // Cover header banner (ink-efficient light page with dark Slate observatory bar)
    doc.setFillColor(14, 26, 38);
    doc.rect(0, 0, pageW, 104, 'F');
    doc.setFillColor(92, 176, 245);
    doc.rect(0, 104, pageW, 4, 'F');
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.5);
    doc.setTextColor(126, 242, 224);
    doc.text('AUTOLYSIS  //  DATA OBSERVATORY  •  VERIFIED REPORT', margin, 26);
    doc.setTextColor(234, 243, 250);
    doc.setFontSize(22);
    doc.text('Dataset Analysis Report', margin, 56);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(11);
    const fnPrep = _preparePdfText(doc, results?.filename || 'Dataset Report', { fontSize: 11, color: '#a8c3d8', rgb: [168, 195, 216], widthPt: contentW, align: textAlign });
    _drawPreparedText(doc, fnPrep, margin, 77, { fontSize: 11, rgb: [168, 195, 216] });
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.5);
    doc.setTextColor(148, 184, 212);
    doc.text('Aggregate-only AI insights  |  Deterministic Polars stats  |  Client-side branded PDF', margin, 94);

    state.y = 128;
    const colEntries = Object.entries(results?.column_info || {});
    const cr = results?.cleaning_report || null;
    const anom = results?.anomaly_data || null;
    const analyzedAt = results?.created_at ? new Date(results.created_at).toLocaleString() : new Date().toLocaleString();
    const reportId = String(results?.share_token || jobId || 'local').slice(0, 12);

    // Metadata KPI strip
    const kpis = [
      { label: 'Analyzed', value: _pdfSafeText(analyzedAt).slice(0, 22) },
      { label: 'Columns', value: String(colEntries.length || cr?.cols_after || '--') },
      { label: 'Rows', value: String(cr?.rows_after ?? cr?.rows_before ?? '--') },
      { label: 'Anomalies', value: anom && !anom.error ? `${anom.anomaly_count ?? 0} (${anom.anomaly_pct ?? 0}%)` : 'N/A' },
    ];
    const boxW = (contentW - 24) / 4;
    kpis.forEach((k, i) => {
      const bx = margin + i * (boxW + 8);
      doc.setFillColor(248, 250, 252);
      doc.setDrawColor(203, 213, 225);
      doc.roundedRect(bx, state.y, boxW, 48, 4, 4, 'FD');
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7.5);
      doc.setTextColor(71, 85, 105);
      doc.text(k.label.toUpperCase(), bx + 8, state.y + 16);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(10);
      doc.setTextColor(15, 23, 42);
      doc.text(doc.splitTextToSize(k.value, boxW - 14)[0] || '', bx + 8, state.y + 34);
    });
    state.y += 68;

    // Cleaning summary (rendered as a clean bordered table)
    if (cr && (cr.actions?.length || cr.rule_results?.length || cr.rows_before !== undefined)) {
      ensureSpace(48);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(13);
      doc.setTextColor(14, 26, 38);
      doc.text('Data Cleaning Summary', margin, state.y);
      state.y += 8;
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(9);
      doc.setTextColor(71, 85, 105);
      doc.text(`Rows: ${cr.rows_before ?? '--'} -> ${cr.rows_after ?? '--'}  |  Columns: ${cr.cols_before ?? '--'} -> ${cr.cols_after ?? '--'}`, margin, state.y + 8);
      state.y += 18;
      if (cr.rule_results?.length) {
        _drawPdfTable(
          doc,
          ['Rule', 'State', 'Result Summary'],
          cr.rule_results.slice(0, 12).map(r => [r.rule || '', r.enabled ? 'ON' : 'OFF', r.summary || '']),
          state
        );
      } else if (cr.actions?.length) {
        _drawPdfTable(
          doc,
          ['Action Applied'],
          cr.actions.slice(0, 12).map(a => [String(a)]),
          state
        );
      }
    }

    // Executive AI narrative (with real bordered Markdown tables!)
    const blocks = _markdownToBlocks(results?.readme || '');
    if (blocks.length) {
      ensureSpace(40);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(14);
      doc.setTextColor(14, 26, 38);
      doc.text('Executive Narrative', margin, state.y);
      doc.setDrawColor(92, 176, 245);
      doc.setLineWidth(1.2);
      doc.line(margin, state.y + 5, pageW - margin, state.y + 5);
      state.y += 22;

      for (const b of blocks) {
        if (b.type === 'hr') {
          ensureSpace(12);
          doc.setDrawColor(226, 232, 240);
          doc.setLineWidth(0.6);
          doc.line(margin, state.y, pageW - margin, state.y);
          state.y += 10;
          continue;
        }
        if (b.type === 'table') {
          _drawPdfTable(doc, b.headers, b.rows, state);
          continue;
        }
        const bStyle = b.type === 'h1' ? { fontSize: 13, bold: true, color: '#0f172a', rgb: [15, 23, 42], stepPt: 16 }
          : b.type === 'h2' ? { fontSize: 11.5, bold: true, color: '#0284c7', rgb: [2, 132, 199], stepPt: 15 }
          : b.type === 'h3' ? { fontSize: 10.2, bold: true, color: '#0d9488', rgb: [13, 148, 136], stepPt: 14.5 }
          : b.type === 'code' ? { fontSize: 8, bold: false, mono: true, color: '#1e293b', rgb: [30, 41, 59], stepPt: 11 }
          : { fontSize: 9.2, bold: false, color: '#334155', rgb: [51, 65, 85], stepPt: 12.8 };
        const indent = b.type === 'li' ? 10 : 0;
        const prep = _preparePdfText(doc, b.text, { ...bStyle, widthPt: contentW - indent, align: textAlign });
        if (!prep.raster && !prep.lines.length) continue;
        ensureSpace(prep.heightPt + 6);
        _drawPreparedText(doc, prep, margin + (isRtl ? 0 : indent), state.y, bStyle);
        state.y += prep.heightPt + (b.type.startsWith('h') ? 6 : 4);
      }
    }

    // Column Statistics Table (bordered, multi-line wrapped — zero truncation/overlap!)
    if (colEntries.length) {
      doc.addPage();
      state.y = contentTopY;
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(14);
      doc.setTextColor(14, 26, 38);
      doc.text('Column Statistics', margin, state.y);
      doc.setDrawColor(92, 176, 245);
      doc.setLineWidth(1.2);
      doc.line(margin, state.y + 5, pageW - margin, state.y + 5);
      state.y += 18;

      const statRows = colEntries.map(([name, info]) => {
        const dtype = String(info?.dtype || '').replace('datetime64[ns]', 'datetime').replace('object', 'text').replace('float64', 'float').replace('int64', 'int');
        const miss = info?.n_missing ? `${info.n_missing} (${info.pct_missing ?? 0}%)` : '0';
        const summary = info?.is_numeric
          ? `mean: ${Number(info.mean).toFixed(2)}\nmedian: ${Number(info.median).toFixed(2)}\nstd: ${Number(info.std).toFixed(2)}`
          : Object.keys(info?.top_values || {}).slice(0, 3).join(', ') || 'categorical';
        return [String(name), dtype, String(info?.n_unique ?? 0), miss, summary];
      });
      _drawPdfTable(
        doc,
        ['Column', 'Type', 'Unique', 'Missing', 'Key Statistics'],
        statRows,
        state,
        { fixedWidths: [138, 64, 52, 74, contentW - 328] }
      );
    }

    // Embedded high-res Plotly PNG charts (2 per page, watermarked)
    const charts = Array.isArray(results?.charts) ? results.charts : [];
    let chartsEmbedded = 0;
    let chartsFailed = 0;
    if (charts.length) {
      doc.addPage();
      state.y = contentTopY;
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(14);
      doc.setTextColor(14, 26, 38);
      doc.text('Visualizations', margin, state.y);
      doc.setDrawColor(92, 176, 245);
      doc.setLineWidth(1.2);
      doc.line(margin, state.y + 5, pageW - margin, state.y + 5);
      state.y += 18;

      const imgH = 262;
      for (let i = 0; i < charts.length; i++) {
        const ch = charts[i];
        ensureSpace(imgH + 38);
        doc.setDrawColor(203, 213, 225);
        doc.setLineWidth(0.7);
        doc.setFillColor(255, 255, 255);
        doc.roundedRect(margin, state.y, contentW, imgH + 26, 4, 4, 'FD');
        const titlePrep = _preparePdfText(doc, ch?.title || `Chart ${i + 1}`, { fontSize: 9.5, bold: true, color: '#0f172a', rgb: [15, 23, 42], widthPt: contentW - 20, align: textAlign });
        _drawPreparedText(doc, titlePrep, margin + 10, state.y + 15, { fontSize: 9.5, bold: true, rgb: [15, 23, 42] });
        try {
          const dataUrl = await _renderChartLightPng(ch);
          doc.addImage(dataUrl, 'PNG', margin + 8, state.y + 22, contentW - 16, imgH - 4, undefined, 'FAST');
          chartsEmbedded += 1;
        } catch {
          chartsFailed += 1;
          doc.setFont('helvetica', 'italic');
          doc.setFontSize(9);
          doc.setTextColor(100, 116, 139);
          doc.text('Chart image could not be rendered in this browser.', margin + 16, state.y + imgH / 2);
        }
        state.y += imgH + 38;
      }
    }

    _applyPdfBrandingAndWatermark(doc, {
      filename: results?.filename || 'Dataset Report',
      reportId,
      analyzedAt,
      pageW,
      pageH,
      margin,
    });

    doc.save(`autolysis_${_safeStem(results?.filename, 'report')}.pdf`);
    return { mode: 'client', chartsEmbedded, chartsFailed, durationMs: Math.round(performance.now() - started) };
  }

  // ─── Standalone Interactive HTML Export (XSS-safe) ─────────────────────────
  function _formatInlineSafe(escaped) {
    return escaped
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\*([^*]+)\*/g, '<em>$1</em>');
  }

  function _safeMarkdownOffline(md) {
    const lines = String(md || '').replace(/\r\n/g, '\n').split('\n');
    const out = [];
    let inList = false;
    let inCode = false;
    let quoteBuf = [];
    const closeList = () => { if (inList) { out.push('</ul>'); inList = false; } };
    const flushQuote = () => {
      if (!quoteBuf.length) return;
      const joined = quoteBuf.join(' ');
      const isUnverified = /unverified\s*[—–-]\s*check stats|unverified numeric claims/i.test(joined);
      out.push(`<blockquote${isUnverified ? ' class="callout-unverified"' : ''}>${_formatInlineSafe(_esc(joined))}</blockquote>`);
      quoteBuf = [];
    };
    for (const raw of lines) {
      const t = raw.trim();
      if (t.startsWith('```')) {
        closeList();
        flushQuote();
        if (!inCode) { out.push('<pre><code>'); inCode = true; }
        else { out.push('</code></pre>'); inCode = false; }
        continue;
      }
      if (inCode) { out.push(_esc(raw)); continue; }
      if (!t) { closeList(); flushQuote(); continue; }
      if (t.startsWith('> ')) {
        closeList();
        quoteBuf.push(t.slice(2));
        continue;
      }
      flushQuote();
      if (/^---+$/.test(t)) { closeList(); out.push('<hr>'); continue; }
      if (t.startsWith('### ')) { closeList(); out.push(`<h3>${_formatInlineSafe(_esc(t.slice(4)))}</h3>`); continue; }
      if (t.startsWith('## ')) { closeList(); out.push(`<h2>${_formatInlineSafe(_esc(t.slice(3)))}</h2>`); continue; }
      if (t.startsWith('# ')) { closeList(); out.push(`<h1>${_formatInlineSafe(_esc(t.slice(2)))}</h1>`); continue; }
      if (/^[-*+]\s+/.test(t)) {
        if (!inList) { out.push('<ul>'); inList = true; }
        out.push(`<li>${_formatInlineSafe(_esc(t.replace(/^[-*+]\s+/, '')))}</li>`);
        continue;
      }
      closeList();
      out.push(`<p>${_formatInlineSafe(_esc(t))}</p>`);
    }
    closeList();
    flushQuote();
    if (inCode) out.push('</code></pre>');
    return out.join('\n');
  }

  function exportStandaloneHtml({ results }) {
    if (!results) throw new Error('Run an analysis first to export HTML.');
    const lang = document.documentElement.lang || 'en';
    const dir = document.documentElement.dir || (lang === 'ar' ? 'rtl' : 'ltr');
    const filename = results.filename || 'Analysis Report';
    const model = window.AUTOLYSIS_CONFIG?.geminiModel || 'gemini-3.5-flash-lite';
    const colRows = Object.entries(results.column_info || {}).map(([col, info]) => {
      const stats = info?.is_numeric
        ? `mean=${Number(info.mean).toFixed(3)}, std=${Number(info.std).toFixed(3)}, median=${Number(info.median).toFixed(3)}`
        : Object.keys(info?.top_values || {}).slice(0, 3).join(', ');
      return `<tr><td><code><bdi dir="ltr">${_esc(col)}</bdi></code></td><td><bdi dir="ltr">${_esc(info?.dtype || '')}</bdi></td><td><bdi dir="ltr">${_esc(info?.n_unique ?? 0)}</bdi></td><td><bdi dir="ltr">${_esc(info?.n_missing ?? 0)} (${_esc(info?.pct_missing ?? 0)}%)</bdi></td><td><bdi dir="ltr">${_esc(stats)}</bdi></td></tr>`;
    }).join('');
    const cr = results.cleaning_report;
    const cleanHtml = cr ? `<section class="card"><h2>Cleaning Recipe &amp; Results</h2><p>Rows: <bdi dir="ltr">${_esc(cr.rows_before)} &rarr; ${_esc(cr.rows_after)}</bdi> &middot; Cols: <bdi dir="ltr">${_esc(cr.cols_before)} &rarr; ${_esc(cr.cols_after)}</bdi></p>${(cr.rule_results || []).length ? `<ul>${cr.rule_results.map(r => `<li><strong><bdi dir="ltr">${_esc(r.rule)}</bdi></strong> (${r.enabled ? 'enabled' : 'skipped'}): ${_esc(r.summary)}</li>`).join('')}</ul>` : ''}<pre><code>${_esc(JSON.stringify(cr.recipe || {}, null, 2))}</code></pre></section>` : '';
    const anom = results.anomaly_data;
    const anomHtml = anom && !anom.error ? `<section class="card"><h2>Anomaly Detection (Isolation Forest)</h2><p><strong><bdi dir="ltr">${_esc(anom.anomaly_count ?? 0)}</bdi></strong> anomalies (<bdi dir="ltr">${_esc(anom.anomaly_pct ?? 0)}%</bdi>) &middot; contamination: <code><bdi dir="ltr">${_esc(anom.contamination_used ?? '--')}</bdi></code></p></section>` : '';
    const charts = Array.isArray(results.charts) ? results.charts : [];
    const safeChartsJson = safeJsonForScript(charts);
    const chartSlots = charts.map((ch, i) => `<article class="chart-card"><h3>${_esc(ch?.title || `Chart ${i + 1}`)}</h3><div id="c-${i}" class="chart-box"></div></article>`).join('');

    const html = `<!DOCTYPE html>
<html lang="${_esc(lang)}" dir="${_esc(dir)}">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>${_esc(filename)} — Autolysis Report</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Noto+Sans+Arabic:wght@400;500;600;700&family=Noto+Sans+Devanagari:wght@400;500;600;700&display=swap">
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js" defer></script>
<style>
body{margin:0;padding:24px;background:#081119;color:#eaf3fa;font:15px/1.6 'Inter','Noto Sans Arabic','Noto Sans Devanagari',system-ui,sans-serif}
blockquote{border-inline-start:3px solid #8ecaff;padding:8px 14px;margin:12px 0;background:#142333;border-radius:6px}blockquote.callout-unverified{border-inline-start-color:#ffcf9e;background:#2c1e12;color:#ffe1c2}bdi{unicode-bidi:isolate}
.wrap{max-width:1120px;margin:0 auto}
.hero,.card,.chart-card{background:#0e1a26;border:1px solid rgba(148,184,212,.2);border-radius:12px;padding:20px;margin-bottom:18px}
h1,h2,h3{margin:0 0 10px;line-height:1.25}h1{font-size:1.7rem}h2{color:#8ecaff;font-size:1.2rem;border-bottom:1px solid rgba(148,184,212,.14);padding-bottom:6px}h3{color:#7ef2e0;font-size:1rem}
code,pre{font-family:ui-monospace,Consolas,monospace}code{background:#142333;padding:2px 5px;border-radius:4px;font-size:.86em;color:#7ef2e0}
pre{background:#0b1620;padding:12px;border-radius:8px;overflow:auto;direction:ltr;text-align:left}
table{width:100%;border-collapse:collapse;font-size:.86rem}th,td{padding:8px 10px;border:1px solid rgba(148,184,212,.16);text-align:start}th{background:#142333;color:#8ecaff}
.table-wrap{overflow-x:auto}.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}.chart-box{min-height:300px}.offline{padding:16px;color:#ffcf9e;font-size:.88rem}
.meta{color:#82a4be;font-size:.84rem}@media print{body{background:#fff;color:#111}.hero,.card,.chart-card{background:#fff;border-color:#cbd5e1}}
</style>
</head>
<body>
<div class="wrap">
<header class="hero"><h1>${_esc(filename)}</h1><p class="meta">Autolysis v2 Standalone Report &middot; ${_esc(results.created_at || new Date().toISOString())} &middot; Model: ${_esc(model)} (aggregate-only payload)</p></header>
${cleanHtml}
<section class="card"><h2>Executive Narrative</h2>${_safeMarkdownOffline(results.readme || '')}</section>
${anomHtml}
<section class="card"><h2>Column Statistics</h2><div class="table-wrap"><table><thead><tr><th>Column</th><th>Type</th><th>Unique</th><th>Missing</th><th>Summary</th></tr></thead><tbody>${colRows}</tbody></table></div></section>
<section class="card"><h2>Interactive Charts</h2><div id="charts-offline-note" class="offline" hidden>Plotly CDN could not be loaded (offline mode). Tables, narrative, and cleaning recipe remain fully readable.</div><div class="charts">${chartSlots || '<p class="meta">No charts in this report.</p>'}</div></section>
<footer class="meta">Methodology: Polars deterministic statistics, scikit-learn Isolation Forest &amp; KMeans (seeded, capped sample), and aggregate-only AI narrative. Note: If an anomalies table appears above, it contains flagged sample rows from your own exported dataset.</footer>
</div>
<script type="application/json" id="autolysis-chart-data">${safeChartsJson}</script>
<script>
window.addEventListener('DOMContentLoaded',function(){
  var el=document.getElementById('autolysis-chart-data');
  var charts=[];
  try{charts=JSON.parse(el?el.textContent:'[]');}catch(e){charts=[];}
  if(!charts.length)return;
  if(!window.Plotly){var n=document.getElementById('charts-offline-note');if(n)n.hidden=false;return;}
  var isRtl=document.documentElement.dir==='rtl';
  var revTypes={bar:1,boxplot:1,corr_bar:1,histogram:1};
  charts.forEach(function(ch,i){
    var target=document.getElementById('c-'+i);
    if(!target||!ch||!ch.figure)return;
    var isHoriz=(ch.figure.data||[]).some(function(t){return t&&t.type==='bar'&&t.orientation==='h';});
    var layout=Object.assign({},ch.figure.layout||{},{paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{family:'Inter,"Noto Sans Arabic","Noto Sans Devanagari",system-ui,sans-serif',color:'#eaf3fa',size:11},height:320,margin:isRtl?{l:20,r:56,t:16,b:48}:{l:48,r:20,t:16,b:48}});
    if(isRtl){layout.yaxis=Object.assign({},layout.yaxis||{},{side:'right',automargin:true});layout.legend=Object.assign({},layout.legend||{},{x:1,xanchor:'right',orientation:'h'});layout.hoverlabel=Object.assign({},layout.hoverlabel||{},{align:'right'});if(revTypes[ch.type]&&!isHoriz){layout.xaxis=Object.assign({},layout.xaxis||{},{autorange:'reversed'});}}
    Plotly.newPlot(target,ch.figure.data||[],layout,{responsive:true,displaylogo:false}).catch(function(){});
  });
});
</script>
</body>
</html>`;

    const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
    _triggerBlobDownload(blob, `autolysis_${_safeStem(filename, 'report')}.html`);
  }

  window.ExportModule = {
    exportChartPdf,
    exportStandaloneHtml,
    downloadRecipe,
    applyCleaningPreview,
    downloadClientCleanedCsv,
    sanitizeCsvCell,
    safeJsonForScript,
    DEFAULT_RECIPE,
    validateCleaningRecipe,
  };
})();
