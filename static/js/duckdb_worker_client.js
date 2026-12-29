/**
 * static/js/duckdb_worker_client.js — Autolysis v2 (Phase 3)
 * Lazy-loaded single-threaded DuckDB-WASM Web Worker engine.
 *
 * Guarantees:
 *   - 0 KB .wasm downloaded on landing page load (loads only on ensureReady()).
 *   - Single-threaded bundles only (eh or mvp — NO COI/SharedArrayBuffer/COOP required).
 *   - Dual read-only SQL allowlist validation matching services/sql_validator.py.
 *   - Bounded query timeout (10 s) with worker termination & clean reset.
 *   - Output row cap (1,000 rows) to protect browser memory.
 */
(function () {
  'use strict';

  const DUCKDB_VERSION = '1.32.0';
  const ESM_URL = `https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@${DUCKDB_VERSION}/+esm`;
  const DIST_BASE = `https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@${DUCKDB_VERSION}/dist`;
  const SINGLE_THREADED_BUNDLES = Object.freeze({
    mvp: {
      mainModule: `${DIST_BASE}/duckdb-mvp.wasm`,
      mainWorker: `${DIST_BASE}/duckdb-browser-mvp.worker.js`,
    },
    eh: {
      mainModule: `${DIST_BASE}/duckdb-eh.wasm`,
      mainWorker: `${DIST_BASE}/duckdb-browser-eh.worker.js`,
    },
  });

  const MAX_SQL_LENGTH = 4000;
  const MAX_FILE_WARN_BYTES = 50 * 1024 * 1024;
  const DEFAULT_TIMEOUT_MS = 10000;
  const DEFAULT_MAX_ROWS = 1000;

  const FORBIDDEN_KEYWORDS = new Set([
    'insert', 'update', 'delete', 'drop', 'alter', 'create', 'truncate',
    'replace', 'merge', 'copy', 'export', 'import', 'attach', 'detach',
    'install', 'load', 'pragma', 'set', 'reset', 'call', 'execute',
    'prepare', 'deallocate', 'vacuum', 'checkpoint', 'use', 'show',
    'describe', 'summarize', 'grant', 'revoke', 'begin', 'commit',
    'rollback', 'savepoint', 'listen', 'notify', 'transaction', 'httpfs',
    'force', 'secret', 'secrets', 'extension', 'extensions',
  ]);

  const FORBIDDEN_FUNCTIONS = new Set([
    'read_csv', 'read_csv_auto', 'read_parquet', 'read_json', 'read_json_auto',
    'read_ndjson', 'read_ndjson_auto', 'read_xlsx', 'read_blob', 'read_text',
    'glob', 'http_get', 'http_post', 'getenv', 'current_setting',
    'duckdb_settings', 'duckdb_secrets', 'duckdb_databases', 'duckdb_extensions',
    'sqlite_scan', 'postgres_scan', 'mysql_scan', 'iceberg_scan', 'delta_scan',
    'sniff_csv', 'parquet_scan', 'parquet_metadata', 'parquet_schema',
    'st_read', 'excel_text', 'system', 'shell', 'popen',
  ]);

  const URI_SCHEME_RE = /^(?:https?|ftp|file|s3a?|gs|hf|az|abfss?|r2|oci):\/\//i;
  const SAFE_TABLE_RE = /^[A-Za-z_][A-Za-z0-9_]{0,63}$/;
  const ALLOWED_JOIN_TYPES = new Set(['LEFT', 'INNER', 'FULL']);

  let _duckdb = null;
  let _db = null;
  let _conn = null;
  let _worker = null;
  let _initPromise = null;
  // Map<tableName, { name, filename, rowCount, columns: [{name, type}], sourceKind, source }>
  const _tables = new Map();

  function _quoteIdent(name) {
    return '"' + String(name).replace(/\x00/g, '').replace(/"/g, '""') + '"';
  }

  function _sanitizeTableName(raw, fallback = 'dataset') {
    const base = String(raw || fallback)
      .replace(/\.[^/.]+$/, '')
      .replace(/[^A-Za-z0-9_]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .toLowerCase();
    let out = base || fallback;
    if (!/^[A-Za-z_]/.test(out)) out = 't_' + out;
    return out.slice(0, 60);
  }

  function _toJsCell(val) {
    if (val === null || val === undefined) return null;
    if (typeof val === 'bigint') {
      const asNum = Number(val);
      return Number.isSafeInteger(asNum) ? asNum : val.toString();
    }
    if (val instanceof Date) return val.toISOString();
    if (typeof val === 'object' && typeof val.toJSON === 'function') {
      try { return val.toJSON(); } catch { return String(val); }
    }
    return val;
  }

  /**
   * Detect browser capability and constrained mobile/bandwidth conditions.
   */
  function checkSupport() {
    const supported = typeof WebAssembly === 'object'
      && typeof WebAssembly.instantiate === 'function'
      && typeof Worker === 'function';
    const reasons = [];
    let constrained = false;

    if (!supported) {
      reasons.push('WebAssembly or Web Workers are unavailable in this browser.');
    }
    const nav = typeof navigator !== 'undefined' ? navigator : {};
    if (typeof nav.deviceMemory === 'number' && nav.deviceMemory <= 2) {
      constrained = true;
      reasons.push(`Low device memory (${nav.deviceMemory} GB detected).`);
    }
    const conn = nav.connection || nav.mozConnection || nav.webkitConnection;
    if (conn?.saveData) {
      constrained = true;
      reasons.push('Data Saver mode is enabled.');
    }
    if (conn?.effectiveType === '2g' || conn?.effectiveType === '3g' || conn?.effectiveType === 'slow-2g') {
      constrained = true;
      reasons.push(`Slow network detected (${conn.effectiveType}).`);
    }
    return {
      supported,
      constrained,
      reasons,
      wasmVersion: DUCKDB_VERSION,
      wasmSizeNote: '~5.0 MB Brotli-compressed download (cached by browser)',
      maxRecommendedFileBytes: MAX_FILE_WARN_BYTES,
    };
  }

  /**
   * Mirror services/sql_validator.py validate_readonly_sql() client-side.
   */
  function validateReadonlySql(rawSql) {
    if (typeof rawSql !== 'string') {
      return { valid: false, sql: '', error: 'SQL query must be a string.' };
    }
    if (rawSql.length > MAX_SQL_LENGTH) {
      return { valid: false, sql: '', error: `SQL query exceeds maximum length (${MAX_SQL_LENGTH} chars).` };
    }
    let cleaned = rawSql.trim();
    if (cleaned.startsWith('```')) {
      cleaned = cleaned.replace(/^```[A-Za-z0-9_-]*\s*/, '').replace(/\s*```$/, '').trim();
    }
    if (cleaned.endsWith(';')) cleaned = cleaned.slice(0, -1).trim();
    if (!cleaned) return { valid: false, sql: '', error: 'SQL query cannot be empty.' };

    const tokens = [];
    let i = 0;
    const n = cleaned.length;
    while (i < n) {
      const ch = cleaned[i];
      if (/\s/.test(ch)) { i += 1; continue; }
      if (ch === '\x00') return { valid: false, sql: '', error: 'SQL must not contain null bytes.' };
      if (ch === '-' && cleaned[i + 1] === '-') {
        return { valid: false, sql: '', error: "SQL comments ('--') are not allowed." };
      }
      if (ch === '/' && cleaned[i + 1] === '*') {
        return { valid: false, sql: '', error: "SQL block comments ('/* */') are not allowed." };
      }
      if (ch === ';') {
        return { valid: false, sql: '', error: 'Only a single read-only SQL statement is allowed.' };
      }
      if (ch === "'") {
        let j = i + 1;
        let val = '';
        let closed = false;
        while (j < n) {
          if (cleaned[j] === "'") {
            if (cleaned[j + 1] === "'") { val += "'"; j += 2; continue; }
            closed = true; j += 1; break;
          }
          val += cleaned[j]; j += 1;
        }
        if (!closed) return { valid: false, sql: '', error: 'Unterminated string literal in SQL.' };
        tokens.push({ kind: 'string', val });
        i = j;
        continue;
      }
      if (ch === '"') {
        let j = i + 1;
        let val = '';
        let closed = false;
        while (j < n) {
          if (cleaned[j] === '"') {
            if (cleaned[j + 1] === '"') { val += '"'; j += 2; continue; }
            closed = true; j += 1; break;
          }
          val += cleaned[j]; j += 1;
        }
        if (!closed) return { valid: false, sql: '', error: 'Unterminated quoted identifier in SQL.' };
        tokens.push({ kind: 'ident', val });
        i = j;
        continue;
      }
      if (/[A-Za-z_]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_]/.test(cleaned[j])) j += 1;
        tokens.push({ kind: 'word', val: cleaned.slice(i, j) });
        i = j;
        continue;
      }
      tokens.push({ kind: 'punct', val: ch });
      i += 1;
    }

    if (!tokens.length) return { valid: false, sql: '', error: 'SQL query cannot be empty.' };
    if (tokens[0].kind !== 'word' || !['select', 'with'].includes(tokens[0].val.toLowerCase())) {
      return { valid: false, sql: '', error: 'Only read-only SELECT or WITH queries are allowed.' };
    }

    let prevWord = '';
    for (let idx = 0; idx < tokens.length; idx++) {
      const tok = tokens[idx];
      if (tok.kind === 'word') {
        const low = tok.val.toLowerCase();
        if (FORBIDDEN_KEYWORDS.has(low)) {
          return { valid: false, sql: '', error: `Forbidden SQL keyword detected: ${tok.val.toUpperCase()}.` };
        }
        if (FORBIDDEN_FUNCTIONS.has(low)) {
          return { valid: false, sql: '', error: `Forbidden SQL function or table reader: ${tok.val}.` };
        }
        prevWord = low;
      } else if (tok.kind === 'ident') {
        if (FORBIDDEN_FUNCTIONS.has(tok.val.toLowerCase())) {
          return { valid: false, sql: '', error: `Forbidden SQL function or table reader: ${tok.val}.` };
        }
        prevWord = '';
      } else if (tok.kind === 'string') {
        if (prevWord === 'from' || prevWord === 'join') {
          return { valid: false, sql: '', error: 'Reading external files or URLs in FROM/JOIN is not allowed.' };
        }
        if (URI_SCHEME_RE.test(tok.val.trim()) && idx > 0 && tokens[idx - 1].kind === 'punct' && tokens[idx - 1].val === '(') {
          return { valid: false, sql: '', error: 'External URLs inside SQL function calls are not allowed.' };
        }
        prevWord = '';
      } else if (tok.kind === 'punct' && tok.val !== ',' && tok.val !== '(') {
        prevWord = '';
      }
    }

    return { valid: true, sql: cleaned, error: '' };
  }

  /**
   * Lazily initialize single-threaded DuckDB-WASM inside a Blob Web Worker.
   */
  async function ensureReady(onProgress) {
    if (_conn) return true;
    if (_initPromise) return _initPromise;

    const support = checkSupport();
    if (!support.supported) {
      throw new Error(support.reasons[0] || 'DuckDB-WASM is not supported in this browser.');
    }

    _initPromise = (async () => {
      if (typeof onProgress === 'function') onProgress('Loading DuckDB-WASM engine (~5 MB, cached)…');
      _duckdb = await import(ESM_URL);
      const bundle = await _duckdb.selectBundle(SINGLE_THREADED_BUNDLES);
      const workerBlob = new Blob([`importScripts("${bundle.mainWorker}");`], { type: 'text/javascript' });
      const workerUrl = URL.createObjectURL(workerBlob);
      try {
        _worker = new Worker(workerUrl);
        const logger = new _duckdb.VoidLogger();
        _db = new _duckdb.AsyncDuckDB(logger, _worker);
        await _db.instantiate(bundle.mainModule, null);
        _conn = await _db.connect();
      } finally {
        URL.revokeObjectURL(workerUrl);
      }
      if (typeof onProgress === 'function') onProgress('Local SQL engine ready.');
      return true;
    })();

    try {
      return await _initPromise;
    } catch (err) {
      terminate();
      throw err;
    }
  }

  function terminate() {
    try { _conn?.close?.(); } catch {}
    try { _db?.terminate?.(); } catch {}
    try { _worker?.terminate?.(); } catch {}
    _conn = null;
    _db = null;
    _worker = null;
    _initPromise = null;
    _tables.clear();
  }

  async function _inspectTable(tableName) {
    const qName = _quoteIdent(tableName);
    const schemaRes = await _conn.query(`PRAGMA table_info(${qName})`);
    const columns = schemaRes.toArray().map(row => ({
      name: String(row.name),
      type: String(row.type || 'VARCHAR'),
    }));
    const countRes = await _conn.query(`SELECT COUNT(*) AS cnt FROM ${qName}`);
    const rowCount = Number(_toJsCell(countRes.toArray()[0]?.cnt) || 0);
    return { columns, rowCount };
  }

  async function registerFile(rawTableName, file, onProgress) {
    if (!file) throw new Error('No file provided.');
    const tableName = _sanitizeTableName(rawTableName || file.name, 'dataset');
    const ext = (file.name.split('.').pop() || '').toLowerCase();
    if (!['csv', 'tsv', 'json', 'parquet'].includes(ext)) {
      throw new Error(`Unsupported local SQL format ".${ext}". Use CSV, TSV, JSON, or Parquet.`);
    }
    if (file.size > MAX_FILE_WARN_BYTES && typeof onProgress === 'function') {
      onProgress('Large file (>50 MB): browser memory may be constrained.');
    }

    await ensureReady(onProgress);
    const virtualName = `${tableName}.${ext}`;
    const qTable = _quoteIdent(tableName);
    await _db.registerFileHandle(virtualName, file, _duckdb.DuckDBDataProtocol.BROWSER_FILEREADER, true);
    const safeVName = `'${virtualName.replace(/'/g, "''")}'`;

    await _conn.query(`DROP TABLE IF EXISTS ${qTable}`);
    if (ext === 'csv') {
      await _conn.query(`CREATE TABLE ${qTable} AS SELECT * FROM read_csv_auto(${safeVName})`);
    } else if (ext === 'tsv') {
      await _conn.query(`CREATE TABLE ${qTable} AS SELECT * FROM read_csv_auto(${safeVName}, delim='\\t')`);
    } else if (ext === 'json') {
      await _conn.query(`CREATE TABLE ${qTable} AS SELECT * FROM read_json_auto(${safeVName})`);
    } else if (ext === 'parquet') {
      await _conn.query(`CREATE TABLE ${qTable} AS SELECT * FROM read_parquet(${safeVName})`);
    }

    const meta = await _inspectTable(tableName);
    const entry = {
      name: tableName,
      filename: file.name,
      sizeBytes: file.size,
      rowCount: meta.rowCount,
      columns: meta.columns,
    };
    _tables.set(tableName, entry);
    return entry;
  }

  async function registerRows(rawTableName, rows, columns, label = 'preview_rows', onProgress) {
    if (!Array.isArray(rows) || !rows.length) {
      throw new Error('No rows available to register in DuckDB-WASM.');
    }
    const tableName = _sanitizeTableName(rawTableName, 'dataset');
    await ensureReady(onProgress);

    const cols = Array.isArray(columns) && columns.length ? columns : Object.keys(rows[0] || {});
    const normalized = rows.map(r => {
      const obj = {};
      for (const c of cols) obj[c] = r?.[c] === undefined ? null : r[c];
      return obj;
    });
    const virtualName = `${tableName}.json`;
    await _db.registerFileText(virtualName, JSON.stringify(normalized));
    const qTable = _quoteIdent(tableName);
    const safeVName = `'${virtualName.replace(/'/g, "''")}'`;
    await _conn.query(`DROP TABLE IF EXISTS ${qTable}`);
    await _conn.query(`CREATE TABLE ${qTable} AS SELECT * FROM read_json_auto(${safeVName})`);

    const meta = await _inspectTable(tableName);
    const entry = {
      name: tableName,
      filename: label,
      sizeBytes: 0,
      rowCount: meta.rowCount,
      columns: meta.columns,
    };
    _tables.set(tableName, entry);
    return entry;
  }

  function dropTable(tableName) {
    _tables.delete(tableName);
    if (_conn && SAFE_TABLE_RE.test(tableName)) {
      _conn.query(`DROP TABLE IF EXISTS ${_quoteIdent(tableName)}`).catch(() => {});
    }
  }

  function getRegisteredTables() {
    return Array.from(_tables.values()).map(t => ({
      name: t.name,
      filename: t.filename,
      sizeBytes: t.sizeBytes,
      rowCount: t.rowCount,
      columns: t.columns.slice(),
    }));
  }

  async function _runInternalQuery(sql, timeoutMs = DEFAULT_TIMEOUT_MS, maxRows = DEFAULT_MAX_ROWS) {
    const started = performance.now();
    let timer = null;
    const queryPromise = _conn.query(sql);
    const timeoutPromise = new Promise((_, reject) => {
      timer = setTimeout(() => {
        // Terminate runaway worker cleanly so main thread & next session recover
        terminate();
        reject(new Error(`Query timed out after ${Math.round(timeoutMs / 1000)}s and the local worker was reset.`));
      }, timeoutMs);
    });
    try {
      const arrow = await Promise.race([queryPromise, timeoutPromise]);
      clearTimeout(timer);
      const columns = arrow.schema.fields.map(f => f.name);
      const total = arrow.numRows;
      const take = Math.min(total, maxRows);
      const rows = [];
      for (let i = 0; i < take; i++) {
        const rawRow = arrow.get(i);
        const obj = {};
        for (const col of columns) obj[col] = _toJsCell(rawRow[col]);
        rows.push(obj);
      }
      return {
        sql,
        columns,
        rows,
        rowCount: total,
        truncated: total > maxRows,
        durationMs: Math.round(performance.now() - started),
      };
    } catch (err) {
      clearTimeout(timer);
      throw err;
    }
  }

  async function query(rawSql, options = {}) {
    const check = validateReadonlySql(rawSql);
    if (!check.valid) throw new Error(check.error);
    await ensureReady();
    const timeoutMs = Number(options.timeoutMs) || DEFAULT_TIMEOUT_MS;
    const maxRows = Number(options.maxRows) || DEFAULT_MAX_ROWS;
    return _runInternalQuery(check.sql, timeoutMs, maxRows);
  }

  function _normalizeColName(name) {
    return String(name || '').toLowerCase().replace(/[^a-z0-9]+/g, '');
  }

  async function detectJoinCandidates(leftTable, rightTable) {
    await ensureReady();
    const left = _tables.get(leftTable);
    const right = _tables.get(rightTable);
    if (!left || !right) return [];

    const pairs = [];
    for (const lc of left.columns) {
      const ln = _normalizeColName(lc.name);
      for (const rc of right.columns) {
        const rn = _normalizeColName(rc.name);
        if (ln && ln === rn) {
          pairs.push({ leftKey: lc.name, rightKey: rc.name, nameMatch: true });
        } else if (ln && rn && (ln.endsWith('id') || rn.endsWith('id')) && (ln.includes(rn) || rn.includes(ln))) {
          pairs.push({ leftKey: lc.name, rightKey: rc.name, nameMatch: false });
        }
      }
    }

    const candidates = [];
    for (const p of pairs.slice(0, 6)) {
      const ql = _quoteIdent(leftTable);
      const qr = _quoteIdent(rightTable);
      const lk = _quoteIdent(p.leftKey);
      const rk = _quoteIdent(p.rightKey);
      try {
        const sql = `
          WITH l AS (SELECT DISTINCT CAST(${lk} AS VARCHAR) AS k FROM ${ql} WHERE ${lk} IS NOT NULL),
               r AS (SELECT DISTINCT CAST(${rk} AS VARCHAR) AS k FROM ${qr} WHERE ${rk} IS NOT NULL)
          SELECT
            (SELECT COUNT(*) FROM l) AS l_cnt,
            (SELECT COUNT(*) FROM r) AS r_cnt,
            (SELECT COUNT(*) FROM l INNER JOIN r ON l.k = r.k) AS hit
        `;
        const res = await _runInternalQuery(sql, 5000, 1);
        const row = res.rows[0] || {};
        const minDistinct = Math.min(Number(row.l_cnt) || 0, Number(row.r_cnt) || 0);
        const overlapPct = minDistinct > 0 ? Math.round((Number(row.hit || 0) / minDistinct) * 100) : 0;
        const score = (p.nameMatch ? 50 : 20) + Math.round(overlapPct * 0.5);
        candidates.push({ leftKey: p.leftKey, rightKey: p.rightKey, overlapPct, score });
      } catch {
        // Skip incompatible column comparisons cleanly
      }
    }
    return candidates.sort((a, b) => b.score - a.score);
  }

  function _buildJoinSql(leftTable, rightTable, leftKey, rightKey, joinType) {
    const jt = String(joinType || 'LEFT').toUpperCase();
    if (!ALLOWED_JOIN_TYPES.has(jt)) throw new Error(`Unsupported join type: ${joinType}`);
    if (!_tables.has(leftTable) || !_tables.has(rightTable)) {
      throw new Error('Selected join tables are not registered.');
    }
    const ql = _quoteIdent(leftTable);
    const qr = _quoteIdent(rightTable);
    const lk = _quoteIdent(leftKey);
    const rk = _quoteIdent(rightKey);
    return {
      joinType: jt,
      selectSql: `SELECT * FROM ${ql} AS l ${jt} JOIN ${qr} AS r ON CAST(l.${lk} AS VARCHAR) = CAST(r.${rk} AS VARCHAR)`,
      ql, qr, lk, rk,
    };
  }

  async function previewJoin({ leftTable, rightTable, leftKey, rightKey, joinType = 'LEFT', sampleLimit = 25 }) {
    await ensureReady();
    const { selectSql, ql, qr, lk, rk, joinType: jt } = _buildJoinSql(leftTable, rightTable, leftKey, rightKey, joinType);

    const statsSql = `
      SELECT
        (SELECT COUNT(*) FROM ${ql}) AS left_rows,
        (SELECT COUNT(*) FROM ${qr}) AS right_rows,
        (SELECT COUNT(*) - COUNT(DISTINCT CAST(${lk} AS VARCHAR)) FROM ${ql} WHERE ${lk} IS NOT NULL) AS left_dups,
        (SELECT COUNT(*) - COUNT(DISTINCT CAST(${rk} AS VARCHAR)) FROM ${qr} WHERE ${rk} IS NOT NULL) AS right_dups,
        (SELECT COUNT(*) FROM (${selectSql}) AS _j) AS joined_rows
    `;
    const statsRes = await _runInternalQuery(statsSql, DEFAULT_TIMEOUT_MS, 1);
    const s = statsRes.rows[0] || {};
    const leftRows = Number(s.left_rows || 0);
    const rightRows = Number(s.right_rows || 0);
    const leftDuplicates = Number(s.left_dups || 0);
    const rightDuplicates = Number(s.right_dups || 0);
    const joinedRows = Number(s.joined_rows || 0);
    const baseMax = Math.max(leftRows, rightRows, 1);
    const multiplier = Math.round((joinedRows / baseMax) * 100) / 100;
    const fanOutWarning = joinedRows > baseMax * 1.05 || leftDuplicates > 0 || rightDuplicates > 0;

    const sampleRes = await _runInternalQuery(`${selectSql} LIMIT ${Math.min(50, Math.max(5, Number(sampleLimit) || 25))}`, DEFAULT_TIMEOUT_MS, 50);

    return {
      leftTable,
      rightTable,
      leftKey,
      rightKey,
      joinType: jt,
      leftRows,
      rightRows,
      joinedRows,
      leftDuplicates,
      rightDuplicates,
      multiplier,
      fanOutWarning,
      columns: sampleRes.columns,
      sampleRows: sampleRes.rows,
    };
  }

  async function materializeJoinedTable({ leftTable, rightTable, leftKey, rightKey, joinType = 'LEFT', targetTable = 'joined_dataset' }) {
    const preview = await previewJoin({ leftTable, rightTable, leftKey, rightKey, joinType, sampleLimit: 5 });
    const { selectSql } = _buildJoinSql(leftTable, rightTable, leftKey, rightKey, joinType);
    const safeTarget = _sanitizeTableName(targetTable, 'joined_dataset');
    const qTarget = _quoteIdent(safeTarget);
    await _conn.query(`DROP TABLE IF EXISTS ${qTarget}`);
    await _conn.query(`CREATE TABLE ${qTarget} AS ${selectSql}`);
    const meta = await _inspectTable(safeTarget);
    const entry = {
      name: safeTarget,
      filename: `${safeTarget}.csv`,
      sizeBytes: 0,
      rowCount: meta.rowCount,
      columns: meta.columns,
    };
    _tables.set(safeTarget, entry);
    return { table: entry, preview };
  }

  function _csvCell(val) {
    if (window.ExportModule?.sanitizeCsvCell) return window.ExportModule.sanitizeCsvCell(val);
    if (val === null || val === undefined) return '';
    const str = String(val);
    if (/^[=+\-@\t\r]/.test(str) || /^ +[=+\-@\t\r]/.test(str)) return "'" + str;
    return str;
  }

  function _csvQuote(val) {
    const safe = _csvCell(val);
    if (/[",\r\n]/.test(safe)) return `"${safe.replace(/"/g, '""')}"`;
    return safe;
  }

  async function exportJoinedCsv({ leftTable, rightTable, leftKey, rightKey, joinType = 'LEFT', filename = 'joined_dataset.csv', maxRows = 100000 }) {
    const preview = await previewJoin({ leftTable, rightTable, leftKey, rightKey, joinType, sampleLimit: 5 });
    const { selectSql } = _buildJoinSql(leftTable, rightTable, leftKey, rightKey, joinType);
    const dataRes = await _runInternalQuery(`${selectSql} LIMIT ${Math.min(maxRows, 100000)}`, 20000, Math.min(maxRows, 100000));
    const lines = [dataRes.columns.map(_csvQuote).join(',')];
    for (const row of dataRes.rows) {
      lines.push(dataRes.columns.map(col => _csvQuote(row[col])).join(','));
    }
    const safeName = String(filename || 'joined_dataset.csv').replace(/[^A-Za-z0-9._-]+/g, '_');
    const finalName = safeName.endsWith('.csv') ? safeName : `${safeName}.csv`;
    const blob = new Blob([lines.join('\r\n') + '\r\n'], { type: 'text/csv;charset=utf-8' });
    const file = new File([blob], finalName, { type: 'text/csv' });
    return {
      file,
      rowCount: dataRes.rows.length,
      columns: dataRes.columns,
      truncated: dataRes.truncated,
      fanOutWarning: preview.fanOutWarning,
      preview,
    };
  }

  window.DuckDBClient = {
    checkSupport,
    ensureReady,
    terminate,
    registerFile,
    registerRows,
    dropTable,
    getRegisteredTables,
    validateReadonlySql,
    query,
    detectJoinCandidates,
    previewJoin,
    materializeJoinedTable,
    exportJoinedCsv,
    sanitizeTableName: _sanitizeTableName,
    DUCKDB_VERSION,
  };
})();
