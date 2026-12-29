/**
 * static/js/pyodide_stats_client.js — Autolysis v3 (Phase 3)
 * Strict opt-in desktop Web Worker client for client-side scipy hypothesis tests.
 *
 * Guarantees:
 *   - 0 KB Pyodide downloaded on initial page load.
 *   - Blocks saveData / 2g / 3g connections & CSV files > 20 MB.
 *   - Warns on low-memory devices (deviceMemory <= 4 GB).
 *   - Terminates worker cleanly after 30s timeout or user cancel.
 *   - Executes strictly in browser (0 raw rows uploaded, 0 MB server RAM).
 */
(function () {
  'use strict';

  const PYODIDE_VERSION = '314.0.8';
  const PYODIDE_INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
  const MAX_CSV_BYTES = 20 * 1024 * 1024;
  const RUN_TIMEOUT_MS = 30_000;
  const SUPPORTED_TESTS = new Set(['welch_t', 'mannwhitney', 'chi_square', 'anova', 'ols']);

  let _worker = null;
  let _reqId = 0;

  function checkSupport() {
    const reasons = [];
    const supported = typeof WebAssembly === 'object' && typeof Worker === 'function';
    if (!supported) reasons.push('WebAssembly or Web Workers are unavailable.');
    const conn = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
    const blockedNetwork = Boolean(conn?.saveData || conn?.effectiveType === '2g' || conn?.effectiveType === '3g');
    if (blockedNetwork) reasons.push('Data-saver or slow (2G/3G) connection detected — Pyodide (~20–40 MB) is blocked.');
    const mem = navigator.deviceMemory;
    const lowMemory = typeof mem === 'number' && mem <= 4;
    if (lowMemory) reasons.push(`Low device memory (${mem} GB detected) — desktop with >=8 GB RAM recommended.`);
    return {
      supported: supported && !blockedNetwork,
      lowMemory,
      blockedNetwork,
      reasons,
      downloadNote: '~20–40 MB one-time SciPy runtime (cached by browser)',
      maxMb: 20,
      version: PYODIDE_VERSION,
    };
  }

  function validateInput(fileOrText, testKind, colA, colB) {
    if (!SUPPORTED_TESTS.has(testKind)) {
      throw new Error('Choose a valid statistical test.');
    }
    if (!colA || !colB) {
      throw new Error('Select both input columns before running the test.');
    }
    const sizeBytes = typeof fileOrText === 'string'
      ? new Blob([fileOrText]).size
      : Number(fileOrText?.size || 0);
    if (!sizeBytes) throw new Error('Load a CSV dataset first (<= 20 MB).');
    if (sizeBytes > MAX_CSV_BYTES) {
      throw new Error('Pyodide Stats Lab is capped at 20 MB CSV files to prevent browser tab crashes.');
    }
  }

  function cancel() {
    if (_worker) {
      try { _worker.terminate(); } catch {}
      _worker = null;
    }
  }

  async function runTest({ file = null, csvText = '', testKind, colA, colB, onStatus = null }) {
    const sup = checkSupport();
    if (!sup.supported) {
      throw new Error(sup.reasons.join(' ') || 'Pyodide Stats Lab unavailable in this browser.');
    }
    const source = file || csvText;
    validateInput(source, testKind, colA, colB);
    const text = file ? await file.text() : String(csvText);

    if (!_worker) {
      _worker = new Worker('/static/js/pyodide_worker.js');
    }
    const id = ++_reqId;

    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        cancel();
        reject(new Error('Statistical computation exceeded 30s timeout and was terminated cleanly.'));
      }, RUN_TIMEOUT_MS);

      const handleMsg = event => {
        const msg = event.data || {};
        if (msg.type === 'status' && typeof onStatus === 'function') {
          onStatus(String(msg.message || 'Working…'));
          return;
        }
        if (msg.id !== id) return;
        clearTimeout(timer);
        _worker?.removeEventListener('message', handleMsg);
        _worker?.removeEventListener('error', handleErr);
        if (msg.type === 'result') resolve(msg.result);
        else reject(new Error(msg.error || 'Statistical test failed.'));
      };
      const handleErr = err => {
        clearTimeout(timer);
        cancel();
        reject(new Error(err?.message || 'Pyodide worker crashed or blocked by CSP.'));
      };

      _worker.addEventListener('message', handleMsg);
      _worker.addEventListener('error', handleErr);
      _worker.postMessage({
        id,
        type: 'run_test',
        indexUrl: PYODIDE_INDEX_URL,
        csvText: text,
        testKind,
        colA,
        colB,
      });
    });
  }

  window.PyodideStatsLab = {
    checkSupport,
    validateInput,
    runTest,
    cancel,
    PYODIDE_VERSION,
    PYODIDE_INDEX_URL,
    MAX_CSV_BYTES,
    SUPPORTED_TESTS: Array.from(SUPPORTED_TESTS),
  };
})();
