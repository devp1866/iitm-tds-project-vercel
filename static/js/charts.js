/**
 * static/js/charts.js
 * Plotly chart rendering, fullscreen expand, and column drill-down modal.
 * Fixes: fullscreen view, debounced column modal, job_id propagation.
 */

(function () {
  'use strict';

  let _charts = [];
  let _jobId = null;
  let _colModalBusy = false; // prevent double-click freeze
  let _expandModal = null;   // fullscreen chart modal element
  let _activeExpandChart = null;

  const CHART_FONT_FAMILY = 'Inter, "Noto Sans Arabic", "Noto Sans Devanagari", system-ui, sans-serif';
  const RTL_REVERSED_TYPES = new Set(['bar', 'boxplot', 'corr_bar', 'histogram']);

  // ─── Plotly Dark Config ──────────────────────────────────────────────────────
  const PLOTLY_CONFIG = {
    responsive: true,
    displayModeBar: true,
    displaylogo: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d'],
    toImageButtonOptions: { format: 'png', scale: 2 },
  };

  const BASE_LAYOUT = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: CHART_FONT_FAMILY, color: '#e4f2fb', size: 11 },
    margin: { l: 48, r: 24, t: 12, b: 48 },
    xaxis: { gridcolor: 'rgba(73,101,128,0.3)', zerolinecolor: 'rgba(73,101,128,0.3)', automargin: true },
    yaxis: { gridcolor: 'rgba(73,101,128,0.3)', zerolinecolor: 'rgba(73,101,128,0.3)', automargin: true },
    legend: { font: { color: '#a8c3d8' }, orientation: 'h', y: -0.2 },
    hoverlabel: { bgcolor: '#0e1a26', bordercolor: '#496580', font: { family: CHART_FONT_FAMILY, color: '#eaf3fa' } },
    colorway: ['#8ecaff', '#7ef2e0', '#ffcf9e', '#496580', '#5cb0f5', '#b2faf0', '#ffe1c2'],
  };

  const TYPE_FALLBACKS = {
    heatmap: 'Heatmap',
    histogram: 'Distribution',
    timeseries: 'Time Series',
    bar: 'Bar Chart',
    scatter: 'Scatter',
    boxplot: 'Box Plot',
    anomaly_scatter: 'Anomaly',
    cluster_scatter: 'Clusters',
    missing_heatmap: 'Missing Data',
    pie: 'Pie',
    corr_bar: 'Correlation',
  };

  // ─── Accessible Portal Info Popovers (Charts + Anomalies) ───────────────────
  const CHART_INFO_GUIDES = {
    heatmap: {
      title: 'Correlation Heatmap',
      shows: 'How strongly every pair of numeric columns moves together, from -1 to +1.',
      read: 'Values near +1 move up together; near -1 move opposite; near 0 have little linear link.',
      check: 'Very high correlations (>0.9) may signal duplicate columns or data leakage before modeling.',
    },
    histogram: {
      title: 'Distribution',
      shows: 'How often values fall into equal numeric ranges (bins) for one column.',
      read: 'Tall bars mark common values. A long tail shows skew or rare extreme entries.',
      check: 'Multiple peaks suggest mixed groups; sudden spikes at 0 or max often mean default placeholders.',
    },
    timeseries: {
      title: 'Time Series',
      shows: 'How a metric changes over time across dates or timestamps.',
      read: 'Follow the line left-to-right (or right-to-left in RTL) to spot upward/downward trends and repeating cycles.',
      check: 'Sharp drops or sudden flatlines often indicate missing reporting days or tracking outages.',
    },
    bar: {
      title: 'Bar Chart',
      shows: 'Counts or totals comparing discrete categories side by side.',
      read: 'Longer bars represent larger values. Categories are usually ordered to highlight top contributors.',
      check: 'Look for dominant top categories or misspelled duplicate labels (e.g., "USA" vs "usa").',
    },
    scatter: {
      title: 'Scatter Plot',
      shows: 'Individual row pairs plotted across two numeric columns.',
      read: 'Tight upward/downward bands show strong relationships; round clouds indicate weak links.',
      check: 'Isolated points far from the main cloud are outliers worth inspecting individually.',
    },
    boxplot: {
      title: 'Box Plot',
      shows: 'Data spread using the median, middle 50% (box), whiskers, and extreme points.',
      read: 'The center line is the median; a taller box means wider spread across typical rows.',
      check: 'Dots outside the whiskers exceed 1.5x IQR — check whether they are real VIPs or entry errors.',
    },
    anomaly_scatter: {
      title: 'Anomaly Detection Plot',
      shows: 'Rows flagged by Isolation Forest as statistically unusual across numeric columns.',
      read: 'Highlighted markers deviate from the normal cluster density even if no single column looks extreme.',
      check: 'Verify flagged rows for fraud, sensor glitches, typos, or genuine high-value edge cases.',
    },
    cluster_scatter: {
      title: 'Cluster Plot',
      shows: 'Natural groups found by KMeans across standardized numeric features.',
      read: 'Colors mark rows sharing similar numeric profiles; separation shows how distinct each group is.',
      check: 'Heavily overlapping colors mean weak grouping — one extreme outlier can skew centroids.',
    },
    missing_heatmap: {
      title: 'Missing Data Map',
      shows: 'Where blank/null cells appear across columns and row positions.',
      read: 'Solid blocks or bands highlight missing streaks rather than scattered random gaps.',
      check: 'Columns mostly empty (>85%) add noise and can usually be dropped or imputed safely.',
    },
    pie: {
      title: 'Pie Chart',
      shows: 'Each category’s percentage share of a single whole.',
      read: 'Compare slice angles against 25% (quarter) and 50% (half) benchmarks.',
      check: 'Tiny slivers merge poorly — prefer a Bar Chart when there are more than ~6 categories.',
    },
    corr_bar: {
      title: 'Top Correlations',
      shows: 'Strongest positive and negative numeric relationships ranked in order.',
      read: 'Bars extending away from 0 indicate stronger linear association; sign shows direction.',
      check: 'Correlation does not prove causation — check dates and confounding segments first.',
    },
    anomalies: {
      title: 'Isolation Forest Anomalies',
      shows: 'Count, dataset share, and contamination rate of rows flagged as unusual.',
      read: 'Lower decision scores mean more extreme combinations across numeric columns. Contamination caps the expected outlier share.',
      check: 'Expect 1–5% flagged even on clean data. Cross-check flagged metrics on the Charts tab before deleting rows.',
    },
  };

  let _popEl = null;
  let _popBackdrop = null;
  let _popTrigger = null;

  function _infoText(key, field, fallback) {
    const k = `info_${key}_${field}`;
    if (window.I18N?.t) {
      const v = I18N.t(k);
      if (v && v !== k) return v;
    }
    return fallback;
  }

  function _ensurePopover() {
    if (_popEl) return;
    _popBackdrop = document.createElement('div');
    _popBackdrop.className = 'info-popover-backdrop';
    _popBackdrop.addEventListener('click', () => closeInfoPopover(true));

    _popEl = document.createElement('div');
    _popEl.id = 'autolysis-info-popover';
    _popEl.className = 'info-popover';
    _popEl.setAttribute('role', 'dialog');
    _popEl.setAttribute('aria-modal', 'false');
    _popEl.setAttribute('aria-labelledby', 'info-popover-title');
    _popEl.innerHTML = `
      <div class="info-popover-head">
        <span class="info-popover-title" id="info-popover-title"></span>
        <button type="button" class="info-popover-close" aria-label="Close explanation">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
        </button>
      </div>
      <div class="info-popover-block"><span class="info-popover-label" id="info-popover-label-shows">What it shows</span><span id="info-popover-shows"></span></div>
      <div class="info-popover-block"><span class="info-popover-label" id="info-popover-label-read">How to read it</span><span id="info-popover-read"></span></div>
      <div class="info-popover-block"><span class="info-popover-label" id="info-popover-label-check">What to check</span><span id="info-popover-check"></span></div>`;
    _popEl.querySelector('.info-popover-close').addEventListener('click', () => closeInfoPopover(true));

    document.body.appendChild(_popBackdrop);
    document.body.appendChild(_popEl);

    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && _popEl.classList.contains('open')) {
        e.stopPropagation();
        closeInfoPopover(true);
      }
    });
    document.addEventListener('click', e => {
      if (!_popEl.classList.contains('open')) return;
      if (_popEl.contains(e.target) || (_popTrigger && _popTrigger.contains(e.target))) return;
      closeInfoPopover(false);
    });
    window.addEventListener('resize', () => {
      if (_popEl.classList.contains('open') && _popTrigger) _positionPopover(_popTrigger);
    });
  }

  function _positionPopover(trigger) {
    if (!_popEl || window.innerWidth <= 580) {
      _popBackdrop?.classList.add('open');
      return;
    }
    _popBackdrop?.classList.remove('open');
    const r = trigger.getBoundingClientRect();
    const isRtl = document.documentElement.dir === 'rtl';
    const popW = _popEl.offsetWidth || 340;
    const popH = _popEl.offsetHeight || 220;
    const top = (r.bottom + 8 + popH > window.innerHeight - 12)
      ? Math.max(12, r.top - popH - 8)
      : r.bottom + 8;
    let left = isRtl ? r.left : r.right - popW;
    left = Math.max(12, Math.min(window.innerWidth - popW - 12, left));
    _popEl.style.top = `${Math.round(top)}px`;
    _popEl.style.left = `${Math.round(left)}px`;
    _popEl.style.right = 'auto';
  }

  function toggleInfoPopover(key, triggerEl) {
    _ensurePopover();
    const sameOpen = _popEl.classList.contains('open') && _popTrigger === triggerEl;
    if (sameOpen) { closeInfoPopover(true); return; }
    if (_popTrigger) _popTrigger.setAttribute('aria-expanded', 'false');

    const guide = CHART_INFO_GUIDES[key] || {
      title: 'About this view',
      shows: 'Visual summary computed directly from your dataset.',
      read: 'Hover or tap bars/points to inspect exact values and labels.',
      check: 'Look for unusual spikes, gaps, or skewed groups before drawing conclusions.',
    };
    _popEl.querySelector('#info-popover-label-shows').textContent = window.I18N?.t?.('info_label_shows') !== 'info_label_shows' ? I18N.t('info_label_shows') : 'What it shows';
    _popEl.querySelector('#info-popover-label-read').textContent = window.I18N?.t?.('info_label_read') !== 'info_label_read' ? I18N.t('info_label_read') : 'How to read it';
    _popEl.querySelector('#info-popover-label-check').textContent = window.I18N?.t?.('info_label_check') !== 'info_label_check' ? I18N.t('info_label_check') : 'What to check';
    _popEl.querySelector('#info-popover-title').textContent = _infoText(key, 'title', guide.title);
    _popEl.querySelector('#info-popover-shows').textContent = _infoText(key, 'shows', guide.shows);
    _popEl.querySelector('#info-popover-read').textContent = _infoText(key, 'read', guide.read);
    _popEl.querySelector('#info-popover-check').textContent = _infoText(key, 'check', guide.check);

    _popTrigger = triggerEl;
    _popTrigger?.setAttribute('aria-expanded', 'true');
    _popEl.classList.add('open');
    if (triggerEl) _positionPopover(triggerEl);
    _popEl.querySelector('.info-popover-close')?.focus();
  }

  function closeInfoPopover(restoreFocus = false) {
    if (!_popEl) return;
    _popEl.classList.remove('open');
    _popBackdrop?.classList.remove('open');
    const prev = _popTrigger;
    if (prev) prev.setAttribute('aria-expanded', 'false');
    _popTrigger = null;
    if (restoreFocus && prev && typeof prev.focus === 'function') prev.focus();
  }

  window.InfoPopover = { toggle: toggleInfoPopover, close: closeInfoPopover };

  function _typeLabel(type) {
    if (!type) return window.I18N?.t?.('tab_charts') || 'Chart';
    const key = `chart_type_${type}`;
    if (window.I18N?.t) {
      const translated = I18N.t(key);
      if (translated && translated !== key) return translated;
    }
    return TYPE_FALLBACKS[type] || String(type);
  }

  // ─── Create fullscreen modal once ───────────────────────────────────────────
  function _ensureExpandModal() {
    if (_expandModal) return;
    _expandModal = document.createElement('div');
    _expandModal.id = 'chart-expand-overlay';
    _expandModal.setAttribute('role', 'dialog');
    _expandModal.setAttribute('aria-modal', 'true');
    _expandModal.setAttribute('aria-hidden', 'true');
    _expandModal.setAttribute('aria-labelledby', 'expand-title');
    _expandModal.style.cssText = `
      position:fixed; inset:0; z-index:500;
      background:rgba(10,21,32,0.95); backdrop-filter:blur(12px);
      display:none; flex-direction:column; align-items:center; justify-content:center; padding:24px;
    `;
    _expandModal.innerHTML = `
      <div style="width:100%;max-width:1200px;height:85vh;display:flex;flex-direction:column;">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;">
          <span id="expand-title" style="font-size:1rem;font-weight:700;color:var(--clr-text)"></span>
          <div class="chart-header-actions">
            <button type="button" id="expand-info-btn" class="info-icon-btn" aria-haspopup="dialog" aria-expanded="false" aria-controls="autolysis-info-popover" title="About this chart" aria-label="Explain expanded chart">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>
            </button>
            <button id="expand-close-btn" style="
              background:var(--clr-bg-card); border:1px solid var(--clr-border); border-radius:var(--radius-md);
              color:var(--clr-text-muted); padding:8px 14px; cursor:pointer; font-size:0.875rem;
              display:flex; align-items:center; gap:6px;
            ">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
              </svg>
              Close
            </button>
          </div>
        </div>
        <div id="expand-chart-mount" style="flex:1;background:var(--clr-bg-card);border:1px solid var(--clr-border);border-radius:var(--radius-lg);overflow:hidden;"></div>
      </div>
    `;
    document.body.appendChild(_expandModal);

    _expandModal.addEventListener('click', e => {
      if (e.target === _expandModal) _closeExpand();
    });
    document.getElementById('expand-info-btn')?.addEventListener('click', e => {
      e.stopPropagation();
      toggleInfoPopover(_activeExpandChart?.type || '', e.currentTarget);
    });
    document.getElementById('expand-close-btn').addEventListener('click', _closeExpand);
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && !_popEl?.classList.contains('open')) _closeExpand();
    });
  }

  function _isHorizontalBar(traces) {
    return Array.isArray(traces) && traces.some(tr => tr?.type === 'bar' && tr?.orientation === 'h');
  }

  function _applyRtlLayout(layout, traces, chartType) {
    const isRtl = document.documentElement.dir === 'rtl';
    if (!isRtl) return layout;

    const next = Object.assign({}, layout);
    next.yaxis = Object.assign({}, next.yaxis || {}, { side: 'right', automargin: true });
    next.legend = Object.assign({}, next.legend || {}, { x: 1, xanchor: 'right', orientation: 'h' });
    next.hoverlabel = Object.assign({}, next.hoverlabel || {}, { align: 'right' });
    next.margin = Object.assign({}, next.margin || {}, { l: 24, r: 58 });

    const reverseX = RTL_REVERSED_TYPES.has(chartType) && !_isHorizontalBar(traces);
    if (reverseX) {
      next.xaxis = Object.assign({}, next.xaxis || {}, { autorange: 'reversed' });
    }
    return next;
  }

  function _niceLinearTicks(minVal, maxVal, count = 5) {
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal) || minVal === maxVal) return [];
    const span = maxVal - minVal;
    const rawStep = span / Math.max(2, count);
    const mag = Math.pow(10, Math.floor(Math.log10(Math.abs(rawStep))));
    const norm = rawStep / mag;
    const niceMult = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
    const step = niceMult * mag;
    const start = Math.floor(minVal / step) * step;
    const vals = [];
    for (let v = start; v <= maxVal + step * 0.5 && vals.length <= 8; v += step) {
      vals.push(Math.round(v * 100) / 100);
    }
    return vals;
  }

  function _applyHindiAxisTicks(layout, traces, chartType) {
    if (document.documentElement.lang !== 'hi') return layout;
    if (!['bar', 'corr_bar', 'histogram', 'boxplot'].includes(chartType)) return layout;
    if (!Array.isArray(traces) || !traces.length) return layout;

    const axisKey = _isHorizontalBar(traces) ? 'x' : 'y';
    const layoutKey = axisKey === 'x' ? 'xaxis' : 'yaxis';
    const axisCfg = layout[layoutKey] || {};
    if (axisCfg.tickvals || axisCfg.ticktext || axisCfg.type === 'log') return layout;

    const nums = [];
    traces.forEach(tr => {
      const arr = Array.isArray(tr?.[axisKey]) ? tr[axisKey] : [];
      arr.forEach(v => { if (typeof v === 'number' && Number.isFinite(v)) nums.push(v); });
    });
    if (nums.length < 2) return layout;
    const maxAbs = Math.max(...nums.map(Math.abs));
    if (maxAbs < 10000) return layout;

    const ticks = _niceLinearTicks(Math.min(0, Math.min(...nums)), Math.max(...nums), 5);
    if (ticks.length < 2) return layout;
    let nf;
    try { nf = new Intl.NumberFormat('hi-IN', { maximumFractionDigits: 2 }); } catch { return layout; }
    const next = Object.assign({}, layout);
    next[layoutKey] = Object.assign({}, axisCfg, {
      tickmode: 'array',
      tickvals: ticks,
      ticktext: ticks.map(v => nf.format(v)),
    });
    return next;
  }

  function _openExpand(chart) {
    _ensureExpandModal();
    _activeExpandChart = chart;
    _expandModal.style.display = 'flex';
    document.getElementById('expand-title').textContent = chart.title || 'Chart';
    window.ModalFocus?.open(_expandModal, {
      initialFocus: document.getElementById('expand-close-btn'),
      onClose: _closeExpand,
    });

    const mount = document.getElementById('expand-chart-mount');
    mount.innerHTML = '';

    const layout = _mergeLayout(
      chart.figure?.layout,
      { height: undefined, autosize: true, margin: { l: 60, r: 40, t: 30, b: 60 } },
      chart.figure?.data,
      chart.type
    );
    setTimeout(() => {
      Plotly.newPlot(mount, chart.figure?.data || [], layout, {
        ...PLOTLY_CONFIG,
        displayModeBar: true,
      });
    }, 50);
  }

  function _closeExpand() {
    if (!_expandModal) return;
    _activeExpandChart = null;
    _expandModal.style.display = 'none';
    window.ModalFocus?.close(_expandModal, { restoreFocus: true });
    const mount = document.getElementById('expand-chart-mount');
    if (mount) { Plotly.purge(mount); mount.innerHTML = ''; }
  }

  // ─── Merge layout with BASE_LAYOUT + RTL/Hindi polish ──────────────────────
  function _mergeLayout(figLayout, overrides = {}, traces = null, chartType = null) {
    const merged = Object.assign({}, BASE_LAYOUT, figLayout || {}, {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      title: undefined, // title is shown in card header
      font: Object.assign({}, BASE_LAYOUT.font, { family: CHART_FONT_FAMILY }),
      hoverlabel: BASE_LAYOUT.hoverlabel,
    }, overrides);

    merged.xaxis = Object.assign({}, BASE_LAYOUT.xaxis, figLayout?.xaxis || {});
    merged.yaxis = Object.assign({}, BASE_LAYOUT.yaxis, figLayout?.yaxis || {});
    const withRtl = _applyRtlLayout(merged, traces, chartType);
    return _applyHindiAxisTicks(withRtl, traces, chartType);
  }

  // Lazy-load Plotly only when charts actually render (~1.1 MB saved on landing LCP)
  const PLOTLY_CDN_URL = 'https://cdn.plot.ly/plotly-2.32.0.min.js';
  let _plotlyPromise = null;
  function ensurePlotly() {
    if (window.Plotly) return Promise.resolve(window.Plotly);
    if (_plotlyPromise) return _plotlyPromise;
    _plotlyPromise = new Promise((resolve, reject) => {
      const existing = document.querySelector('script[src="' + PLOTLY_CDN_URL + '"]');
      if (existing) {
        existing.addEventListener('load', () => resolve(window.Plotly), { once: true });
        existing.addEventListener('error', () => { _plotlyPromise = null; reject(new Error('Plotly failed to load')); }, { once: true });
        return;
      }
      const s = document.createElement('script');
      s.src = PLOTLY_CDN_URL;
      s.async = true;
      s.onload = () => resolve(window.Plotly);
      s.onerror = () => { _plotlyPromise = null; reject(new Error('Plotly failed to load')); };
      document.head.appendChild(s);
    });
    return _plotlyPromise;
  }
  window.ensurePlotly = ensurePlotly;

  // ─── Render all charts ───────────────────────────────────────────────────────
  function renderAll(charts) {
    _charts = charts;
    const grid = document.getElementById('charts-grid');
    if (!grid) return;
    grid.querySelectorAll('.chart-container').forEach(el => {
      try { if (window.Plotly) Plotly.purge(el); } catch {}
    });
    grid.innerHTML = '';

    if (!charts || charts.length === 0) {
      grid.innerHTML = '<p class="text-muted" style="grid-column:1/-1;padding:40px;text-align:center;">No charts generated for this dataset.</p>';
      return;
    }

    const mountAll = () => {
      charts.forEach((chart, idx) => {
        const card = _createChartCard(chart, idx);
        grid.appendChild(card);
      });
    };
    if (window.Plotly) {
      mountAll();
    } else {
      grid.innerHTML = '<p class="text-muted" style="grid-column:1/-1;padding:28px;text-align:center;">Loading interactive chart engine…</p>';
      ensurePlotly()
        .then(() => { grid.innerHTML = ''; mountAll(); })
        .catch(() => { grid.innerHTML = '<p class="text-muted" style="grid-column:1/-1;padding:28px;text-align:center;">Could not load Plotly chart library.</p>'; });
    }
  }

  function _createChartCard(chart, idx) {
    const id = `chart-${idx}`;
    const typeLabel = _typeLabel(chart.type);

    const card = document.createElement('div');
    card.className = 'chart-card';

    card.innerHTML = `
      <div class="chart-card-header">
         <div style="flex:1;min-width:0;">
           <div class="chart-card-title">${escapeHtml(chart.title || `Chart ${idx + 1}`)}</div>
           <div class="chart-card-type">${escapeHtml(typeLabel)}</div>
         </div>
         <div class="chart-header-actions">
           <button type="button" class="info-icon-btn chart-info-btn" data-info-key="${escapeHtml(chart.type || '')}" aria-haspopup="dialog" aria-expanded="false" aria-controls="autolysis-info-popover" title="About this chart" aria-label="Explain ${escapeHtml(chart.title || typeLabel)}">
             <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>
           </button>
           <button class="chart-expand-btn" data-idx="${idx}" title="Expand chart" aria-label="Expand ${escapeHtml(chart.title || `Chart ${idx + 1}`)}">
             <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
               <polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/>
               <line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>
             </svg>
           </button>
         </div>
      </div>
      <div class="chart-container" id="${id}" role="img" aria-label="${escapeHtml(chart.title || `Chart ${idx + 1}`)}"></div>
    `;

    // Info popover & Expand button
    card.querySelector('.chart-info-btn').addEventListener('click', e => {
      e.stopPropagation();
      toggleInfoPopover(chart.type || '', e.currentTarget);
    });
    card.querySelector('.chart-expand-btn').addEventListener('click', () => {
      _openExpand(chart);
    });

    // Render Plotly
    setTimeout(() => {
      const el = card.querySelector(`#${id}`);
      if (!el || !chart.figure) return;
      const layout = _mergeLayout(chart.figure.layout, { height: 300 }, chart.figure.data, chart.type);
      Plotly.newPlot(el, chart.figure.data || [], layout, {
        ...PLOTLY_CONFIG,
        // Show simplified modebar in card, full in expand modal
        modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d', 'hoverCompareCartesian'],
      }).catch(() => {});
    }, 60 * (idx % 4)); // stagger rendering to avoid UI block

    return card;
  }

  // ─── Column Modal ────────────────────────────────────────────────────────────
  async function openColumnModal(colName) {
    if (_colModalBusy) return; // prevent double-click freeze
    if (!_jobId && !window.currentJobId) {
      console.warn('[ChartsModule] No job_id set — cannot fetch column analysis');
      return;
    }
    const jobId = _jobId || window.currentJobId;

    const overlay = document.getElementById('column-modal-overlay');
    const titleEl = document.getElementById('column-modal-title');
    const insightEl = document.getElementById('column-modal-insight');
    const chartsEl = document.getElementById('column-modal-charts');
    if (!overlay) return;

    _colModalBusy = true;
    titleEl.textContent = 'Column: ';
    const titleName = document.createElement('span');
    titleName.className = 'gradient-text';
    titleName.textContent = colName;
    titleEl.appendChild(titleName);
    insightEl.innerHTML = `
      <div style="display:flex;gap:5px;align-items:center;padding:10px;">
        <div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>
        <span class="text-muted text-sm" style="margin-left:8px">Analyzing column with AI...</span>
      </div>`;
    chartsEl.innerHTML = '';
    overlay.classList.add('open');
    window.ModalFocus?.open(overlay, {
      initialFocus: overlay.querySelector('.modal-header button'),
      onClose: closeColumnModal,
    });

    try {
      const res = await (window.AuthModule ? AuthModule.authenticatedFetch('/column-analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job_id: jobId, column: colName }),
      }) : fetch('/column-analyze', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job_id: jobId, column: colName }),
      }));
      const data = await res.json();

      if (data.insight) {
        insightEl.className = 'markdown-body';
        insightEl.innerHTML = window.safeMarkdown
          ? safeMarkdown(data.insight)
          : escapeHtml(data.insight).replace(/\n/g, '<br>');
      } else {
        insightEl.className = '';
        insightEl.innerHTML = `<p class="text-muted">${escapeHtml(data.error || 'No insight available.')}</p>`;
      }
    } catch {
      insightEl.className = '';
      insightEl.innerHTML = '<p class="text-muted">Failed to load AI insight.</p>';
    } finally {
      _colModalBusy = false;
    }

    // Show column charts from existing data
    const colCharts = _charts.filter(c =>
      c.title && c.title.toLowerCase().includes(colName.toLowerCase())
    );
    if (colCharts.length > 0) {
      chartsEl.innerHTML = '<div style="font-size:0.8rem;font-weight:600;color:var(--clr-text-muted);margin:16px 0 8px;text-transform:uppercase;letter-spacing:0.5px;">Related Charts</div>';
      colCharts.forEach((chart, i) => {
        const id = `col-chart-${i}-${Date.now()}`;
        const wrap = document.createElement('div');
        wrap.style.cssText = 'margin-top:12px; border:1px solid var(--clr-border); border-radius:var(--radius-md); overflow:hidden;';
         wrap.innerHTML = `
           <div style="padding:10px 16px;border-bottom:1px solid var(--clr-border);font-size:0.82rem;font-weight:600;color:var(--clr-text)">${escapeHtml(chart.title || 'Related chart')}</div>
          <div id="${id}" style="height:260px"></div>
        `;
        chartsEl.appendChild(wrap);
        setTimeout(() => {
          const el = document.getElementById(id);
          if (el && chart.figure) {
            const layout = _mergeLayout(chart.figure.layout, { height: 260 }, chart.figure.data, chart.type);
            Plotly.newPlot(el, chart.figure.data || [], layout, PLOTLY_CONFIG).catch(() => {});
          }
        }, 100);
      });
    }
  }

  function closeColumnModal() {
    const overlay = document.getElementById('column-modal-overlay');
    if (overlay) {
      overlay.classList.remove('open');
      window.ModalFocus?.close(overlay, { restoreFocus: true });
    }
    // Purge Plotly instances in modal to free memory
    document.querySelectorAll('[id^="col-chart-"]').forEach(el => {
      try { Plotly.purge(el); } catch {}
    });
  }

  function setJobId(id) {
    _jobId = id;
  }

  // ─── Init: close modal on overlay click ──────────────────────────────────────
  document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('column-modal-overlay')?.addEventListener('click', e => {
      if (e.target.id === 'column-modal-overlay') closeColumnModal();
    });
    window.addEventListener('autolysis:lang-changed', () => {
      if (_charts && _charts.length) renderAll(_charts);
      if (_activeExpandChart && _expandModal?.style.display === 'flex') {
        _openExpand(_activeExpandChart);
      }
    });
  });

  // ─── Inline SQL Result Mini-Chart (Phase 3 Local SQL Agent) ─────────────────
  function renderInlineSqlChart(mountEl, spec, columns, rows) {
    if (!mountEl || !spec || spec.type === 'table') return false;
    if (!window.Plotly) {
      if (typeof window.ensurePlotly === 'function') {
        window.ensurePlotly().then(() => renderInlineSqlChart(mountEl, spec, columns, rows)).catch(() => {});
      }
      return false;
    }
    if (!Array.isArray(columns) || !columns.length || !Array.isArray(rows) || !rows.length) return false;

    const findCol = target => {
      if (!target) return null;
      const lower = String(target).toLowerCase();
      return columns.find(c => String(c).toLowerCase() === lower) || null;
    };

    const isNumericCol = col => {
      let seen = 0;
      for (let i = 0; i < Math.min(rows.length, 40); i++) {
        const v = rows[i][col];
        if (v === null || v === undefined || v === '') continue;
        if (typeof v !== 'number' || !Number.isFinite(v)) return false;
        seen += 1;
      }
      return seen > 0;
    };

    const xKey = findCol(spec.x) || columns[0];
    const yKey = findCol(spec.y) || columns.find(c => c !== xKey && isNumericCol(c));
    if (!xKey || !yKey || !isNumericCol(yKey)) return false;

    const slice = rows.slice(0, 120);
    const xs = slice.map(r => r[xKey]);
    const ys = slice.map(r => r[yKey]);
    const isRtl = document.documentElement.dir === 'rtl';

    let trace;
    if (spec.type === 'line') {
      trace = { x: xs, y: ys, type: 'scatter', mode: 'lines+markers', line: { color: '#8ecaff', width: 2 }, marker: { color: '#7ef2e0', size: 5 } };
    } else if (spec.type === 'scatter') {
      trace = { x: xs, y: ys, type: 'scatter', mode: 'markers', marker: { color: '#7ef2e0', size: 7, opacity: 0.85 } };
    } else {
      trace = { x: xs, y: ys, type: 'bar', marker: { color: '#8ecaff', line: { color: 'rgba(126,242,224,0.4)', width: 1 } } };
    }

    const layout = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      height: 220,
      margin: isRtl ? { l: 18, r: 46, t: 14, b: 44 } : { l: 46, r: 18, t: 14, b: 44 },
      font: { family: CHART_FONT_FAMILY, color: '#eaf3fa', size: 10 },
      xaxis: { gridcolor: 'rgba(148,184,212,0.14)', automargin: true, title: { text: xKey, font: { size: 10, color: '#a8c3d8' } } },
      yaxis: { side: isRtl ? 'right' : 'left', gridcolor: 'rgba(148,184,212,0.14)', automargin: true, title: { text: yKey, font: { size: 10, color: '#a8c3d8' } } },
      hoverlabel: { bgcolor: '#0e1a26', bordercolor: '#496580', align: isRtl ? 'right' : 'left', font: { family: CHART_FONT_FAMILY, color: '#eaf3fa' } },
      showlegend: false,
    };

    try {
      window.Plotly.newPlot(mountEl, [trace], layout, { responsive: true, displayModeBar: false, displaylogo: false });
      return true;
    } catch {
      return false;
    }
  }

  // Public API
  window.ChartsModule = { renderAll, openColumnModal, closeColumnModal, setJobId, renderInlineSqlChart };
})();
