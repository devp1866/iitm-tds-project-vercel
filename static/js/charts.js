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
    _expandModal.style.cssText = `
      position:fixed; inset:0; z-index:500;
      background:rgba(10,21,32,0.95); backdrop-filter:blur(12px);
      display:none; flex-direction:column; align-items:center; justify-content:center; padding:24px;
    `;
    _expandModal.innerHTML = `
      <div style="width:100%;max-width:1200px;height:85vh;display:flex;flex-direction:column;">
        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;">
          <span id="expand-title" style="font-size:1rem;font-weight:700;color:var(--clr-text)"></span>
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
        <div id="expand-chart-mount" style="flex:1;background:var(--clr-bg-card);border:1px solid var(--clr-border);border-radius:var(--radius-lg);overflow:hidden;"></div>
      </div>
    `;
    document.body.appendChild(_expandModal);

    _expandModal.addEventListener('click', e => {
      if (e.target === _expandModal) _closeExpand();
    });
    document.getElementById('expand-close-btn').addEventListener('click', _closeExpand);
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape') _closeExpand();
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

    charts.forEach((chart, idx) => {
      const card = _createChartCard(chart, idx);
      grid.appendChild(card);
    });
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
         <button class="chart-expand-btn" data-idx="${idx}" title="Expand chart" aria-label="Expand ${escapeHtml(chart.title || `Chart ${idx + 1}`)}">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/>
            <line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>
          </svg>
        </button>
      </div>
      <div class="chart-container" id="${id}" role="img" aria-label="${escapeHtml(chart.title || `Chart ${idx + 1}`)}"></div>
    `;

    // Expand button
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
    if (overlay) overlay.classList.remove('open');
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
    if (!mountEl || !window.Plotly || !spec || spec.type === 'table') return false;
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
