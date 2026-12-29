/**
 * static/js/pptx_export.js — Autolysis v3 (Phase 2)
 * Lazy-loaded client-side 16:9 executive PowerPoint (.pptx) deck exporter.
 *
 * Uses pinned PptxGenJS 4.0.1 with verified SHA-512 SRI hash (0 KB loaded on
 * initial landing page; 0 bytes extra server RAM). Supports Arabic RTL flags
 * and Devanagari font fallbacks for Hindi.
 */
(function () {
  'use strict';

  const PPTX_CDN_URL = 'https://cdn.jsdelivr.net/npm/pptxgenjs@4.0.1/dist/pptxgen.bundle.js';
  const PPTX_CDN_SRI = 'sha512-OexlQzhz97/yktc0rQCNhs/xYKR6szyXONWjlyQzoQDvJNTf/ddXzsvpJ/Qn9H7VZcCSqMyL9RrkjHXLU/s8Rw==';

  // High-contrast light executive boardroom palette (WCAG AA compliant, no '#')
  const THEME = {
    bg: 'F6F9FC',
    panel: 'FFFFFF',
    navy: '081119',
    slate: '1B2E42',
    muted: '496580',
    accent: '0C547E',
    mint: '0A5C52',
    amber: '8F4A0E',
    border: 'CBD9E6',
    headerFill: '0E1A26',
    headerText: 'EAF3FA',
    zebra: 'EDF3F8',
  };

  const SLIDE_W = 10;
  function _mx(x, w, rtl) {
    return rtl ? Number((SLIDE_W - x - w).toFixed(3)) : x;
  }

  let _pptxPromise = null;

  function _cleanText(raw, maxLen = 400) {
    return String(raw ?? '')
      .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, '')
      .trim()
      .slice(0, maxLen);
  }

  function _isRtl() {
    return document.documentElement.dir === 'rtl' || document.documentElement.lang === 'ar';
  }

  function _fontForLang(lang) {
    if (lang === 'ar') {
      try { if (typeof document !== 'undefined' && document.fonts?.check?.('12px "Noto Sans Arabic"')) return 'Noto Sans Arabic'; } catch {}
      return 'Tahoma';
    }
    if (lang === 'hi') {
      try { if (typeof document !== 'undefined' && document.fonts?.check?.('12px "Noto Sans Devanagari"')) return 'Noto Sans Devanagari'; } catch {}
      return 'Nirmala UI';
    }
    return 'Arial';
  }

  function _formatVal(val, colName = '') {
    if (val === null || val === undefined || val === '') return '—';
    if (typeof val === 'number' && Number.isFinite(val)) {
      if (window.CurrencyPreset?.format) {
        const useCurr = window.CurrencyPreset.get?.() !== 'SOURCE'
          && (!colName || !window.CurrencyPreset.isMonetaryColumn || window.CurrencyPreset.isMonetaryColumn(colName));
        if (useCurr) return window.CurrencyPreset.format(val);
      }
      return Number.isInteger(val) ? val.toLocaleString() : val.toFixed(2);
    }
    return _cleanText(val, 60);
  }

  function _extractBullets(markdown, limit = 6) {
    const lines = String(markdown || '')
      .split(/\r?\n/)
      .map(l => l.trim())
      .filter(l => l && !l.startsWith('#') && !l.startsWith('---') && !l.startsWith('```'));
    const bullets = [];
    for (const line of lines) {
      const cleaned = line
        .replace(/^[-*•]\s+/, '')
        .replace(/^\d+\.\s+/, '')
        .replace(/^>\s*/, '')
        .replace(/\*\*([^*]+)\*\*/g, '$1')
        .replace(/`([^`]+)`/g, '$1')
        .trim();
      if (cleaned.length < 8) continue;
      bullets.push(_cleanText(cleaned, 220));
      if (bullets.length >= limit) break;
    }
    return bullets;
  }

  function ensurePptxGen() {
    if (window.PptxGenJS) return Promise.resolve(window.PptxGenJS);
    if (_pptxPromise) return _pptxPromise;
    _pptxPromise = new Promise((resolve, reject) => {
      const existing = document.querySelector(`script[src="${PPTX_CDN_URL}"]`);
      if (existing) {
        existing.addEventListener('load', () => resolve(window.PptxGenJS), { once: true });
        existing.addEventListener('error', () => {
          _pptxPromise = null;
          reject(new Error('PptxGenJS failed to load.'));
        }, { once: true });
        return;
      }
      const script = document.createElement('script');
      script.src = PPTX_CDN_URL;
      script.integrity = PPTX_CDN_SRI;
      script.crossOrigin = 'anonymous';
      script.referrerPolicy = 'no-referrer';
      script.async = true;
      script.onload = () => {
        if (window.PptxGenJS) resolve(window.PptxGenJS);
        else {
          _pptxPromise = null;
          reject(new Error('PptxGenJS global missing after load.'));
        }
      };
      script.onerror = () => {
        _pptxPromise = null;
        reject(new Error('PptxGenJS CDN unavailable or SRI check failed.'));
      };
      document.head.appendChild(script);
    });
    return _pptxPromise;
  }

  async function _renderChartPng(chart) {
    if (!chart?.figure) return null;
    if (typeof window.ensurePlotly === 'function') {
      await window.ensurePlotly().catch(() => null);
    }
    if (!window.Plotly?.toImage) return null;

    const host = document.createElement('div');
    host.style.cssText = 'position:fixed;left:-9999px;top:0;width:960px;height:500px;opacity:0;pointer-events:none;';
    document.body.appendChild(host);
    try {
      const rtl = _isRtl();
      const layout = Object.assign({}, chart.figure.layout || {}, {
        paper_bgcolor: '#ffffff',
        plot_bgcolor: '#ffffff',
        width: 960,
        height: 500,
        margin: { l: 64, r: 44, t: 38, b: 64 },
        font: { family: rtl ? 'Noto Sans Arabic, Arial' : 'Inter, Arial', color: '#0e1a26', size: 13 },
        title: { text: '' },
      });
      if (rtl) {
        layout.yaxis = Object.assign({}, layout.yaxis, { side: 'right' });
        layout.hoverlabel = Object.assign({}, layout.hoverlabel, { align: 'right' });
      }
      await window.Plotly.newPlot(host, chart.figure.data || [], layout, { staticPlot: true });
      const dataUrl = await window.Plotly.toImage(host, { format: 'png', scale: 2, width: 960, height: 500 });
      window.Plotly.purge(host);
      return dataUrl;
    } catch {
      return null;
    } finally {
      host.remove();
    }
  }

  function _buildDeckConfig(results, options = {}) {
    const lang = (options.lang || document.documentElement.lang || 'en').slice(0, 2);
    const rtl = lang === 'ar' || _isRtl();
    const unbranded = Boolean(options.unbranded || window.AUTOLYSIS_CONFIG?.unbrandedExports);
    const fontFace = _fontForLang(lang);
    const aiTierLabel = _cleanText(
      options.aiTierLabel || window.AUTOLYSIS_CONFIG?.aiTierLabel || 'AI Studio Free Tier (Training Terms Apply)',
      80
    );
    return { lang, rtl, unbranded, fontFace, aiTierLabel };
  }

  function _addChrome(slide, titleText, slideNum, cfg) {
    slide.background = { color: THEME.bg };
    // Subtle top accent bar
    slide.addShape('rect', { x: _mx(0, 10, cfg.rtl), y: 0, w: 10, h: 0.08, fill: { color: THEME.accent }, line: { color: THEME.accent } });
    // Title
    slide.addText(_cleanText(titleText, 110), {
      x: 0.55,
      y: 0.24,
      w: 8.9,
      h: 0.48,
      fontFace: cfg.fontFace,
      fontSize: 20,
      bold: true,
      color: THEME.navy,
      rtlMode: cfg.rtl,
      align: cfg.rtl ? 'right' : 'left',
    });
    // Divider
    slide.addShape('rect', { x: 0.55, y: 0.76, w: 8.9, h: 0.015, fill: { color: THEME.border }, line: { color: THEME.border } });
    // Footer watermark (free tier) or minimal slide number (unbranded)
    const footerLeft = cfg.unbranded
      ? `${slideNum}`
      : 'Generated by Autolysis · Auditable, Zero-Raw-Row AI Data Analysis';
    slide.addText(footerLeft, {
      x: 0.55,
      y: 5.26,
      w: 7.4,
      h: 0.26,
      fontFace: cfg.fontFace,
      fontSize: 8.5,
      color: THEME.muted,
      rtlMode: cfg.rtl && !cfg.unbranded,
      align: cfg.rtl ? 'right' : 'left',
    });
    if (!cfg.unbranded) {
      slide.addText(String(slideNum), {
        x: 8.3,
        y: 5.26,
        w: 1.15,
        h: 0.26,
        fontFace: 'Arial',
        fontSize: 8.5,
        color: THEME.muted,
        align: cfg.rtl ? 'left' : 'right',
      });
    }
  }

  async function exportPptxDeck(results, options = {}) {
    if (!results) throw new Error('No analysis results available to export.');
    const PptxGen = await ensurePptxGen();
    const cfg = _buildDeckConfig(results, options);
    const pptx = new PptxGen();
    pptx.layout = 'LAYOUT_16x9';
    pptx.author = 'Autolysis';
    pptx.subject = 'Automated Exploratory Data Analysis';
    pptx.title = _cleanText(results.filename || 'Autolysis Report', 120);
    if (cfg.rtl) {
      pptx.rtlMode = true;
      pptx.theme = { lang: 'ar' };
    } else if (cfg.lang === 'hi') {
      pptx.theme = { lang: 'hi-IN' };
    }

    const colInfo = results.column_info || {};
    const colEntries = Object.entries(colInfo);
    const filename = _cleanText(results.filename || 'dataset', 90);
    const shareToken = _cleanText(results.share_token || '', 48);
    const rowsCount = results.anomaly_data?.analyzed_row_count ?? results.cleaning_report?.rows_after ?? null;
    const anomCount = results.anomaly_data?.anomaly_count ?? 0;
    const anomPct = results.anomaly_data?.anomaly_pct ?? 0;

    let slideNo = 1;

    // 1. Cover Slide (Dark Slate Observatory accent boardroom cover)
    const s1 = pptx.addSlide();
    s1.background = { color: THEME.headerFill };
    s1.addShape('rect', { x: 0, y: 0, w: 10, h: 0.14, fill: { color: '38BDF8' }, line: { color: '38BDF8' } });
    s1.addText('AUTOLYSIS  //  AUDITABLE DATA ANALYSIS BRIEF', {
      x: 0.7, y: 1.15, w: 8.6, h: 0.36, fontFace: 'Arial', fontSize: 10.5, bold: true, color: '7EF2E0',
      align: cfg.rtl ? 'right' : 'left',
    });
    s1.addText(filename, {
      x: 0.7, y: 1.68, w: 8.6, h: 1.05, fontFace: cfg.fontFace, fontSize: 32, bold: true, color: 'FFFFFF',
      rtlMode: cfg.rtl, align: cfg.rtl ? 'right' : 'left',
    });
    s1.addText(`0 raw rows sent to AI  ·  ${cfg.aiTierLabel}`, {
      x: 0.7, y: 3.1, w: 8.6, h: 0.4, fontFace: cfg.fontFace, fontSize: 13, color: 'A8C3D8',
      rtlMode: cfg.rtl, align: cfg.rtl ? 'right' : 'left',
    });
    const metaLine = [
      rowsCount !== null ? `Rows: ${Number(rowsCount).toLocaleString()}` : null,
      `Columns: ${colEntries.length}`,
      `Anomalies: ${Number(anomCount).toLocaleString()} (${anomPct}%)`,
      new Date().toISOString().slice(0, 10),
    ].filter(Boolean).join('   |   ');
    s1.addText(metaLine, {
      x: 0.7, y: 4.35, w: 8.6, h: 0.35, fontFace: 'Arial', fontSize: 10.5, color: '8ECAFF',
      align: cfg.rtl ? 'right' : 'left',
    });
    if (!cfg.unbranded) {
      s1.addText('Free-tier export · Watermarked', {
        x: 0.7, y: 5.0, w: 8.6, h: 0.25, fontFace: 'Arial', fontSize: 9, color: '6D8BA3',
        align: cfg.rtl ? 'right' : 'left',
      });
    }

    // 2. Executive Summary
    slideNo += 1;
    const s2 = pptx.addSlide();
    _addChrome(s2, cfg.lang === 'ar' ? 'الملخص التنفيذي' : (cfg.lang === 'hi' ? 'कार्यकारी सारांश' : 'Executive Summary'), slideNo, cfg);
    const bullets = _extractBullets(results.readme, 6);
    if (bullets.length) {
      s2.addText(
        bullets.map(b => ({
          text: b,
          options: { bullet: true, breakLine: true, fontFace: cfg.fontFace, fontSize: 13.5, color: THEME.slate, rtlMode: cfg.rtl, paraSpaceAfter: 9 },
        })),
        { x: 0.65, y: 1.05, w: 8.7, h: 3.9, valign: 'top', align: cfg.rtl ? 'right' : 'left' }
      );
    } else {
      s2.addText('Automated statistical summary generated deterministically from your dataset.', {
        x: 0.65, y: 1.3, w: 8.7, h: 0.6, fontFace: cfg.fontFace, fontSize: 14, color: THEME.slate,
      });
    }

    // 3. Cleaning & Preflight Summary
    slideNo += 1;
    const s3 = pptx.addSlide();
    _addChrome(s3, cfg.lang === 'ar' ? 'تنظيف البيانات والتحقق' : (cfg.lang === 'hi' ? 'डेटा सफ़ाई और जाँच' : 'Data Cleaning & Preflight'), slideNo, cfg);
    const cleaning = results.cleaning_report;
    const cleanRows = [
      [{ text: 'Check', options: { bold: true, color: THEME.headerText, fill: { color: THEME.headerFill } } },
       { text: 'Result', options: { bold: true, color: THEME.headerText, fill: { color: THEME.headerFill } } }],
      ['Rows before / after', cleaning ? `${cleaning.rows_before ?? '—'} → ${cleaning.rows_after ?? '—'}` : 'Auto-cleaning not enabled'],
      ['Columns before / after', cleaning ? `${cleaning.cols_before ?? '—'} → ${cleaning.cols_after ?? '—'}` : `${colEntries.length}`],
      ['Duplicates removed', cleaning ? String(cleaning.duplicates_removed ?? 0) : '0'],
      ['AI payload boundary', 'Aggregate-only allowlist (0 raw rows included)'],
      ['AI data-handling tier', cfg.aiTierLabel],
    ];
    s3.addTable(cleanRows, {
      x: 0.65, y: 1.15, w: 8.7, colW: [3.2, 5.5], fontFace: cfg.fontFace, fontSize: 11.5, color: THEME.navy,
      border: { type: 'solid', pt: 0.75, color: THEME.border }, rowH: 0.48, align: cfg.rtl ? 'right' : 'left',
    });

    // 4. Key Column Statistics Table (top 10 columns for readability)
    slideNo += 1;
    const s4 = pptx.addSlide();
    _addChrome(s4, cfg.lang === 'ar' ? 'إحصائيات الأعمدة الرئيسية' : (cfg.lang === 'hi' ? 'प्रमुख कॉलम आँकड़े' : 'Key Column Statistics'), slideNo, cfg);
    const statRows = [
      ['Column', 'Type', 'Unique', 'Missing %', 'Mean', 'Median'].map(h => ({
        text: h, options: { bold: true, color: THEME.headerText, fill: { color: THEME.headerFill } },
      })),
    ];
    colEntries.slice(0, 10).forEach(([name, info], idx) => {
      const fill = idx % 2 === 1 ? { color: THEME.zebra } : { color: THEME.panel };
      statRows.push([
        _cleanText(name, 26),
        _cleanText(info?.dtype || '—', 14),
        String(info?.n_unique ?? '—'),
        info?.pct_missing !== undefined ? `${info.pct_missing}%` : '—',
        info?.is_numeric ? _formatVal(info.mean, name) : '—',
        info?.is_numeric ? _formatVal(info.median, name) : '—',
      ].map(v => ({ text: v, options: { fill } })));
    });
    s4.addTable(statRows, {
      x: 0.55, y: 1.05, w: 8.9, colW: [2.5, 1.3, 1.0, 1.1, 1.5, 1.5],
      fontFace: cfg.fontFace, fontSize: 9.8, color: THEME.navy,
      border: { type: 'solid', pt: 0.6, color: THEME.border }, rowH: 0.34,
    });

    // 5..N. Chart Slides (up to 6 charts for compact board decks)
    const charts = Array.isArray(results.charts) ? results.charts.slice(0, 6) : [];
    for (const chart of charts) {
      const png = await _renderChartPng(chart);
      if (!png) continue;
      slideNo += 1;
      const cs = pptx.addSlide();
      _addChrome(cs, _cleanText(chart.title || 'Chart', 90), slideNo, cfg);
      cs.addImage({ data: png, x: 0.65, y: 0.98, w: 8.7, h: 4.1 });
    }

    // Final. Anomalies & Audit Verification Receipt
    slideNo += 1;
    const sf = pptx.addSlide();
    _addChrome(sf, cfg.lang === 'ar' ? 'القيم الشاذة وبصمة التدقيق' : (cfg.lang === 'hi' ? 'विसंगतियाँ और ऑडिट प्रमाण' : 'Anomalies & Audit Fingerprint'), slideNo, cfg);
    const origin = window.location?.origin || 'https://autolysis.onrender.com';
    const receiptLine = shareToken ? `${origin}/receipt/${shareToken}` : 'Enable sharing to generate a live public receipt URL.';
    sf.addText([
      { text: `Isolation Forest anomalies flagged: ${Number(anomCount).toLocaleString()} (${anomPct}%)\n`, options: { bold: true, fontSize: 13.5, color: THEME.navy } },
      { text: 'Cross-check flagged metrics on the Charts and Stats tabs before removing rows.\n\n', options: { fontSize: 12, color: THEME.slate } },
      { text: 'Verification Receipt:\n', options: { bold: true, fontSize: 12, color: THEME.navy } },
      { text: receiptLine, options: { fontSize: 11, color: THEME.accent } },
    ], {
      x: 0.65, y: 1.25, w: 8.7, h: 3.1, fontFace: cfg.fontFace, rtlMode: cfg.rtl, align: cfg.rtl ? 'right' : 'left',
    });

    const stem = filename.replace(/\.[^.]+$/, '').replace(/[^A-Za-z0-9._-]+/g, '_').slice(0, 64) || 'autolysis';
    await pptx.writeFile({ fileName: `${stem}_executive_deck.pptx` });
    return { slides: slideNo, rtl: cfg.rtl, unbranded: cfg.unbranded };
  }

  window.PptxExportModule = {
    exportPptxDeck,
    ensurePptxGen,
    _buildDeckConfig,
    _extractBullets,
    _cleanText,
    _mx,
    THEME,
    PPTX_CDN_URL,
    PPTX_CDN_SRI,
  };
})();
