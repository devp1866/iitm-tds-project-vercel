/**
 * static/js/story_cards.js — Autolysis v3 (Phase 3)
 * Swipeable & keyboard-navigable 5-card story strip on /report/<share_token>,
 * with RTL-safe scrollIntoView, deep-link anchors, and client-side Canvas PNG copy.
 */
(function () {
  'use strict';

  function _t(key, fallback) {
    if (window.I18N?.t) {
      const val = I18N.t(key);
      if (val && val !== key) return val;
    }
    return fallback;
  }

  let _activeSetter = null;

  function _esc(v) {
    if (window.escapeHtml) return window.escapeHtml(v);
    return String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function _extractHeadline(markdown) {
    const lines = String(markdown || '').split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('#') && !l.startsWith('---'));
    for (const line of lines) {
      const clean = line.replace(/^[-*•>]\s*/, '').replace(/\*\*([^*]+)\*\*/g, '$1').replace(/`([^`]+)`/g, '$1').trim();
      if (clean.length >= 16) return clean.slice(0, 170);
    }
    return 'Deterministic summary computed from your uploaded dataset.';
  }

  function _buildCardsData(data) {
    const ad = data.anomaly_data || {};
    const ctx = data.summary_meta || {};
    const topCorr = Array.isArray(ctx.top_correlations) && ctx.top_correlations[0];
    const clean = ctx.cleaning_report;
    const rowsN = Number(ctx.rows_analyzed);
    const hasRowsN = Number.isFinite(rowsN) && rowsN > 0;
    const zeroRaw = ctx.zero_raw_rows_sent === true;
    const corrNum = topCorr ? Number(topCorr.correlation) : NaN;
    const anomCount = Number(ad.anomaly_count || 0);
    const safeAnomCount = Number.isFinite(anomCount) ? anomCount : 0;

    return [
      {
        id: 'story-card-executive',
        accent: 'story-accent-sky',
        badgeClass: 'badge-sky',
        label: _t('story_exec', 'Executive Takeaway'),
        metric: hasRowsN ? `${rowsN.toLocaleString()} rows profiled` : (data.filename || 'Report'),
        body: _extractHeadline(data.readme),
      },
      {
        id: 'story-card-correlation',
        accent: 'story-accent-mint',
        badgeClass: 'badge-mint',
        label: _t('story_corr', 'Top Correlation'),
        metric: Number.isFinite(corrNum) ? `r = ${corrNum.toFixed(2)}` : 'No strong pair',
        body: topCorr && Number.isFinite(corrNum)
          ? `${topCorr.col1} vs ${topCorr.col2} — correlation does not prove causation.`
          : 'No numeric correlation pairs were recorded for this report.',
      },
      {
        id: 'story-card-anomaly',
        accent: 'story-accent-danger',
        badgeClass: 'badge-warn-rows',
        label: _t('story_anomaly', 'Biggest Anomaly'),
        metric: `${safeAnomCount.toLocaleString()} flagged (${ad.anomaly_pct ?? 0}%)`,
        body: ad.error
          ? String(ad.error)
          : 'Isolation Forest anomalies highlight unusual numeric combinations for review.',
      },
      {
        id: 'story-card-cleaning',
        accent: 'story-accent-mint',
        badgeClass: 'badge-mint',
        label: _t('story_clean', 'Cleaning Impact'),
        metric: clean ? `${clean.rows_before ?? '—'} → ${clean.rows_after ?? '—'} rows` : 'Raw input kept',
        body: clean && Array.isArray(clean.actions) && clean.actions.length
          ? `${clean.actions.length} rule(s) applied · ${clean.duplicates_removed || 0} duplicates removed.`
          : 'Auto-clean was not enabled for this run.',
      },
      {
        id: 'story-card-fingerprint',
        accent: 'story-accent-sky',
        badgeClass: 'badge-zero-rows',
        label: _t('story_fingerprint', 'Audit Fingerprint'),
        metric: ctx.recipe_hash ? `#${ctx.recipe_hash}` : 'Verified',
        body: zeroRaw
          ? '0 raw rows sent to AI · Aggregate-only allowlist enforced.'
          : 'Check receipt for full execution mode and verification metadata.',
      },
    ];
  }

  function _wrapCanvasText(ctx, text, x, y, maxW, lineH, maxLines = 4) {
    const words = String(text || '').split(/\s+/);
    let line = '';
    let lineCount = 0;
    for (let i = 0; i < words.length; i++) {
      const test = line ? `${line} ${words[i]}` : words[i];
      if (ctx.measureText(test).width > maxW && line) {
        ctx.fillText(line, x, y + lineCount * lineH);
        line = words[i];
        lineCount += 1;
        if (lineCount >= maxLines - 1) {
          ctx.fillText(line + (i < words.length - 1 ? '…' : ''), x, y + lineCount * lineH);
          return;
        }
      } else {
        line = test;
      }
    }
    if (line) ctx.fillText(line, x, y + lineCount * lineH);
  }

  async function _copyCardAsPng(card) {
    if (document.fonts?.ready) {
      try { await document.fonts.ready; } catch {}
    }
    const canvas = document.createElement('canvas');
    canvas.width = 1200;
    canvas.height = 630;
    const ctx = canvas.getContext('2d');
    const lang = document.documentElement.lang || 'en';
    const isRtl = document.documentElement.dir === 'rtl' || lang === 'ar';

    const css = (typeof getComputedStyle === 'function' && document.documentElement)
      ? getComputedStyle(document.documentElement)
      : null;
    const tok = (name, fb) => (css?.getPropertyValue(name)?.trim() || fb);

    ctx.fillStyle = tok('--bg-canvas', '#081119');
    ctx.fillRect(0, 0, 1200, 630);
    ctx.fillStyle = tok('--bg-surface', '#0e1a26');
    ctx.fillRect(48, 48, 1104, 534);
    ctx.fillStyle = tok('--p-sky-400', '#8ecaff');
    ctx.fillRect(48, 48, 1104, 10);

    ctx.direction = isRtl ? 'rtl' : 'ltr';
    ctx.textAlign = isRtl ? 'right' : 'left';
    const x = isRtl ? 1096 : 104;

    const labelText = (lang === 'ar' || lang === 'hi') ? card.label : card.label.toUpperCase();
    const metricText = isRtl ? `\u2066${card.metric}\u2069` : card.metric;
    ctx.fillStyle = tok('--accent-mint', '#7ef2e0');
    ctx.font = 'bold 24px Inter, "Noto Sans Arabic", "Noto Sans Devanagari", Arial, sans-serif';
    ctx.fillText(labelText, x, 138);

    ctx.fillStyle = tok('--text-primary', '#eaf3fa');
    ctx.font = 'bold 54px "Space Grotesk", Inter, "Noto Sans Arabic", "Noto Sans Devanagari", Arial, sans-serif';
    _wrapCanvasText(ctx, metricText, x, 226, 992, 64, 2);

    ctx.fillStyle = tok('--text-secondary', '#a8c3d8');
    ctx.font = '28px Inter, "Noto Sans Arabic", "Noto Sans Devanagari", Arial, sans-serif';
    _wrapCanvasText(ctx, card.body, x, 344, 992, 42, 4);

    ctx.fillStyle = tok('--text-muted', '#82a4be');
    ctx.font = '20px "JetBrains Mono", "Noto Sans Arabic", "Noto Sans Devanagari", monospace';
    ctx.fillText(_t('story_footer', 'Autolysis · Auditable Zero-Raw-Row Analysis'), x, 540);

    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
    if (!blob) throw new Error('Canvas PNG export unavailable.');

    if (navigator.clipboard?.write && window.ClipboardItem) {
      try {
        await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
        return 'copied';
      } catch {}
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${card.id}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return 'downloaded';
  }

  function render(data) {
    const section = document.getElementById('story-cards-section');
    const track = document.getElementById('story-cards-track');
    const dotsWrap = document.getElementById('story-dots');
    const counter = document.getElementById('story-counter');
    if (!section || !track || !dotsWrap) return;

    const cards = _buildCardsData(data || {});
    let activeIdx = 0;

    track.innerHTML = '';
    dotsWrap.innerHTML = '';
    const cardEls = [];
    const dotEls = [];

    const setActive = (idx, scroll = true) => {
      activeIdx = Math.max(0, Math.min(cards.length - 1, idx));
      if (counter) counter.textContent = `${activeIdx + 1} / ${cards.length}`;
      dotEls.forEach((d, i) => {
        const on = i === activeIdx;
        d.classList.toggle('active', on);
        d.setAttribute('aria-current', on ? 'true' : 'false');
      });
      if (scroll && cardEls[activeIdx]) {
        cardEls[activeIdx].scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'start' });
      }
    };

    cards.forEach((card, i) => {
      const el = document.createElement('article');
      el.id = card.id;
      el.className = `story-card ${card.accent}`;
      el.setAttribute('role', 'group');
      el.setAttribute('aria-roledescription', 'slide');
      el.setAttribute('aria-label', `${i + 1} of ${cards.length}: ${card.label}`);
      el.innerHTML = `
        <div class="story-card-top">
          <span class="badge ${card.badgeClass}">${_esc(card.label)}</span>
          <span class="story-card-index">${i + 1} / ${cards.length}</span>
        </div>
        <div class="story-card-metric"><bdi dir="ltr">${_esc(card.metric)}</bdi></div>
        <p class="story-card-body">${_esc(card.body)}</p>
        <div class="story-card-actions">
          <button type="button" class="btn btn-secondary btn-sm" data-copy-png="${card.id}">${_esc(_t('story_copy_png', 'Copy PNG'))}</button>
          <button type="button" class="btn btn-ghost btn-sm" data-copy-anchor="${card.id}" aria-label="Copy link to ${_esc(card.label)}">${_esc(_t('story_copy_link', 'Copy link'))}</button>
        </div>`;

      el.querySelector('[data-copy-png]')?.addEventListener('click', async btnEv => {
        const btn = btnEv.currentTarget;
        try {
          const outcome = await _copyCardAsPng(card);
          btn.textContent = outcome === 'copied'
            ? _t('story_copied_png', 'Copied PNG')
            : _t('story_saved_png', 'Saved PNG');
          setTimeout(() => { btn.textContent = _t('story_copy_png', 'Copy PNG'); }, 1800);
        } catch {
          if (typeof toast === 'function') toast('error', 'PNG export failed', 'Try again in a modern browser.');
        }
      });

      el.querySelector('[data-copy-anchor]')?.addEventListener('click', async btnEv => {
        const btn = btnEv.currentTarget;
        if (window.history?.replaceState) window.history.replaceState(null, '', `#${card.id}`);
        let copied = false;
        if (navigator.clipboard?.writeText) {
          try { await navigator.clipboard.writeText(window.location.href); copied = true; } catch {}
        }
        btn.textContent = copied ? _t('story_link_copied', 'Link copied') : 'URL updated';
        setTimeout(() => { btn.textContent = _t('story_copy_link', 'Copy link'); }, 1800);
      });

      track.appendChild(el);
      cardEls.push(el);

      const dot = document.createElement('button');
      dot.type = 'button';
      dot.className = `story-dot${i === 0 ? ' active' : ''}`;
      dot.setAttribute('aria-current', i === 0 ? 'true' : 'false');
      dot.setAttribute('aria-label', `Card ${i + 1}: ${card.label}`);
      dot.addEventListener('click', () => setActive(i, true));
      dotsWrap.appendChild(dot);
      dotEls.push(dot);
    });

    _activeSetter = delta => setActive(activeIdx + delta, true);
    const prevBtn = document.getElementById('story-prev-btn');
    const nextBtn = document.getElementById('story-next-btn');
    if (prevBtn && !prevBtn.dataset.bound) {
      prevBtn.dataset.bound = '1';
      prevBtn.addEventListener('click', () => _activeSetter?.(-1));
    }
    if (nextBtn && !nextBtn.dataset.bound) {
      nextBtn.dataset.bound = '1';
      nextBtn.addEventListener('click', () => _activeSetter?.(1));
    }
    if (!track.dataset.bound) {
      track.dataset.bound = '1';
      track.addEventListener('keydown', e => {
        const isRtl = document.documentElement.dir === 'rtl';
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          _activeSetter?.(isRtl ? -1 : 1);
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          _activeSetter?.(isRtl ? 1 : -1);
        }
      });
    }

    const hashIdx = cards.findIndex(c => `#${c.id}` === window.location.hash);
    if (hashIdx >= 0) {
      setActive(hashIdx, true);
      cardEls[hashIdx].classList.add('is-targeted');
    } else {
      setActive(0, false);
    }
    section.classList.remove('hidden');
  }

  window.StoryCards = { render, _buildCardsData };
})();
