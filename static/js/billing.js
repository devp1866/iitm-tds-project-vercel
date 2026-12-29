/**
 * static/js/billing.js — Production Razorpay Checkout Client (Orders + Subscriptions)
 * Lazy-loads checkout.razorpay.com/v1/checkout.js ONLY on explicit checkout click.
 * Never trusts client amounts/plan IDs/statuses; always verifies via /api/v1/billing/verify
 * using the SERVER-issued checkout_id.
 */
(function () {
  'use strict';

  const RAZORPAY_SDK_URL = 'https://checkout.razorpay.com/v1/checkout.js';
  const REQ_TIMEOUT_MS = 15_000;
  let _sdkPromise = null;
  let _catalog = {};
  let _busy = false;
  let _paymentFailed = false;

  function _setStatus(msg, kind = '') {
    const el = document.getElementById('pricing-checkout-status');
    if (!el) return;
    el.textContent = msg || '';
    el.className = `ws-status-line pricing-checkout-status${kind ? ` ws-status-${kind}` : ''}`;
  }

  function _setStatusHtml(html, kind = '') {
    const el = document.getElementById('pricing-checkout-status');
    if (!el) return;
    el.innerHTML = html || '';
    el.className = `ws-status-line pricing-checkout-status${kind ? ` ws-status-${kind}` : ''}`;
  }

  function _esc(v) {
    if (window.escapeHtml) return window.escapeHtml(v);
    return String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  async function _api(url, opts = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), REQ_TIMEOUT_MS);
    try {
      const fn = window.AuthModule?.authenticatedFetch
        ? AuthModule.authenticatedFetch.bind(AuthModule)
        : fetch;
      const res = await fn(url, { ...opts, signal: ctrl.signal });
      const data = await res.json().catch(() => ({}));
      return { ok: res.ok, status: res.status, data };
    } finally {
      clearTimeout(timer);
    }
  }

  function _loadRazorpaySdk() {
    if (window.Razorpay) return Promise.resolve(window.Razorpay);
    if (_sdkPromise) return _sdkPromise;
    _sdkPromise = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = RAZORPAY_SDK_URL;
      s.async = true;
      s.onload = () => (window.Razorpay ? resolve(window.Razorpay) : reject(new Error('Razorpay Checkout failed to initialize.')));
      s.onerror = () => {
        _sdkPromise = null;
        reject(new Error('Could not load Razorpay Checkout script (check network or CSP).'));
      };
      document.head.appendChild(s);
    });
    return _sdkPromise;
  }

  function _resolveSku(plan) {
    const cycle = window.AutolysisPricingState?.getCycle?.() || 'monthly';
    if (plan === 'report_pack') return 'report_pack';
    if (plan === 'pro') return cycle === 'annual' ? 'pro_annual' : 'pro_monthly';
    if (plan === 'team') return cycle === 'annual' ? 'team_annual' : 'team_monthly';
    return '';
  }

  function _currency() {
    return window.AutolysisPricingState?.getCurrency?.() || 'USD';
  }

  function _fmtDate(iso) {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '';
    return d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
  }

  function _syncButtonReadiness() {
    const cur = _currency();
    document.querySelectorAll('[data-plan]').forEach(btn => {
      if (_busy) {
        btn.disabled = true;
        return;
      }
      const sku = _resolveSku(btn.dataset.plan);
      const entry = _catalog[sku];
      const ready = !entry || !entry.configured || Boolean(entry.configured[cur]);
      btn.disabled = !ready;
      if (!ready) {
        btn.setAttribute('title', `Configure ${sku.toUpperCase()} (${cur}) Razorpay plan ID on server.`);
      } else {
        btn.removeAttribute('title');
      }
    });
  }

  function _renderAccountBar(ent) {
    const bar = document.getElementById('pricing-account-bar');
    const planEl = document.getElementById('pricing-current-plan');
    const metaEl = document.getElementById('pricing-current-meta');
    const cancelWrap = document.getElementById('pricing-cancel-wrap');
    if (!bar || !planEl || !metaEl) return;
    if (!ent) {
      bar.classList.add('hidden');
      return;
    }
    bar.classList.remove('hidden');
    const tier = String(ent.plan_tier || 'free').toUpperCase();
    planEl.textContent = tier.replace('_', ' ');
    planEl.className = `badge ${ent.has_active_subscription ? 'badge-mint' : (ent.report_credits_balance > 0 ? 'badge-sky' : 'badge-slate')}`;
    const parts = [];
    if (ent.has_active_subscription && ent.current_period_end) {
      parts.push(ent.cancel_at_period_end
        ? `Cancels at period end (${_fmtDate(ent.current_period_end)})`
        : `Active until ${_fmtDate(ent.current_period_end)}`);
    }
    parts.push(`${ent.report_credits_balance || 0} report credits`);
    metaEl.textContent = parts.join(' · ');
    cancelWrap?.classList.toggle('hidden', !ent.can_cancel);
  }

  async function refreshBillingStatus() {
    if (!window.AuthModule?.getUser?.()) {
      _renderAccountBar(null);
      return;
    }
    try {
      const { ok, data } = await _api('/api/v1/billing/status');
      if (!ok) return;
      _catalog = data.catalog || {};
      _renderAccountBar(data.entitlement || null);
      _syncButtonReadiness();
    } catch {
      // Keep pricing page usable even if status probe fails transiently.
    }
  }

  async function _startCheckout(plan) {
    if (_busy) return;
    const user = window.AuthModule?.getUser?.();
    if (!user) {
      _setStatus('Please sign in first to complete checkout.', 'info');
      window.AuthModule?.open?.('Please sign in to complete checkout.');
      return;
    }
    const sku = _resolveSku(plan);
    const currency = _currency();
    if (!sku) return;

    const isSub = plan === 'pro' || plan === 'team';
    const endpoint = isSub ? '/api/v1/billing/subscriptions' : '/api/v1/billing/orders';
    _busy = true;
    _paymentFailed = false;
    _syncButtonReadiness();
    _setStatus('Preparing secure Razorpay checkout...', 'info');

    try {
      const [sdkCtor, createRes] = await Promise.all([
        _loadRazorpaySdk(),
        _api(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ sku, currency }),
        }),
      ]);
      if (!createRes.ok) {
        _setStatus(createRes.data?.error || 'Could not start checkout. Please try again.', 'error');
        _busy = false;
        _syncButtonReadiness();
        return;
      }

      const payload = isSub ? createRes.data.subscription : createRes.data.order;
      const serverCheckoutId = isSub ? payload?.subscription_id : payload?.order_id;
      if (!payload?.key_id || !serverCheckoutId) {
        _setStatus('Gateway returned an incomplete checkout session.', 'error');
        _busy = false;
        _syncButtonReadiness();
        return;
      }

      const options = {
        key: payload.key_id,
        name: 'Autolysis',
        description: payload.label || sku,
        theme: { color: '#38bdf8' },
        prefill: {
          email: user.email || '',
          name: user.displayName || '',
        },
        modal: {
          ondismiss: () => {
            _busy = false;
            _syncButtonReadiness();
            if (!_paymentFailed) {
              _setStatus('Checkout closed — no charge was made.', 'info');
            }
          },
        },
        handler: async (response) => {
          _setStatus('Verifying payment with Razorpay...', 'info');
          try {
            const ver = await _api('/api/v1/billing/verify', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                checkout_id: serverCheckoutId,
                razorpay_payment_id: response.razorpay_payment_id || '',
                razorpay_signature: response.razorpay_signature || '',
              }),
            });
            if (!ver.ok) {
              _setStatus(ver.data?.error || 'Payment verification failed. Contact support if charged.', 'error');
              return;
            }
            const ent = ver.data?.entitlement || null;
            _renderAccountBar(ent);
            window.dispatchEvent(new CustomEvent('autolysis:billing-updated', { detail: ent }));
            _setStatusHtml(
              `Payment verified — ${_esc(payload.label || sku)} is active. <a class="proof-link" href="/workspace">Open Workspace →</a>`,
              'success'
            );
          } catch (err) {
            _setStatus(
              err?.name === 'AbortError'
                ? 'Verification timed out — if charged, webhook reconciliation will activate your plan shortly.'
                : 'Could not verify payment right now. Please refresh in a moment.',
              'error'
            );
          } finally {
            _busy = false;
            _syncButtonReadiness();
          }
        },
      };

      if (isSub) {
        options.subscription_id = serverCheckoutId;
      } else {
        options.order_id = serverCheckoutId;
        options.amount = payload.amount;
        options.currency = payload.currency;
      }

      const rzp = new sdkCtor(options);
      rzp.on('payment.failed', (failResp) => {
        _paymentFailed = true;
        const desc = failResp?.error?.description || 'Payment declined by bank or test card.';
        _setStatus(`Payment failed: ${desc}`, 'error');
        _busy = false;
        _syncButtonReadiness();
      });
      rzp.open();
    } catch (err) {
      _setStatus(
        err?.name === 'AbortError'
          ? 'Checkout request timed out. Please retry.'
          : (err?.message || 'Could not launch checkout.'),
        'error'
      );
      _busy = false;
      _syncButtonReadiness();
    }
  }

  function _wireCancelControls() {
    const startBtn = document.getElementById('pricing-cancel-sub-btn');
    const confirmBox = document.getElementById('pricing-cancel-confirm');
    const yesBtn = document.getElementById('pricing-cancel-yes-btn');
    const noBtn = document.getElementById('pricing-cancel-no-btn');
    startBtn?.addEventListener('click', () => {
      startBtn.classList.add('hidden');
      confirmBox?.classList.remove('hidden');
    });
    noBtn?.addEventListener('click', () => {
      confirmBox?.classList.add('hidden');
      startBtn?.classList.remove('hidden');
    });
    yesBtn?.addEventListener('click', async () => {
      yesBtn.disabled = true;
      _setStatus('Cancelling recurring renewal...', 'info');
      try {
        const res = await _api('/api/v1/billing/subscription/cancel', { method: 'POST' });
        if (!res.ok) {
          _setStatus(res.data?.error || 'Could not cancel renewal.', 'error');
          return;
        }
        confirmBox?.classList.add('hidden');
        startBtn?.classList.remove('hidden');
        _renderAccountBar(res.data?.entitlement || null);
        _setStatus('Renewal cancelled. Your paid access remains active until the end of the current period.', 'success');
      } catch {
        _setStatus('Request timed out while cancelling renewal. Please retry.', 'error');
      } finally {
        yesBtn.disabled = false;
      }
    });
  }

  document.addEventListener('DOMContentLoaded', async () => {
    document.querySelectorAll('[data-plan]').forEach(btn => {
      btn.addEventListener('click', () => _startCheckout(btn.dataset.plan));
    });
    _wireCancelControls();
    if (window.AuthModule?.ready) {
      await Promise.race([
        AuthModule.ready.catch(() => null),
        new Promise(r => setTimeout(r, 8000)),
      ]);
    }
    await refreshBillingStatus();
  });

  window.addEventListener('autolysis:auth-changed', refreshBillingStatus);
  window.addEventListener('autolysis:pricing-changed', _syncButtonReadiness);
})();
