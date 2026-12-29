/** Firebase email/password authentication and authenticated API requests. */
(function () {
  'use strict';

  const config = window.AUTOLYSIS_CONFIG || {};
  let auth = null;
  let user = null;
  let initialized = false;
  let signUpMode = false;
  let suppressReload = false;
  let resendCooldownUntil = 0;
  let resendTimer = null;
  let pendingRedirectError = null;

  function needsVerifiedEmail() {
    return Boolean(config.requireAuth && config.requireVerifiedEmail !== false);
  }

  function emitAuthChanged(nextUser, opts = {}) {
    window.dispatchEvent(new CustomEvent('autolysis:auth-changed', {
      detail: {
        user: nextUser || null,
        interactive: Boolean(opts.interactive),
      },
    }));
  }

  const ready = new Promise(resolve => {
    if (!config.firebase?.apiKey || !window.firebase) {
      initialized = true;
      document.getElementById('auth-controls')?.classList.remove('auth-loading');
      resolve(null);
      return;
    }
    setTimeout(() => {
      document.getElementById('auth-controls')?.classList.remove('auth-loading');
    }, 3000);
    try {
      if (!firebase.apps.length) firebase.initializeApp(config.firebase);
      auth = firebase.auth();
      auth.getRedirectResult()
        .then(result => {
          if (!result?.user) return;
          if (needsVerifiedEmail() && !result.user.emailVerified) {
            silentSignOut();
            const email = result.user.email || 'this account';
            const msgText = `Your Google account email (${email}) is not verified. Verify it with Google and try again.`;
            if (document.readyState === 'loading') {
              pendingRedirectError = msgText;
            } else {
              message(msgText, 'error');
              modal(true);
            }
            return;
          }
          try { sessionStorage.setItem('autolysis_pending_welcome', result.user.uid || '1'); } catch {}
        })
        .catch(error => {
          const msgText = friendlyAuthError(error);
          if (document.readyState === 'loading') {
            pendingRedirectError = msgText;
          } else {
            message(msgText, 'error');
            modal(true);
          }
        });
      auth.onAuthStateChanged(next => {
        const effectiveNext = next && (!needsVerifiedEmail() || next.emailVerified) ? next : null;
        const prevUid = user?.uid || null;
        const nextUid = effectiveNext?.uid || null;
        const signedOut = initialized && user && !effectiveNext && !suppressReload;
        suppressReload = false;
        user = effectiveNext;
        initialized = true;
        updateControls();
        let isRedirectWelcome = false;
        if (effectiveNext?.uid) {
          try {
            if (sessionStorage.getItem('autolysis_pending_welcome') === effectiveNext.uid) {
              isRedirectWelcome = true;
              sessionStorage.removeItem('autolysis_pending_welcome');
            }
          } catch {}
        }
        if (prevUid !== nextUid) emitAuthChanged(effectiveNext, { interactive: isRedirectWelcome });
        if (signedOut) {
          try { sessionStorage.removeItem('autolysis_result'); } catch {}
          if (window.history?.replaceState) window.history.replaceState(null, '', '/');
          window.location.reload();
        }
        resolve(effectiveNext);
      });
    } catch (error) {
      console.error('Firebase Auth initialization failed', error);
      resolve(null);
    }
  });

  function setMenuOpen(open) {
    const menu = document.getElementById('auth-user-menu');
    const trigger = document.getElementById('auth-user-btn');
    if (!menu || !trigger) return;
    menu.classList.toggle('hidden', !open);
    trigger.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  function resetPasswordVisibility() {
    const pw = document.getElementById('auth-password');
    const toggle = document.getElementById('auth-pw-toggle');
    if (pw) pw.type = 'password';
    if (toggle) {
      toggle.textContent = 'Show';
      toggle.setAttribute('aria-label', 'Show password');
      toggle.setAttribute('aria-pressed', 'false');
    }
  }

  function modal(open) {
    const overlay = document.getElementById('auth-modal-overlay');
    if (!overlay) return;
    overlay.classList.toggle('open', open);
    if (open) {
      window.ModalFocus?.open(overlay, {
        initialFocus: document.getElementById('auth-email'),
        onClose: () => modal(false),
      });
    } else {
      window.ModalFocus?.close(overlay, { restoreFocus: true });
    }
    if (open) {
      setMenuOpen(false);
      setTimeout(() => document.getElementById('auth-email')?.focus(), 40);
    } else {
      resetPasswordVisibility();
    }
  }

  function message(text, tone = 'info') {
    const el = document.getElementById('auth-form-message');
    if (!el) return;
    el.textContent = text || '';
    if (tone === true || tone === 'error') {
      el.style.color = 'var(--clr-error)';
    } else if (tone === 'success') {
      el.style.color = 'var(--clr-success)';
    } else {
      el.style.color = '';
    }
  }

  function friendlyAuthError(error) {
    const code = error?.code || '';
    switch (code) {
      case 'auth/too-many-requests':
        return 'Firebase temporarily rate-limited this browser/IP (too many sign-in or verification attempts). Wait 15–60 minutes before retrying, try Forgot password? once cooled down, or use Try Demo CSV without signing in.';
      case 'auth/email-already-in-use':
        return 'An account with this email already exists. Click Sign in below (or Forgot password? to reset it).';
      case 'auth/invalid-credential':
      case 'auth/wrong-password':
      case 'auth/user-not-found':
        return 'Incorrect email or password. Double-check your entry or click Forgot password?.';
      case 'auth/weak-password':
        return 'Password must be at least 8 characters.';
      case 'auth/invalid-email':
        return 'Please enter a valid email address.';
      case 'auth/account-exists-with-different-credential':
        return 'An account already exists for this email using a different sign-in method (such as email/password). Sign in with that method instead.';
      case 'auth/popup-blocked':
        return 'Your browser blocked the sign-in window. Autolysis uses redirect sign-in — allow redirects for this site and retry.';
      case 'auth/cancelled-popup-request':
        return 'Sign-in was cancelled before completion. Click Continue with Google to try again.';
      case 'auth/unauthorized-domain':
        return 'This domain is not authorized for Google Sign-In in Firebase Console yet. Use email/password or add this domain under Authentication → Settings.';
      case 'auth/operation-not-allowed':
        return 'Google Sign-In is not enabled for this Firebase project yet. Enable the Google provider in Firebase Console or use email/password.';
      case 'auth/network-request-failed':
        return 'Network error while reaching Firebase Auth. Check your connection and try again.';
      default:
        return error?.message || 'Authentication failed. Please try again.';
    }
  }

  function startResendCooldown(seconds = 60) {
    const btn = document.getElementById('auth-resend-btn');
    if (resendTimer) clearInterval(resendTimer);
    resendCooldownUntil = Date.now() + seconds * 1000;
    const render = () => {
      if (!btn) return;
      const remaining = Math.ceil((resendCooldownUntil - Date.now()) / 1000);
      if (remaining <= 0) {
        clearInterval(resendTimer);
        resendTimer = null;
        btn.disabled = false;
        btn.textContent = 'Resend verification email';
      } else {
        btn.disabled = true;
        btn.textContent = `Resend verification email (${remaining}s)`;
      }
    };
    render();
    resendTimer = setInterval(render, 1000);
  }

  async function silentSignOut() {
    if (!auth || !auth.currentUser) return;
    suppressReload = true;
    await auth.signOut().catch(() => {});
    suppressReload = false;
  }

  async function performSignOut() {
    setMenuOpen(false);
    try { sessionStorage.removeItem('autolysis_result'); } catch {}
    if (window.ChatModule?.reset) window.ChatModule.reset();
    if (window.history?.replaceState) window.history.replaceState(null, '', '/');
    if (auth) {
      suppressReload = false;
      await auth.signOut().catch(() => {});
    } else {
      user = null;
      updateControls();
      emitAuthChanged(null);
    }
  }

  function updateControls() {
    const openBtn = document.getElementById('auth-open-btn');
    const signedInWrap = document.getElementById('auth-signed-in');
    const emailPill = document.getElementById('auth-user-email');
    const avatar = document.getElementById('auth-avatar');
    const menuEmail = document.getElementById('auth-menu-email');
    const menuStatus = document.getElementById('auth-menu-status');
    const menuUid = document.getElementById('auth-menu-uid');
    if (!openBtn || !signedInWrap) return;

    if (initialized) {
      document.getElementById('auth-controls')?.classList.remove('auth-loading');
    }
    if (user) {
      const email = user.email || 'Account';
      const uid = user.uid || '';
      openBtn.classList.add('hidden');
      signedInWrap.classList.remove('hidden');
      if (emailPill) emailPill.textContent = email;
      if (avatar) avatar.textContent = (email.trim()[0] || 'U').toUpperCase();
      if (menuEmail) menuEmail.textContent = email;
      if (menuStatus) menuStatus.textContent = user.emailVerified ? 'Verified account' : 'Signed in';
      if (menuUid) {
        menuUid.textContent = uid.length > 14 ? `${uid.slice(0, 6)}…${uid.slice(-4)}` : (uid || '—');
        menuUid.title = uid;
      }
    } else {
      openBtn.classList.remove('hidden');
      signedInWrap.classList.add('hidden');
      setMenuOpen(false);
      if (emailPill) emailPill.textContent = '';
      if (menuEmail) menuEmail.textContent = '';
      if (menuUid) { menuUid.textContent = '—'; menuUid.title = ''; }
    }
    if (config.requireAuth && !user) {
      document.body.classList.add('auth-required');
    } else {
      document.body.classList.remove('auth-required');
    }
    const guestBanner = document.getElementById('guest-auth-banner');
    if (guestBanner) {
      guestBanner.classList.toggle('hidden', !config.requireAuth || Boolean(user));
    }
  }

  function setMode(nextSignUp, opts = {}) {
    signUpMode = nextSignUp;
    document.getElementById('auth-modal-title').textContent = signUpMode ? 'Create your Autolysis account' : 'Sign in to Autolysis';
    document.getElementById('auth-submit-btn').textContent = signUpMode ? 'Create account' : 'Sign in';
    document.getElementById('auth-mode-btn').textContent = signUpMode ? 'Already have an account? Sign in' : 'Create an account';
    document.getElementById('auth-reset-btn')?.classList.toggle('hidden', signUpMode);
    document.getElementById('auth-resend-btn')?.classList.toggle('hidden', !opts.showResend);
    const pwInput = document.getElementById('auth-password');
    if (pwInput) pwInput.setAttribute('autocomplete', signUpMode ? 'new-password' : 'current-password');
    resetPasswordVisibility();
    if (!opts.preserveMessage) message('');
  }

  async function submit(event) {
    event.preventDefault();
    if (!auth) {
      message('Authentication is not configured yet. Add the Firebase web configuration.', 'error');
      return;
    }
    const email = document.getElementById('auth-email').value.trim();
    const password = document.getElementById('auth-password').value;
    const button = document.getElementById('auth-submit-btn');
    button.disabled = true;
    message(signUpMode ? 'Creating account…' : 'Signing in…');
    try {
      if (signUpMode) {
        const credential = await auth.createUserWithEmailAndPassword(email, password);
        let verifySent = false;
        let verifyErr = null;
        try {
          await credential.user.sendEmailVerification();
          verifySent = true;
        } catch (err) {
          verifyErr = err;
        }
        await silentSignOut();
        setMode(false, { preserveMessage: true, showResend: true });
        if (verifySent) {
          startResendCooldown(60);
          message(`Account created! Open the verification link sent to ${email} (check Spam/Promotions too), then click Sign in.`, 'success');
        } else {
          message(`Account created for ${email}, but sending the verification email failed (${friendlyAuthError(verifyErr)}). Wait before resending.`, 'error');
        }
        return;
      }

      const credential = await auth.signInWithEmailAndPassword(email, password);
      if (needsVerifiedEmail() && !credential.user.emailVerified) {
        await credential.user.reload().catch(() => {});
        const refreshed = auth.currentUser;
        if (!refreshed || !refreshed.emailVerified) {
          await silentSignOut();
          document.getElementById('auth-resend-btn')?.classList.remove('hidden');
          message(`Your email (${email}) is not verified yet. Check your inbox or Spam folder and click the verification link before signing in.`, 'error');
          return;
        }
      }
      user = auth.currentUser || credential.user;
      updateControls();
      emitAuthChanged(user, { interactive: true });
      document.getElementById('auth-resend-btn')?.classList.add('hidden');
      modal(false);
    } catch (error) {
      message(friendlyAuthError(error), 'error');
    } finally {
      button.disabled = false;
    }
  }

  async function signInWithGoogle() {
    if (!auth || !window.firebase?.auth?.GoogleAuthProvider) {
      message('Google Sign-In is not configured yet. Add the Firebase web configuration.', 'error');
      return;
    }
    const googleBtn = document.getElementById('auth-google-btn');
    const submitBtn = document.getElementById('auth-submit-btn');
    if (googleBtn) googleBtn.disabled = true;
    if (submitBtn) submitBtn.disabled = true;
    message('Redirecting to Google…', 'info');
    try {
      const provider = new firebase.auth.GoogleAuthProvider();
      provider.setCustomParameters({ prompt: 'select_account' });
      await auth.signInWithRedirect(provider);
    } catch (error) {
      if (googleBtn) googleBtn.disabled = false;
      if (submitBtn) submitBtn.disabled = false;
      message(friendlyAuthError(error), 'error');
    }
  }

  async function resendVerification() {
    if (!auth) return message('Authentication is not configured yet.', 'error');
    if (Date.now() < resendCooldownUntil) return;
    const email = document.getElementById('auth-email').value.trim();
    const password = document.getElementById('auth-password').value;
    if (!email || !password) {
      return message('Enter your email and password above, then click Resend verification email.', 'error');
    }
    const btn = document.getElementById('auth-resend-btn');
    if (btn) btn.disabled = true;
    message('Checking verification status…');
    try {
      const credential = await auth.signInWithEmailAndPassword(email, password);
      await credential.user.reload().catch(() => {});
      const current = auth.currentUser || credential.user;
      if (current.emailVerified) {
        user = current;
        updateControls();
        emitAuthChanged(user, { interactive: true });
        btn?.classList.add('hidden');
        modal(false);
        return;
      }
      await current.sendEmailVerification();
      await silentSignOut();
      startResendCooldown(60);
      message(`Verification link sent to ${email}. Open it from your inbox (or Spam folder), then click Sign in.`, 'success');
    } catch (error) {
      await silentSignOut();
      message(friendlyAuthError(error), 'error');
    } finally {
      if (btn && Date.now() >= resendCooldownUntil) btn.disabled = false;
    }
  }

  async function requestPasswordReset() {
    if (!auth) return message('Authentication is not configured yet.', 'error');
    const email = document.getElementById('auth-email').value.trim();
    if (!email) return message('Enter your email address first.', 'error');
    try {
      await auth.sendPasswordResetEmail(email);
      message('Password reset email sent. Check your inbox (and Spam folder).', 'success');
    } catch (error) {
      message(friendlyAuthError(error), 'error');
    }
  }

  async function authenticatedFetch(input, options = {}) {
    await ready;
    const buildInit = token => {
      const headers = new Headers(options.headers || {});
      if (token) headers.set('Authorization', `Bearer ${token}`);
      return { ...options, headers };
    };
    if (!user) return fetch(input, buildInit(''));

    const token = await user.getIdToken();
    const res = await fetch(input, buildInit(token));
    if (res.status === 401) {
      try {
        const freshToken = await user.getIdToken(true);
        if (freshToken && freshToken !== token) {
          return fetch(input, buildInit(freshToken));
        }
      } catch {}
    }
    return res;
  }

  document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('auth-open-btn')?.addEventListener('click', () => { setMode(false); modal(true); });
    document.getElementById('auth-user-btn')?.addEventListener('click', event => {
      event.stopPropagation();
      const menu = document.getElementById('auth-user-menu');
      setMenuOpen(Boolean(menu && menu.classList.contains('hidden')));
    });
    document.getElementById('auth-signout-btn')?.addEventListener('click', performSignOut);
    document.getElementById('auth-signout-menu-btn')?.addEventListener('click', performSignOut);
    document.getElementById('auth-copy-uid-btn')?.addEventListener('click', async () => {
      const uid = user?.uid || '';
      if (!uid) return;
      const btn = document.getElementById('auth-copy-uid-btn');
      const live = document.getElementById('auth-copy-uid-status');
      let ok = false;
      if (navigator.clipboard?.writeText) {
        try { await navigator.clipboard.writeText(uid); ok = true; } catch {}
      }
      if (!ok) {
        try {
          const ta = document.createElement('textarea');
          ta.value = uid;
          ta.setAttribute('readonly', '');
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          ta.setSelectionRange(0, uid.length);
          ok = Boolean(document.execCommand('copy'));
          ta.remove();
        } catch {}
      }
      if (btn) {
        const label = window.I18N?.t ? I18N.t('auth_copy_uid') : 'Copy ID';
        const copied = window.I18N?.t ? I18N.t('auth_uid_copied') : 'Copied';
        btn.textContent = ok ? (copied && copied !== 'auth_uid_copied' ? copied : 'Copied') : 'Copy failed';
        clearTimeout(btn._uidTimer);
        btn._uidTimer = setTimeout(() => {
          btn.textContent = label && label !== 'auth_copy_uid' ? label : 'Copy ID';
        }, 1500);
      }
      if (live) {
        live.textContent = '';
        setTimeout(() => { live.textContent = ok ? 'User ID copied to clipboard.' : 'Could not copy User ID.'; }, 20);
      }
    });
    document.getElementById('auth-user-menu')?.addEventListener('keydown', event => {
      const items = Array.from(document.querySelectorAll('#auth-user-menu [role="menuitem"]'));
      const idx = items.indexOf(document.activeElement);
      if (!items.length) return;
      if (event.key === 'ArrowDown') { event.preventDefault(); items[(idx + 1) % items.length].focus(); }
      else if (event.key === 'ArrowUp') { event.preventDefault(); items[(idx - 1 + items.length) % items.length].focus(); }
      else if (event.key === 'Home') { event.preventDefault(); items[0].focus(); }
      else if (event.key === 'End') { event.preventDefault(); items[items.length - 1].focus(); }
      else if (event.key === 'Escape') {
        event.preventDefault();
        setMenuOpen(false);
        document.getElementById('auth-user-btn')?.focus();
      }
    });
    document.getElementById('auth-pw-toggle')?.addEventListener('click', () => {
      const pw = document.getElementById('auth-password');
      const toggle = document.getElementById('auth-pw-toggle');
      if (!pw || !toggle) return;
      const reveal = pw.type === 'password';
      pw.type = reveal ? 'text' : 'password';
      toggle.textContent = reveal ? 'Hide' : 'Show';
      toggle.setAttribute('aria-label', reveal ? 'Hide password' : 'Show password');
      toggle.setAttribute('aria-pressed', reveal ? 'true' : 'false');
    });
    document.getElementById('auth-close-btn')?.addEventListener('click', () => modal(false));
    document.getElementById('auth-mode-btn')?.addEventListener('click', () => setMode(!signUpMode));
    document.getElementById('auth-resend-btn')?.addEventListener('click', resendVerification);
    document.getElementById('auth-reset-btn')?.addEventListener('click', requestPasswordReset);
    document.getElementById('auth-form')?.addEventListener('submit', submit);
    document.getElementById('auth-google-btn')?.addEventListener('click', signInWithGoogle);
    window.addEventListener('pageshow', event => {
      if (event.persisted) {
        const gBtn = document.getElementById('auth-google-btn');
        const sBtn = document.getElementById('auth-submit-btn');
        if (gBtn) gBtn.disabled = false;
        if (sBtn) sBtn.disabled = false;
      }
    });
    if (pendingRedirectError) {
      message(pendingRedirectError, 'error');
      modal(true);
      pendingRedirectError = null;
    }
    document.getElementById('auth-modal-overlay')?.addEventListener('click', event => {
      if (event.target.id === 'auth-modal-overlay') modal(false);
    });
    document.addEventListener('click', event => {
      const wrap = document.getElementById('auth-signed-in');
      if (wrap && !wrap.contains(event.target)) setMenuOpen(false);
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape') {
        setMenuOpen(false);
        const authOverlay = document.getElementById('auth-modal-overlay');
        if (authOverlay?.classList.contains('open') && (!window.ModalFocus || window.ModalFocus.top()?.overlay === authOverlay)) {
          modal(false);
        }
      }
    });
    updateControls();
  });

  window.AuthModule = {
    authenticatedFetch,
    getUser: () => user,
    signOut: performSignOut,
    ready,
    open: (promptMsg = '') => {
      setMode(false);
      if (promptMsg) message(promptMsg, 'info');
      modal(true);
    },
  };
})();
