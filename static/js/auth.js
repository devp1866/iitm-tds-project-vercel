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

  function needsVerifiedEmail() {
    return Boolean(config.requireAuth && config.requireVerifiedEmail !== false);
  }

  const ready = new Promise(resolve => {
    if (!config.firebase?.apiKey || !window.firebase) {
      resolve(null);
      return;
    }
    try {
      if (!firebase.apps.length) firebase.initializeApp(config.firebase);
      auth = firebase.auth();
      auth.onAuthStateChanged(next => {
        const effectiveNext = next && (!needsVerifiedEmail() || next.emailVerified) ? next : null;
        const signedOut = initialized && user && !effectiveNext && !suppressReload;
        suppressReload = false;
        user = effectiveNext;
        initialized = true;
        updateControls();
        if (signedOut) window.location.reload();
        resolve(effectiveNext);
      });
    } catch (error) {
      console.error('Firebase Auth initialization failed', error);
      resolve(null);
    }
  });

  function modal(open) {
    document.getElementById('auth-modal-overlay')?.classList.toggle('open', open);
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

  function updateControls() {
    const openBtn = document.getElementById('auth-open-btn');
    const userBtn = document.getElementById('auth-user-btn');
    if (!openBtn || !userBtn) return;
    if (user) {
      openBtn.classList.add('hidden');
      userBtn.classList.remove('hidden');
      userBtn.textContent = user.email || 'Account';
      userBtn.title = 'Sign out';
    } else {
      openBtn.classList.remove('hidden');
      userBtn.classList.add('hidden');
      userBtn.textContent = '';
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
      document.getElementById('auth-resend-btn')?.classList.add('hidden');
      modal(false);
    } catch (error) {
      message(friendlyAuthError(error), 'error');
    } finally {
      button.disabled = false;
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
    const next = { ...options, headers: new Headers(options.headers || {}) };
    if (user) next.headers.set('Authorization', `Bearer ${await user.getIdToken()}`);
    return fetch(input, next);
  }

  document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('auth-open-btn')?.addEventListener('click', () => { setMode(false); modal(true); });
    document.getElementById('auth-user-btn')?.addEventListener('click', async () => {
      if (auth) {
        suppressReload = false;
        await auth.signOut();
      }
    });
    document.getElementById('auth-close-btn')?.addEventListener('click', () => modal(false));
    document.getElementById('auth-mode-btn')?.addEventListener('click', () => setMode(!signUpMode));
    document.getElementById('auth-resend-btn')?.addEventListener('click', resendVerification);
    document.getElementById('auth-reset-btn')?.addEventListener('click', requestPasswordReset);
    document.getElementById('auth-form')?.addEventListener('submit', submit);
    document.getElementById('auth-modal-overlay')?.addEventListener('click', event => {
      if (event.target.id === 'auth-modal-overlay') modal(false);
    });
    updateControls();
  });

  window.AuthModule = {
    authenticatedFetch,
    getUser: () => user,
    ready,
    open: (promptMsg = '') => {
      setMode(false);
      if (promptMsg) message(promptMsg, 'info');
      modal(true);
    },
  };
})();
