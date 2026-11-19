/** Firebase email/password authentication and authenticated API requests. */
(function () {
  'use strict';

  const config = window.AUTOLYSIS_CONFIG || {};
  let auth = null;
  let user = null;
  let initialized = false;
  let signUpMode = false;
  const ready = new Promise(resolve => {
    if (!config.firebase?.apiKey || !window.firebase) {
      resolve(null);
      return;
    }
    try {
      if (!firebase.apps.length) firebase.initializeApp(config.firebase);
      auth = firebase.auth();
      auth.onAuthStateChanged(next => {
        const signedOut = initialized && user && !next;
        user = next;
        initialized = true;
        updateControls();
        if (signedOut) window.location.reload();
        resolve(next);
      });
    } catch (error) {
      console.error('Firebase Auth initialization failed', error);
      resolve(null);
    }
  });

  function modal(open) {
    document.getElementById('auth-modal-overlay')?.classList.toggle('open', open);
  }

  function message(text, error = false) {
    const el = document.getElementById('auth-form-message');
    if (el) {
      el.textContent = text || '';
      el.style.color = error ? 'var(--clr-error)' : '';
    }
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
      try {
        sessionStorage.removeItem('autolysis_result');
        Object.keys(sessionStorage).filter(key => key.startsWith('chat_')).forEach(key => sessionStorage.removeItem(key));
      } catch {}
    } else {
      document.body.classList.remove('auth-required');
    }
  }

  function setMode(nextSignUp) {
    signUpMode = nextSignUp;
    document.getElementById('auth-modal-title').textContent = signUpMode ? 'Create your Autolysis account' : 'Sign in to Autolysis';
    document.getElementById('auth-submit-btn').textContent = signUpMode ? 'Create account' : 'Sign in';
    document.getElementById('auth-mode-btn').textContent = signUpMode ? 'Already have an account? Sign in' : 'Create an account';
    document.getElementById('auth-reset-btn').classList.toggle('hidden', signUpMode);
    message('');
  }

  async function submit(event) {
    event.preventDefault();
    if (!auth) {
      message('Authentication is not configured yet. Add the Firebase web configuration.', true);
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
        await credential.user.sendEmailVerification();
        message('Account created. Verify your email, then sign in again.');
        await auth.signOut();
        return;
      }
      await auth.signInWithEmailAndPassword(email, password);
      if (config.requireAuth && config.requireVerifiedEmail !== false && !auth.currentUser.emailVerified) {
        await auth.currentUser.sendEmailVerification();
        await auth.signOut();
        throw new Error('Please verify your email address before signing in. A new verification email was sent.');
      }
      modal(false);
    } catch (error) {
      message(error.message || 'Authentication failed. Please try again.', true);
    } finally {
      button.disabled = false;
    }
  }

  async function requestPasswordReset() {
    if (!auth) return message('Authentication is not configured yet.', true);
    const email = document.getElementById('auth-email').value.trim();
    if (!email) return message('Enter your email address first.', true);
    try {
      await auth.sendPasswordResetEmail(email);
      message('Password reset email sent. Check your inbox.');
    } catch (error) {
      message(error.message || 'Unable to send reset email.', true);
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
    document.getElementById('auth-user-btn')?.addEventListener('click', async () => { if (auth) await auth.signOut(); });
    document.getElementById('auth-close-btn')?.addEventListener('click', () => modal(false));
    document.getElementById('auth-mode-btn')?.addEventListener('click', () => setMode(!signUpMode));
    document.getElementById('auth-reset-btn')?.addEventListener('click', requestPasswordReset);
    document.getElementById('auth-form')?.addEventListener('submit', submit);
    document.getElementById('auth-modal-overlay')?.addEventListener('click', event => {
      if (event.target.id === 'auth-modal-overlay') modal(false);
    });
    updateControls();
    if (config.requireAuth && !user) {
      setTimeout(() => modal(true), 250);
    }
  });

  window.AuthModule = {
    authenticatedFetch,
    getUser: () => user,
    ready,
    open: () => modal(true),
  };
})();
