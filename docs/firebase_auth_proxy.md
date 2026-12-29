# Custom-Domain Firebase Auth Redirect Proxy (`/__/auth/*`)

Autolysis uses Firebase **`signInWithRedirect`** (not `signInWithPopup`) so authentication stays compatible with future Cross-Origin-Opener-Policy (`COOP`) headers required by multi-threaded WebAssembly.

On modern browsers that partition third-party storage (Chrome, Safari, Firefox), calling `signInWithRedirect` between different origins (for example `https://autolysis.onrender.com` and `https://<project>.firebaseapp.com`) can cause `getRedirectResult()` to return `null` after returning from Google.

**Fix when attaching a custom domain:** Reverse-proxy `/__/auth/*` from your custom domain to `https://<FIREBASE_WEB_PROJECT_ID>.firebaseapp.com/__/auth/*`, and set `FIREBASE_WEB_AUTH_DOMAIN=<your-custom-domain>`.

> **Current status:** Autolysis does not yet have a custom domain attached (`autolysis.onrender.com`). Live verification of `/__/auth/*` is deferred until a domain is purchased and connected.

---

## 1. Option A — Caddy (Recommended for OCI / Docker Compose)

```caddyfile
analytics.example.com {
    handle /__/auth/* {
        reverse_proxy https://<PROJECT_ID>.firebaseapp.com {
            header_up Host <PROJECT_ID>.firebaseapp.com
        }
    }
    handle {
        reverse_proxy web:5000
    }
}
```

## 2. Option B — Nginx

```nginx
location /__/auth/ {
    proxy_pass https://<PROJECT_ID>.firebaseapp.com/__/auth/;
    proxy_set_header Host <PROJECT_ID>.firebaseapp.com;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_ssl_server_name on;
}
```

## 3. Option C — Cloudflare Worker / Render Rewrite Rule

- On Cloudflare (if proxying your custom domain): route `https://<custom-domain>/__/auth/*` to `https://<PROJECT_ID>.firebaseapp.com/__/auth/*`, preserving query strings, cookies, and method.
- On Render (custom domain dashboard): add a **Rewrite** rule:
  - Source: `/__/auth/*`
  - Destination: `https://<PROJECT_ID>.firebaseapp.com/__/auth/*`
  - Action: `Rewrite` (NOT Redirect `301`/`302`)

---

## 4. Required Firebase & Google Cloud Console Updates

1. **Firebase Console → Authentication → Settings → Authorized domains:** add `<your-custom-domain>`.
2. **Google Cloud Console → APIs & Services → Credentials → OAuth 2.0 Web Client:**
   - Add Authorized JavaScript origin: `https://<your-custom-domain>`
   - Add Authorized redirect URI: `https://<your-custom-domain>/__/auth/handler`
3. **App environment variables (env-swap only, zero code edits):**
   - `FIREBASE_WEB_AUTH_DOMAIN=<your-custom-domain>`
   - `SITE_URL=https://<your-custom-domain>`
4. **Verification checklist after cutover:**
   - Open Incognito in Chrome, Safari, and Firefox.
   - Sign in with Google via `signInWithRedirect`.
   - Confirm browser lands back on `https://<your-custom-domain>`, account email appears in navbar, and `GET /api/v1/workspaces` returns `200`.
