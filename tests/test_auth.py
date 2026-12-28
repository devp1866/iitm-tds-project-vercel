import sys
import types
from app import app
import services.auth as auth_svc


def test_protected_api_requires_authentication(monkeypatch):
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    response = app.test_client().get("/status/missing-job")
    assert response.status_code == 401


def test_google_oauth_verified_email_claim_accepted(monkeypatch):
    """Google OAuth ID tokens (email_verified=True) pass REQUIRE_VERIFIED_EMAIL=true."""
    auth_svc._TOKEN_CACHE.clear()
    monkeypatch.setenv("REQUIRE_VERIFIED_EMAIL", "true")
    monkeypatch.setenv("FIREBASE_CHECK_REVOKED", "false")
    monkeypatch.setattr(auth_svc, "_get_db", lambda: object())

    def fake_verify(token, check_revoked=False):
        return {
            "uid": "google-user-1",
            "email": "user@gmail.com",
            "email_verified": token == "google-verified-tok",
            "firebase": {"sign_in_provider": "google.com"},
        }

    fake_fb = types.SimpleNamespace(verify_id_token=fake_verify)
    monkeypatch.setitem(sys.modules, "firebase_admin", types.SimpleNamespace(auth=fake_fb))
    monkeypatch.setitem(sys.modules, "firebase_admin.auth", fake_fb)

    user = auth_svc._verify_token("google-verified-tok")
    assert user is not None
    assert user["uid"] == "google-user-1"
    assert user["email_verified"] is True
    assert auth_svc._verify_token("google-unverified-tok") is None
