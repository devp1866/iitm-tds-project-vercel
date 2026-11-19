from app import app


def test_protected_api_requires_authentication(monkeypatch):
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    response = app.test_client().get("/status/missing-job")
    assert response.status_code == 401
