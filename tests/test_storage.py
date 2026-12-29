"""Tests for services/storage.py S3 SigV4 adapter, gating, and HIGH-06 parquet persistence."""

from __future__ import annotations

import hashlib
import io
from unittest.mock import MagicMock

import polars as pl
import pytest

from app import app
from models import db
from models.repositories import reset_memory_repositories
from services.storage import EMPTY_SHA256, StorageRepository, _safe_key, sign_s3_request


def test_sigv4_matches_deterministic_official_structure():
    """Verify SigV4 header format, payload hash, signed headers, and determinism."""
    url = "https://exampleaccount.r2.cloudflarestorage.com/autolysis-bucket/reports/job-1.parquet"
    h1 = sign_s3_request(
        method="GET",
        url=url,
        headers={},
        payload_hash=EMPTY_SHA256,
        access_key="AKIAIOSFODNN7EXAMPLE",
        secret_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        region="auto",
        amz_date="20261229T120000Z",
    )
    h2 = sign_s3_request(
        method="GET",
        url=url,
        headers={},
        payload_hash=EMPTY_SHA256,
        access_key="AKIAIOSFODNN7EXAMPLE",
        secret_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        region="auto",
        amz_date="20261229T120000Z",
    )
    assert h1 == h2
    assert h1["x-amz-date"] == "20261229T120000Z"
    assert h1["x-amz-content-sha256"] == EMPTY_SHA256
    assert h1["Authorization"].startswith(
        "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20261229/auto/s3/aws4_request, "
        "SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature="
    )
    sig = h1["Authorization"].split("Signature=", 1)[1]
    assert len(sig) == 64

    # Official AWS S3 GET Object SigV4 reference vector
    # https://docs.aws.amazon.com/AmazonS3/latest/API/sig-v4-header-based-auth.html
    aws_headers = sign_s3_request(
        method="GET",
        url="https://examplebucket.s3.amazonaws.com/test.txt",
        headers={"Range": "bytes=0-9"},
        payload_hash=EMPTY_SHA256,
        access_key="AKIAIOSFODNN7EXAMPLE",
        secret_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        region="us-east-1",
        service="s3",
        amz_date="20130524T000000Z",
    )
    assert aws_headers["Authorization"] == (
        "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, "
        "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
    )


def test_storage_safe_key_and_flag_gating(monkeypatch, tmp_path):
    assert ".." not in _safe_key("../../etc/passwd")
    assert not _safe_key("/reports//a.parquet").startswith("/")
    monkeypatch.setenv("ENABLE_PERSISTENT_STORAGE", "false")
    monkeypatch.setenv("STORAGE_BUCKET", "my-bucket")
    monkeypatch.setenv("STORAGE_ENDPOINT_URL", "https://acct.r2.cloudflarestorage.com")
    monkeypatch.setenv("STORAGE_LOCAL_DIR", str(tmp_path))
    repo = StorageRepository()
    assert repo.backend_name == "local-disk"
    meta = repo.put_object("reports/local-job.parquet", b"abc")
    assert meta["backend"] == "local-disk"
    assert repo.get_object("reports/local-job.parquet") == b"abc"
    assert repo.delete_object("reports/local-job.parquet") is True


def test_storage_s3_requires_https_and_keys(monkeypatch):
    monkeypatch.setenv("ENABLE_PERSISTENT_STORAGE", "true")
    monkeypatch.setenv("STORAGE_BUCKET", "autolysis")
    monkeypatch.setenv("STORAGE_ENDPOINT_URL", "http://insecure.example.com")
    monkeypatch.setenv("STORAGE_ALLOW_INSECURE_HTTP", "false")
    monkeypatch.setenv("STORAGE_ACCESS_KEY_ID", "ak")
    monkeypatch.setenv("STORAGE_SECRET_ACCESS_KEY", "sk")
    repo = StorageRepository()
    assert repo.backend_name == "s3-compatible"
    with pytest.raises(ValueError, match="HTTPS"):
        repo.put_object("reports/x.parquet", b"123")

    monkeypatch.setenv("STORAGE_ENDPOINT_URL", "https://acct.r2.cloudflarestorage.com")
    monkeypatch.delenv("STORAGE_ACCESS_KEY_ID", raising=False)
    repo_no_key = StorageRepository()
    with pytest.raises(RuntimeError, match="STORAGE_ACCESS_KEY_ID"):
        repo_no_key.get_object("reports/x.parquet")


def test_storage_s3_put_get_delete_mocked(monkeypatch):
    monkeypatch.setenv("ENABLE_PERSISTENT_STORAGE", "true")
    monkeypatch.setenv("STORAGE_BUCKET", "autolysis")
    monkeypatch.setenv("STORAGE_ENDPOINT_URL", "https://acct.r2.cloudflarestorage.com")
    monkeypatch.setenv("STORAGE_REGION", "auto")
    monkeypatch.setenv("STORAGE_ACCESS_KEY_ID", "ak_test")
    monkeypatch.setenv("STORAGE_SECRET_ACCESS_KEY", "sk_test")
    repo = StorageRepository()

    store: dict[str, bytes] = {}

    def fake_request(method, url, headers=None, data=None, timeout=15):
        assert url.startswith("https://acct.r2.cloudflarestorage.com/autolysis/")
        assert headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert timeout == 15
        resp = MagicMock()
        if method == "PUT":
            assert headers["x-amz-content-sha256"] == hashlib.sha256(data).hexdigest()
            store[url] = data
            resp.status_code = 200
        elif method == "GET":
            if url in store:
                resp.status_code = 200
                resp.content = store[url]
            else:
                resp.status_code = 404
        elif method == "DELETE":
            resp.status_code = 204 if store.pop(url, None) is not None else 404
        return resp

    monkeypatch.setattr("services.storage.requests.request", fake_request)
    meta = repo.put_object("reports/job-42.parquet", b"parquet-bytes")
    assert meta == {"key": "reports/job-42.parquet", "bytes": 13, "backend": "s3-compatible"}
    assert repo.get_object("reports/job-42.parquet") == b"parquet-bytes"
    assert repo.delete_object("reports/job-42.parquet") is True
    assert repo.get_object("reports/job-42.parquet") is None


def test_export_cleaned_reads_parquet_object_key(monkeypatch):
    """HIGH-06: /export/cleaned fetches cleaned Parquet from storage_repo via parquet_object_key."""
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    monkeypatch.setenv("REQUIRE_AUTH", "false")
    db._mock_store.clear()
    reset_memory_repositories()

    df = pl.DataFrame({"name": ["=HYPERLINK('http://x')", "Alice"], "amount": [10, 20]})
    buf = io.BytesIO()
    df.write_parquet(buf)
    raw_parquet = buf.getvalue()

    db.create_job("job-s3-1", "orders.csv", "csv")
    db.update_job_status("job-s3-1", "done", progress=100)
    db.save_report(
        "job-s3-1",
        {
            "filename": "orders.csv",
            "readme": "# Report",
            "charts": [],
            "context": {"cleaning_report": {"actions": ["trim"]}},
            "column_info": {},
            "anomaly_data": {},
            "df_parquet": None,
            "parquet_object_key": "reports/job-s3-1.parquet",
            "parquet_bytes": len(raw_parquet),
        },
    )

    monkeypatch.setattr("app.storage_repo.get_object", lambda key: raw_parquet if key == "reports/job-s3-1.parquet" else None)

    client = app.test_client()
    res_meta = client.get("/result/job-s3-1")
    assert res_meta.status_code == 200
    assert res_meta.get_json()["has_cleaned_csv"] is True

    res_csv = client.get("/export/cleaned/job-s3-1")
    assert res_csv.status_code == 200
    text = res_csv.get_data(as_text=True)
    assert "'=HYPERLINK" in text  # formula injection neutralized
    assert "Alice" in text
