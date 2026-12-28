"""Tests for deterministic zero-LLM-token recipe export (.py, .ipynb, .sql)."""

import ast
import json
import sys
import types
import pytest

from app import app
from models import db
from services.recipe_export import generate_recipe


def _adversarial_context() -> dict:
    return {
        "filename": "sales'); import os; os.system('echo PWNED') #.csv",
        "numeric_aggregates": {
            "rev'); import sys; #": {"mean": 100.0},
            'col"with"quotes\nline2': {"mean": 50.0},
            "राजस्व_मूल्य": {"mean": 200.0},
            "الإيرادات": {"mean": 300.0},
        },
        "cat_aggregates": {
            "plan`tier'name": {"mode": "Pro", "top_values": {"Pro": 10}},
        },
        "outliers": {
            "rev'); import sys; #": {"lower_bound": 0.0, "upper_bound": 500.0},
        },
        "anomaly_summary": {"contamination_used": 0.05},
        "clustering": {"k": 3},
        "cleaning_report": {
            "recipe": {
                "drop_high_null_cols": True,
                "null_threshold": 0.85,
                "trim_whitespace": True,
                "impute_numeric_median": True,
                "dedupe_rows": True,
            }
        },
    }


def test_python_recipe_compiles_with_adversarial_names():
    content, mimetype, ext = generate_recipe(_adversarial_context(), "py")
    assert ext == "py"
    assert "python" in mimetype
    ast.parse(content)
    compile(content, "recipe.py", "exec")
    # Ensure injection payload exists ONLY inside a Python string literal, never executable
    tree = ast.parse(content)
    imports = [
        node.names[0].name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
    ]
    assert "os" not in imports
    assert "sys" not in imports


def test_notebook_recipe_valid_nbformat_v4():
    content, mimetype, ext = generate_recipe(_adversarial_context(), "ipynb")
    assert ext == "ipynb"
    assert "ipynb" in mimetype
    nb = json.loads(content)
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    combined_code = "\n".join("".join(c["source"]) for c in code_cells)
    ast.parse(combined_code)
    for cell in code_cells:
        assert "execution_count" in cell
        assert "outputs" in cell
        assert isinstance(cell["source"], list)


def test_sql_recipe_escapes_identifiers_and_strings():
    content, mimetype, ext = generate_recipe(_adversarial_context(), "sql")
    assert ext == "sql"
    assert "sql" in mimetype
    # Double quotes inside identifier must be doubled
    assert '"col""with""quotes line2"' in content
    # Single quote inside filename literal must be doubled
    assert "''" in content
    assert "read_csv_auto(" in content
    # Invalid format rejected
    with pytest.raises(ValueError, match="Unsupported recipe format"):
        generate_recipe({}, "sh")


def test_export_recipe_endpoint_auth_and_headers(monkeypatch):
    monkeypatch.setenv("REQUIRE_AUTH", "true")
    monkeypatch.setattr(db, "_get_transient_redis", lambda: None)
    monkeypatch.setattr(db, "_get_postgres_pool", lambda: None)
    db._mock_store.clear()

    import services.auth as auth_svc

    auth_svc._TOKEN_CACHE.clear()
    monkeypatch.setattr(auth_svc, "_get_db", lambda: object())

    def fake_verify(token, check_revoked=False):
        if token == "alice-tok":
            return {"uid": "alice", "email": "a@example.com", "email_verified": True}
        if token == "bob-tok":
            return {"uid": "bob", "email": "b@example.com", "email_verified": True}
        raise ValueError("invalid")

    fake_fb = types.SimpleNamespace(verify_id_token=fake_verify)
    monkeypatch.setitem(sys.modules, "firebase_admin", types.SimpleNamespace(auth=fake_fb))
    monkeypatch.setitem(sys.modules, "firebase_admin.auth", fake_fb)

    db.create_job("rec-job-1", "sales.csv", "csv", owner_id="alice")
    db.save_report(
        "rec-job-1",
        {
            "filename": "sales.csv",
            "readme": "# OK",
            "charts": [],
            "context": _adversarial_context(),
            "column_info": {},
            "anomaly_data": {},
        },
        owner_id="alice",
    )
    db.update_job_status("rec-job-1", "done", progress=100, progress_label="Done")

    client = app.test_client()
    assert client.get("/export/recipe/rec-job-1?format=py").status_code == 401
    assert client.get("/export/recipe/rec-job-1?format=py", headers={"Authorization": "Bearer bob-tok"}).status_code == 404
    assert client.get("/export/recipe/rec-job-1?format=bash", headers={"Authorization": "Bearer alice-tok"}).status_code == 400

    for fmt in ("py", "ipynb", "sql"):
        res = client.get(
            f"/export/recipe/rec-job-1?format={fmt}",
            headers={"Authorization": "Bearer alice-tok"},
        )
        assert res.status_code == 200
        assert res.headers.get("Cache-Control") == "no-store"
        assert f'_recipe.{fmt}"' in (res.headers.get("Content-Disposition") or "")
