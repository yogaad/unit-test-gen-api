"""Tests for unit-test-gen-api. Run: pip install pytest httpx && pytest.

/generate is tested with a mocked llm_chat and with no API key (clean 503).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.pop("LLM_API_KEY", None)

from fastapi.testclient import TestClient

import app as app_module
from app import app

client = TestClient(app)


def test_root_and_health():
    assert client.get("/").json()["service"] == "unit-test-gen-api"
    assert client.get("/health").json()["status"] == "ok"


def test_generate_without_key_is_503():
    r = client.post("/generate", json={"code": "def add(a,b): return a+b", "language": "python"})
    assert r.status_code == 503
    assert "LLM_API_KEY" in r.json()["error"]


def test_generate_with_mocked_llm(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    fake = (
        '{"tests": "def test_add(): assert add(1, 2) == 3", '
        '"framework": "pytest", "notes": ["happy path only"]}'
    )
    monkeypatch.setattr(app_module, "llm_chat", lambda system, user: (fake, None))
    body = client.post(
        "/generate", json={"code": "def add(a,b): return a+b", "language": "python"}
    ).json()
    assert "test_add" in body["tests"]
    assert body["framework"] == "pytest"
    assert body["notes"] == ["happy path only"]
    assert body["truncated"] is False


def test_generate_validation_error_shape():
    r = client.post("/generate", json={"code": "", "language": "python"})
    assert r.status_code == 422
    assert "error" in r.json()
