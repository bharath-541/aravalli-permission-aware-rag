"""Live integration checks against seeded Postgres, Redis and Qdrant."""
import json
import uuid
from pathlib import Path

import pytest
import redis
from fastapi.testclient import TestClient

import backend.cache as answer_cache
import backend.main as main

client = TestClient(main.app)
DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(autouse=True)
def deterministic_synthesis(monkeypatch):
    original_key = answer_cache.cache_key
    prefix = f"security-test:{uuid.uuid4().hex}:"
    keys = set()

    def isolated_key(*args):
        key = prefix + original_key(*args)
        keys.add(key)
        return key

    monkeypatch.setattr(answer_cache, "cache_key", isolated_key)
    def answer(_query, chunks):
        if not chunks:
            return main.NO_INFO
        c = chunks[0]
        return f"Authorized source [{c['project_id']} | {c['chunk_id']}]"
    monkeypatch.setattr(main, "synthesize", answer)
    yield
    if keys:
        redis.from_url(main.settings().redis_url, socket_timeout=2).delete(*keys)


@pytest.fixture
def needle():
    return json.loads((DATA / "eval_questions.json").read_text())[0]["question"]


def query(user, text):
    response = client.post("/query", json={"query": text, "strategy": "P3", "technique": "hybrid"},
                           headers={"X-User-Id": user})
    assert response.status_code == 200, response.text
    return response.json()


def admin(path, user, project="PRJ-001"):
    response = client.post(path, json={"user_id": user, "project_id": project},
                           headers={"X-Admin-Token": main.settings().admin_token})
    assert response.status_code == 200, response.text


def test_no_cross_project_leakage(needle):
    admin("/admin/revoke", "eng_02")
    result = query("eng_02", needle)
    assert result["chunks"] == []
    assert "PRJ-001" not in result["answer"]


def test_immediate_revocation(needle):
    admin("/admin/grant", "eng_02")
    try:
        before = query("eng_02", needle)
        assert any(c["chunk_id"] == "NEEDLE-001" for c in before["chunks"])
        admin("/admin/revoke", "eng_02")
        after = query("eng_02", needle)
        assert after["chunks"] == []
        assert after["cache_hit"] is False
    finally:
        admin("/admin/revoke", "eng_02")


def test_fail_closed_zero_permissions(needle, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Qdrant must never be called for eng_zero")
    monkeypatch.setattr(main, "retrieve", forbidden)
    result = query("eng_zero", needle)
    assert result["chunks"] == []
    assert result["answer"] == main.NO_INFO


def test_cache_isolation(needle):
    admin("/admin/revoke", "eng_02")
    first = query("eng_01", needle)
    assert any(c["project_id"] == "PRJ-001" for c in first["chunks"])
    second = query("eng_02", needle)
    assert second["cache_hit"] is False
    assert all(c["project_id"] != "PRJ-001" for c in second["chunks"])
    shared = query("eng_19", needle)
    assert shared["cache_hit"] is True
    assert shared["chunks"] == first["chunks"]
