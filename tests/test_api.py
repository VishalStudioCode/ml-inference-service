"""
Spec for the POST /generate endpoint. Starts RED.

Uses the `client` fixture from conftest.py, which runs the app's lifespan — so
these also depend on TextGenerator.load() working.
"""

from __future__ import annotations


def test_generate_endpoint_happy_path(client):
    resp = client.post("/generate", json={"prompt": "The sky is", "max_new_tokens": 8})
    assert resp.status_code == 200
    body = resp.json()
    assert "text" in body
    assert isinstance(body["text"], str)
    assert len(body["text"]) > 0


def test_generate_endpoint_uses_default_max_new_tokens(client):
    # max_new_tokens omitted -> still succeeds using config.DEFAULT_MAX_NEW_TOKENS
    resp = client.post("/generate", json={"prompt": "A short story:"})
    assert resp.status_code == 200


def test_generate_endpoint_rejects_missing_prompt(client):
    # Pydantic gives this for free: a missing required field -> 422
    resp = client.post("/generate", json={"max_new_tokens": 8})
    assert resp.status_code == 422


def test_generate_endpoint_rejects_non_json_body(client):
    resp = client.post("/generate", content="not json")
    assert resp.status_code == 422
