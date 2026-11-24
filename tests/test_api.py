import json

import pytest
from fastapi.testclient import TestClient

from ess_assistant.api.main import create_app


@pytest.fixture
def client(pipeline, settings):
    with TestClient(create_app(pipeline=pipeline, settings=settings)) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] > 0
    assert body["retrieval_mode"] == "hybrid"


def test_query_returns_answer_and_sources(client):
    r = client.post("/query", json={"question": "What is the notice period for grade G5?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"]
    assert body["sources"][0]["rank"] == 1
    assert any(s["source"] == "exit_and_resignation.md" for s in body["sources"])


def test_query_validation(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "valid question", "top_k": 50}).status_code == 422


def test_stream_emits_sources_tokens_done(client):
    with client.stream("POST", "/query/stream", json={"question": "When is salary paid?"}) as r:
        raw = "".join(r.iter_text())
    events = [blk.split("\n")[0].removeprefix("event: ") for blk in raw.strip().split("\n\n")]
    assert events[0] == "sources"
    assert "token" in events
    assert events[-1] == "done"
    first = json.loads(raw.split("\n\n")[0].split("data: ", 1)[1])
    assert first["sources"]


def test_ingest_requires_key_when_configured(pipeline, settings):
    settings.api_key = "secret"
    with TestClient(create_app(pipeline=pipeline, settings=settings)) as c:
        assert c.post("/ingest").status_code == 401
        r = c.post("/ingest", headers={"X-API-Key": "secret"})
        assert r.status_code == 200
        assert r.json()["documents"] == 6
