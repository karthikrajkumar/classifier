from __future__ import annotations


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["status"] == "ok"


def test_classify_journey_implement(client):
    r = client.post(
        "/api/v1/classify-intent",
        json={"text": "implement our journey now", "current_mode": "ask"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "agent"
    assert body["nudge_to"] == "agent"
    assert body["zone"] == "confident_agent"


def test_classify_journey_question(client):
    r = client.post(
        "/api/v1/classify-intent",
        json={"text": "what is a journey in canvas", "current_mode": "ask"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "ask"
    assert body["nudge_to"] is None


def test_legacy_path(client):
    r = client.post(
        "/classify-intent",
        json={"text": "build the journey we created in chat", "current_mode": "ask"},
    )
    assert r.status_code == 200
    assert r.json()["nudge_to"] == "agent"
