import base64

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def keystrokes(n=60):
    return [{"keyCode": 65 + (i % 26), "keyDown": i * 0.15, "keyUp": i * 0.15 + 0.09} for i in range(n)]


def hdr(sid):
    return {"X-Session-ID": sid}


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["components"]["gemini"] is False
    assert body["components"]["facial_model"] is False


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "NeuroAlign" in r.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200


def test_chat_full_pipeline(client):
    r = client.post("/api/chat", headers=hdr("sessionAAAA1"),
                    json={"message": "ugh this stupid error keeps breaking my build",
                          "keystroke_events": keystrokes(), "facial_frames": []})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["response"]
    assert d["session_id"] == "sessionAAAA1"
    assert d["signals"]["text"]["emotion"] == "frustration"
    assert d["signals"]["keystroke"]["n_keystrokes"] == 60
    assert d["signals"]["facial"]["camera_active"] is False
    assert d["emotional_state"]["zone"] in {"negative_high", "negative_low", "neutral",
                                            "positive_high", "positive_low"}
    assert set(d["adaptation"]) >= {"zone", "temperature", "memory_depth", "system_prompt_tone"}


def test_chat_with_frames_when_facial_disabled(client):
    frame = "data:image/jpeg;base64," + base64.b64encode(b"notajpeg").decode()
    r = client.post("/api/chat", json={"message": "hello there", "facial_frames": [frame]})
    assert r.status_code == 200
    f = r.json()["signals"]["facial"]
    assert f["camera_active"] is True and f["available"] is False


@pytest.mark.parametrize("payload", [
    {"message": ""},
    {"message": "   "},
    {"message": "x" * 10_000},
    {"message": "hi", "facial_frames": ["a"] * 50},
    {"message": "hi", "keystroke_events": [{"keyCode": "abc", "keyDown": 0}]},
    {},
])
def test_chat_validation(client, payload):
    assert client.post("/api/chat", json=payload).status_code == 422


def test_sessions_are_isolated(client):
    for _ in range(4):
        client.post("/api/chat", headers=hdr("sessionSAD0001"),
                    json={"message": "I feel so sad and hopeless and tired today"})
    sad = client.get("/api/status", headers=hdr("sessionSAD0001")).json()
    other = client.get("/api/status", headers=hdr("sessionNEW0001")).json()
    assert sad["emotional_state"]["valence"] < 0
    assert other["emotional_state"]["valence"] == 0
    assert other["fusion_history"] == []


def test_history_is_per_session_and_reset(client):
    from sessions import session_store
    client.post("/api/chat", headers=hdr("sessionHIST001"), json={"message": "first message"})
    assert len(session_store.get("sessionHIST001").history) == 2
    r = client.post("/api/reset", headers=hdr("sessionHIST001"))
    assert r.json() == {"status": "reset"}
    assert session_store.get("sessionHIST001").history == []
    st = client.get("/api/status", headers=hdr("sessionHIST001")).json()
    assert st["fusion_history"] == []


def test_telemetry(client):
    r = client.post("/api/telemetry/keystrokes", json={"events": keystrokes(30), "session_id": "trackerSess01"})
    assert r.status_code == 200
    assert r.json()["accepted"] == 30
    r = client.post("/api/telemetry/keystrokes", json={"events": []})
    assert r.json()["accepted"] == 0


def test_invalid_session_id_falls_back_to_default(client):
    r = client.post("/api/chat", headers=hdr("../../etc/passwd"), json={"message": "hi"})
    assert r.status_code == 200
    assert r.json()["session_id"] == "default"
