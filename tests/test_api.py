import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

ORIGIN = "https://pavangpt.example.vercel.app"


def sid():
    return uuid.uuid4().hex  # 32 hex chars, matches the session id pattern


def make_settings(model_dir, **overrides):
    base = dict(model_dir=model_dir, device="cpu", allowed_origins=[ORIGIN],
                default_max_new_tokens=16, rate_limit_per_minute=1000)
    base.update(overrides)
    return Settings(**base)


@pytest.fixture(scope="module")
def client(tiny_model_dir):
    with TestClient(create_app(make_settings(tiny_model_dir))) as c:
        yield c


def parse_sse(text):
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_health_model_info_settings(client):
    assert client.get("/api/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/api/model-info").json()
    assert info["loaded"] and info["parameters"] > 0 and info["architecture"]["layers"] == 2
    assert "path" not in json.dumps(info).lower() and "/tmp" not in json.dumps(info)
    s = client.get("/api/settings").json()
    assert s["limits"]["max_input_chars"] == 2000 and "temperature" in s["defaults"]


def test_chat_non_streaming(client):
    r = client.post("/api/chat", json={"session_id": sid(), "message": "Hi", "stream": False,
                                       "temperature": 0, "max_new_tokens": 12})
    assert r.status_code == 200
    body = r.json()
    assert body["reply"].strip(), "test model should produce text"
    assert isinstance(body["reply"], str) and body["finish_reason"] in ("eos", "stop", "length", "timeout")
    assert body["new_tokens"] <= 12


def test_chat_streaming_sse(client):
    r = client.post("/api/chat", json={"session_id": sid(), "message": "What is a tokenizer?",
                                       "temperature": 0, "max_new_tokens": 20})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert events[-1]["done"] is True
    streamed = "".join(e["token"] for e in events if "token" in e)
    assert streamed == events[-1]["reply"]


def test_session_history_saved_and_isolated(client):
    a, b = sid(), sid()
    store = client.app.state.sessions
    client.post("/api/chat", json={"session_id": a, "message": "Hello from A", "stream": False, "temperature": 0})
    client.post("/api/chat", json={"session_id": b, "message": "Hello from B", "stream": False, "temperature": 0})
    client.post("/api/chat", json={"session_id": a, "message": "Second from A", "stream": False, "temperature": 0})
    hist_a, hist_b = store.get(a), store.get(b)
    assert [t[1] for t in hist_a if t[0] == "user"] == ["Hello from A", "Second from A"]
    assert [t[1] for t in hist_b if t[0] == "user"] == ["Hello from B"]
    assert "B" not in " ".join(t[1] for t in hist_a if t[0] == "user")
    assert store.get(sid()) == []  # an unknown id sees nothing


def test_regenerate_replaces_last_reply(client):
    s = sid()
    client.post("/api/chat", json={"session_id": s, "message": "Hi", "stream": False, "temperature": 0})
    before = client.app.state.sessions.get(s)
    r = client.post("/api/chat", json={"session_id": s, "regenerate": True, "stream": False, "temperature": 0})
    assert r.status_code == 200
    after = client.app.state.sessions.get(s)
    assert len(after) == len(before) == 2 and after[0] == before[0]


def test_regenerate_without_history_is_400(client):
    r = client.post("/api/chat", json={"session_id": sid(), "regenerate": True, "stream": False})
    assert r.status_code == 400


def test_history_in_request_restores_forgotten_session(client):
    s = sid()
    r = client.post("/api/chat", json={"session_id": s, "message": "And then?", "stream": False,
                                       "history": [{"role": "user", "content": "Hi"},
                                                   {"role": "assistant", "content": "Hello!"}]})
    assert r.status_code == 200
    assert len(client.app.state.sessions.get(s)) == 4


def test_delete_session(client):
    s = sid()
    client.post("/api/chat", json={"session_id": s, "message": "Hi", "stream": False})
    assert client.delete(f"/api/sessions/{s}").json() == {"cleared": True}
    assert client.app.state.sessions.get(s) == []
    assert client.delete("/api/sessions/short").status_code == 422


@pytest.mark.parametrize("payload,status", [
    ({"session_id": "short", "message": "Hi"}, 422),
    ({"session_id": "x" * 32 + "!", "message": "Hi"}, 422),
    ({"session_id": "a" * 32, "message": "Hi", "temperature": 5}, 422),
    ({"session_id": "a" * 32, "message": "Hi", "top_k": -1}, 422),
    ({"session_id": "a" * 32, "message": "Hi", "max_new_tokens": 0}, 422),
    ({"session_id": "a" * 32, "message": "   "}, 400),
    ({"session_id": "a" * 32, "message": "x" * 2500}, 413),
])
def test_request_validation(client, payload, status):
    assert client.post("/api/chat", json={**payload, "stream": False}).status_code == status


def test_server_enforces_max_new_tokens_limit(tiny_model_dir):
    s = make_settings(tiny_model_dir, max_new_tokens_limit=5)
    with TestClient(create_app(s)) as c:
        # 1500 passes schema validation (cap 2048); the server-side limit is what clamps it.
        r = c.post("/api/chat", json={"session_id": sid(), "message": "Hi", "stream": False,
                                      "temperature": 0, "max_new_tokens": 1500})
        assert r.status_code == 200 and r.json()["new_tokens"] <= 5


def test_generate_endpoint(client):
    r = client.post("/api/generate", json={"prompt": "User: Hi\nPavanGPT:", "max_new_tokens": 8, "temperature": 0})
    assert r.status_code == 200 and r.json()["new_tokens"] <= 8
    r = client.post("/api/generate", json={"prompt": "User: Hi\nPavanGPT:", "max_new_tokens": 8, "stream": True})
    assert parse_sse(r.text)[-1]["done"] is True
    assert client.post("/api/generate", json={"prompt": ""}).status_code == 422


def test_rate_limit_returns_429(tiny_model_dir):
    with TestClient(create_app(make_settings(tiny_model_dir, rate_limit_per_minute=3))) as c:
        codes = [c.post("/api/chat", json={"session_id": sid(), "message": "Hi", "stream": False,
                                           "max_new_tokens": 2}).status_code for _ in range(5)]
        assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]
        assert c.post("/api/chat", json={"session_id": sid(), "message": "Hi"}).headers.get("retry-after")


def test_missing_weights_handled_gracefully(tmp_path):
    with TestClient(create_app(make_settings(tmp_path / "empty"))) as c:
        assert c.get("/api/health").json() == {"status": "ok", "model_loaded": False}
        info = c.get("/api/model-info").json()
        assert info["loaded"] is False and "scripts/train.py" in info["message"]
        r = c.post("/api/chat", json={"session_id": sid(), "message": "Hi"})
        assert r.status_code == 503 and "train" in r.json()["detail"].lower()
        assert str(tmp_path) not in r.text  # no internal filesystem paths leak


def test_corrupt_checkpoint_does_not_leak_details(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"not a checkpoint")
    (tmp_path / "tokenizer.json").write_text("{}")
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert c.get("/api/health").json()["model_loaded"] is False
        assert str(tmp_path) not in c.get("/api/model-info").text


def test_cors_allows_configured_origin_only(client):
    ok = client.options("/api/chat", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST",
                                              "Access-Control-Request-Headers": "content-type"})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == ORIGIN
    bad = client.options("/api/chat", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_checkpoints_are_not_exposed_over_http(client):
    for path in ("/ai_model/checkpoints/best.pt", "/checkpoints/best.pt", "/best.pt", "/.env"):
        assert client.get(path).status_code == 404


def test_failed_or_empty_reply_still_keeps_user_turn_for_regenerate(tiny_model_dir):
    # max_new_tokens=1 with greedy decoding may yield a blank reply; the user turn must be kept anyway.
    with TestClient(create_app(make_settings(tiny_model_dir))) as c:
        s = sid()
        c.post("/api/chat", json={"session_id": s, "message": "first question", "stream": False, "temperature": 0})
        c.post("/api/chat", json={"session_id": s, "message": "second question", "stream": False,
                                  "temperature": 0, "max_new_tokens": 1})
        users = [t[1] for t in c.app.state.sessions.get(s) if t[0] == "user"]
        assert users == ["first question", "second question"]
        r = c.post("/api/chat", json={"session_id": s, "regenerate": True, "stream": False, "temperature": 0})
        assert r.status_code == 200
        users = [t[1] for t in c.app.state.sessions.get(s) if t[0] == "user"]
        assert users == ["first question", "second question"]  # regenerated the *latest* question
