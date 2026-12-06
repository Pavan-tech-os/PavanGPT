"""Gemini provider tests. Google's API is replaced by a fake HTTP transport (no real key or network)."""
import json
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

KEY = "test-secret-key-123"


def sid():
    return uuid.uuid4().hex


def sse_body(*texts, finish="STOP"):
    events = [{"candidates": [{"content": {"parts": [{"text": t}]}}]} for t in texts]
    events[-1]["candidates"][0]["finishReason"] = finish
    events[-1]["usageMetadata"] = {"candidatesTokenCount": len(texts)}
    return "".join(f"data: {json.dumps(e)}\r\n\r\n" for e in events).encode()


def make_client(handler, key=KEY, **kw):
    settings = Settings(provider="gemini", gemini_api_key=key, rate_limit_per_minute=1000, **kw)
    app = create_app(settings)
    app.state.model_service.transport = httpx.MockTransport(handler)
    return TestClient(app)


def test_streaming_chat_history_system_prompt_and_key_header():
    seen = {}

    def handler(request):
        seen["body"], seen["headers"], seen["url"] = json.loads(request.content), request.headers, str(request.url)
        return httpx.Response(200, content=sse_body("Hello", " there!"))

    with make_client(handler) as c:
        r = c.post("/api/chat", json={"session_id": sid(), "message": "Hi", "top_k": 0,
                                      "history": [{"role": "user", "content": "earlier"},
                                                  {"role": "assistant", "content": "answer"}]})
        events = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]
        assert "".join(e["token"] for e in events if "token" in e) == "Hello there!"
        assert events[-1]["done"] and events[-1]["finish_reason"] == "stop"

    roles = [m["role"] for m in seen["body"]["contents"]]
    assert roles == ["user", "model", "user"]                      # assistant turns become "model"
    assert seen["body"]["contents"][-1]["parts"][0]["text"] == "Hi"
    assert "PavanGPT" in seen["body"]["systemInstruction"]["parts"][0]["text"]
    assert "topK" not in seen["body"]["generationConfig"]          # top_k=0 (off) must not be sent
    assert seen["headers"]["x-goog-api-key"] == KEY
    assert KEY not in seen["url"]                                   # key travels in a header, not the URL


def test_non_streaming_chat_and_generate():
    with make_client(lambda req: httpx.Response(200, content=sse_body("Hi!"))) as c:
        r = c.post("/api/chat", json={"session_id": sid(), "message": "Hello", "stream": False})
        assert r.status_code == 200 and r.json()["reply"] == "Hi!"
        r = c.post("/api/generate", json={"prompt": "Say hi"})
        assert r.status_code == 200 and r.json()["text"] == "Hi!"


def test_max_tokens_finish_reason_mapped_to_length():
    with make_client(lambda req: httpx.Response(200, content=sse_body("cut", finish="MAX_TOKENS"))) as c:
        r = c.post("/api/chat", json={"session_id": sid(), "message": "Hi", "stream": False})
        assert r.json()["finish_reason"] == "length"


def test_session_memory_and_regenerate_use_gemini():
    with make_client(lambda req: httpx.Response(200, content=sse_body("Answer"))) as c:
        s = sid()
        c.post("/api/chat", json={"session_id": s, "message": "Q1", "stream": False})
        c.post("/api/chat", json={"session_id": s, "regenerate": True, "stream": False})
        assert c.app.state.sessions.get(s) == [("user", "Q1"), ("assistant", "Answer")]


@pytest.mark.parametrize("status,text", [(429, "quota"), (403, "key"), (404, "model")])
def test_upstream_errors_become_clean_messages(status, text):
    secret_body = f"internal details {KEY}"
    with make_client(lambda req: httpx.Response(status, text=secret_body)) as c:
        r = c.post("/api/chat", json={"session_id": sid(), "message": "Hi", "stream": False})
        assert r.status_code == 503 and text in r.json()["detail"].lower()
        assert KEY not in r.text and "internal details" not in r.text
        r = c.post("/api/chat", json={"session_id": sid(), "message": "Hi"})  # streaming variant
        assert text in r.text.lower() and KEY not in r.text


def test_network_failure_is_handled():
    def boom(request):
        raise httpx.ConnectError("down")

    with make_client(boom) as c:
        r = c.post("/api/chat", json={"session_id": sid(), "message": "Hi", "stream": False})
        assert r.status_code == 503 and "Could not reach" in r.json()["detail"]


def test_missing_key_reports_clearly_and_info_hides_key():
    with make_client(lambda req: httpx.Response(200), key=None) as c:
        assert c.get("/api/health").json()["model_loaded"] is False
        r = c.post("/api/chat", json={"session_id": sid(), "message": "Hi"})
        assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]
    with make_client(lambda req: httpx.Response(200)) as c:
        info = c.get("/api/model-info").json()
        assert info["provider"] == "gemini" and info["loaded"] is True
        assert KEY not in json.dumps(info) and KEY not in c.get("/api/settings").text


def test_invalid_provider_rejected():
    with pytest.raises(ValueError):
        create_app(Settings(provider="nope"))
