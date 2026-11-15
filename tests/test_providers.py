"""The director's provider chain: selection, real request shape, and clean fallback.

A local HTTP stub stands in for the vendor endpoints so the actual payload the code
sends and the actual response it parses are exercised - no network, no key needed.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from flowcut import director as D
from flowcut.config import Settings

CUTS_TEXT = ('{"cuts":[{"start_sentence":1,"end_sentence":2,"role":"hook",'
             '"mood":"hype","why":"stub pick"}]}')


class Stub:
    def __init__(self):
        self.requests: list[dict] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - stdlib name
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                stub.requests.append({"path": self.path,
                                      "headers": {k.lower(): v for k, v in self.headers.items()},
                                      "body": body})
                if self.path.endswith(":generateContent"):
                    payload = {"candidates": [{"content": {"parts": [{"text": CUTS_TEXT}]}}]}
                else:
                    payload = {"choices": [{"message": {"content": CUTS_TEXT}}]}
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):  # keep pytest output clean
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def stub():
    s = Stub()
    yield s
    s.close()


@pytest.fixture()
def no_keys(monkeypatch):
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY",
                "OPENAI_BASE_URL", "GEMINI_BASE_URL", "GROQ_BASE_URL", "LLM_PROVIDER"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def transcript(count=8):
    return {"sentences": [
        {"id": i, "start": i * 4.0, "end": i * 4.0 + 3.5, "text": f"sentence {i}",
         "n_words": 9, "first_word": 0} for i in range(count)],
        "words": [{"word": f"w{i}", "start": i * 0.4, "end": i * 0.4 + 0.3} for i in range(80)]}


def signals(count=32):
    rows = [{"t": t, "excitement": 0.5, "audio": 0.5, "face": 0.2, "talk": 0.4,
             "speech": 0.9, "reaction": 0.2, "laughter": 0.05, "gasp": 0.02,
             "mood_hint": "chill"} for t in range(count)]
    return {"per_second": rows, "windows": [{"start": 4, "end": 12, "peak": 8, "score": 0.8}],
            "summary": {"seconds": count, "talking_pct": 90, "face_pct": 80,
                        "peak_excitement": 0.8}}


def test_chain_order_and_fallback(no_keys):
    assert D.detect_provider(Settings()) == "pollinations"  # keyless last resort
    no_keys.setenv("GROQ_API_KEY", "k")
    assert D.detect_provider(Settings()) == "groq"
    no_keys.setenv("GEMINI_API_KEY", "k")  # gemini outranks groq
    assert D.detect_provider(Settings()) == "gemini"
    no_keys.setenv("LLM_PROVIDER", "offline")
    assert D.detect_provider(Settings()) == "offline"


def test_gemini_request_and_parse(stub, no_keys):
    no_keys.setenv("GEMINI_API_KEY", "gem-key")
    no_keys.setenv("GEMINI_BASE_URL", stub.url)
    settings = Settings(llm_model="gemini-2.5-flash")

    text, label = D._call_gemini("SYSTEM BRIEF", "USER BRIEF", settings)
    assert text == CUTS_TEXT
    assert label == "gemini:gemini-2.5-flash"

    sent = stub.requests[0]
    assert sent["path"] == "/v1beta/models/gemini-2.5-flash:generateContent"
    assert sent["headers"]["x-goog-api-key"] == "gem-key"
    assert sent["body"]["system_instruction"]["parts"][0]["text"] == "SYSTEM BRIEF"
    assert sent["body"]["contents"][0]["parts"][0]["text"] == "USER BRIEF"
    assert sent["body"]["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_selected_end_to_end_through_direct(stub, no_keys, tmp_path):
    no_keys.setenv("GEMINI_API_KEY", "gem-key")
    no_keys.setenv("GEMINI_BASE_URL", stub.url)
    settings = Settings(target_seconds=45, llm_model="gemini-2.5-flash")
    out = tmp_path / "director.json"

    data = D.direct({"path": "clip.mp4", "duration": 32, "width": 1920, "height": 1080},
                    transcript(), signals(), settings, out, tmp_path / "llm_cache")
    assert data["provider"].startswith("gemini")
    assert data["llm_error"] is None
    assert data["raw_cuts"][0]["start_sentence"] == 1
    assert data["raw_cuts"][0]["why"] == "stub pick"


def test_groq_request_and_parse(stub, no_keys):
    no_keys.setenv("GROQ_API_KEY", "groq-key")
    no_keys.setenv("GROQ_BASE_URL", stub.url)
    settings = Settings(llm_model="openai/gpt-oss-120b")

    text, label = D._call_groq("SYSTEM BRIEF", "USER BRIEF", settings)
    assert text == CUTS_TEXT
    assert label == "groq:openai/gpt-oss-120b"

    sent = stub.requests[0]
    assert sent["path"] == "/chat/completions"
    assert sent["headers"]["authorization"] == "Bearer groq-key"
    assert sent["body"]["messages"][0] == {"role": "system", "content": "SYSTEM BRIEF"}
    assert sent["body"]["response_format"] == {"type": "json_object"}


def test_missing_key_falls_back_to_the_offline_editor(no_keys, tmp_path):
    settings = Settings(llm_provider="gemini")  # a provider that needs a key
    data = D.direct({"path": "clip.mp4", "duration": 32, "width": 1920, "height": 1080},
                    transcript(12), signals(48), settings,
                    tmp_path / "director.json", tmp_path / "llm_cache")
    assert data["provider"] == "offline"
    assert "GEMINI_API_KEY" in (data["llm_error"] or "")
    assert data["raw_cuts"], "the heuristic must still produce a cut list"
