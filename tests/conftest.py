import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import server  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    """Isolate every test: fresh storage files, sessions and metrics."""
    monkeypatch.setattr(server, "LEADS_FILE", str(tmp_path / "leads.json"))
    monkeypatch.setattr(server, "APPTS_FILE", str(tmp_path / "appointments.json"))
    monkeypatch.setattr(server, "METRICS_FILE", str(tmp_path / "metrics.json"))
    server.clear_sessions()
    server.reset_metrics()
    yield
    server.clear_sessions()
    server.reset_metrics()


@pytest.fixture()
def client():
    return TestClient(server.app)


@pytest.fixture()
def mock_pipeline(monkeypatch):
    """Mock the whole audio/LLM pipeline; returns a control dict.

    Override entries in the dict (transcript, llm) or set `llm_exc` /
    `convert_exc` to simulate failures.
    """
    state = {
        "transcript": "I need a website for my shop",
        "llm": "Sure! I can help with that. What kind of shop is it?",
        "llm_exc": None,
        "convert_exc": None,
        "llm_calls": [],
        "synthesized": [],
    }

    def fake_convert(raw):
        if state["convert_exc"] is not None:
            raise state["convert_exc"]
        return b"fake-wav"

    def fake_transcribe(wav):
        return state["transcript"]

    def fake_llm(messages, max_tokens=80):
        state["llm_calls"].append(messages)
        if state["llm_exc"] is not None:
            raise state["llm_exc"]
        return state["llm"]

    def fake_synthesize(text):
        state["synthesized"].append(text)
        return b"fake-reply-wav"

    monkeypatch.setattr(server, "convert_to_wav16k", fake_convert)
    monkeypatch.setattr(server, "transcribe", fake_transcribe)
    monkeypatch.setattr(server, "llm_reply", fake_llm)
    monkeypatch.setattr(server, "synthesize", fake_synthesize)
    return state


def post_turn(client, data=b"fake-audio", session_id=None, filename="caller.webm"):
    form = {}
    if session_id is not None:
        form["session_id"] = session_id
    return client.post(
        "/api/turn",
        files={"audio": (filename, data, "audio/webm")},
        data=form,
    )
