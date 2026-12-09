import base64
import json

import httpx

import server


class TestTextTurnAndSessionReset:
    def test_text_turn_happy_and_multi_turn_session(self, client, mock_pipeline):
        r1 = client.post("/api/text-turn", json={
            "text": "Hi, I need automation for my clinic",
            "session_id": "txt-1",
        })
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["transcript"] == "Hi, I need automation for my clinic"
        assert b1["reply_text"] == mock_pipeline["llm"]
        assert b1["fallback"] is False
        assert b1["session_id"] == "txt-1"
        assert b1["audio_b64"] == base64.b64encode(b"fake-reply-wav").decode()

        r2 = client.post("/api/text-turn", json={
            "text": "My name is Priya",
            "session_id": "txt-1",
        })
        assert r2.status_code == 200
        roles = [m["role"] for m in mock_pipeline["llm_calls"][1]]
        assert roles == ["system", "user", "assistant", "user"]

    def test_text_turn_capture_lead_and_persists(self, client, mock_pipeline):
        mock_pipeline["llm"] = json.dumps({
            "tool": "capture_lead",
            "args": {"name": "Rahul", "phone": "+91 98765 43210", "interest": "website"},
        })
        r = client.post("/api/text-turn", json={
            "text": "I am Rahul, phone 98765 43210, need a website",
            "session_id": "txt-lead",
        })
        assert r.status_code == 200
        body = r.json()
        assert body["tool"]["name"] == "capture_lead"
        assert body["tool"]["ok"] is True
        leads = client.get("/api/leads").json()["leads"]
        assert len(leads) == 1
        assert leads[0]["phone"] == "9876543210"

    def test_text_turn_book_appointment_and_past_rejected(self, client, mock_pipeline):
        mock_pipeline["llm"] = json.dumps({
            "tool": "book_appointment",
            "args": {"name": "Ananya", "phone": "9876543210",
                     "when": "2020-01-01T10:00:00", "topic": "CRM"},
        })
        r_bad = client.post("/api/text-turn", json={
            "text": "Book for 9876543210 on 2020-01-01",
            "session_id": "txt-appt",
        })
        assert r_bad.status_code == 200
        assert r_bad.json()["tool"]["ok"] is False
        assert client.get("/api/appointments").json()["count"] == 0

        mock_pipeline["llm"] = json.dumps({
            "tool": "book_appointment",
            "args": {"name": "Ananya", "phone": "9876543210",
                     "when": "Tomorrow 11:00 AM", "topic": "CRM"},
        })
        r_ok = client.post("/api/text-turn", json={
            "text": "Okay book tomorrow 11am, number 9876543210",
            "session_id": "txt-appt",
        })
        assert r_ok.status_code == 200
        assert r_ok.json()["tool"]["ok"] is True
        assert client.get("/api/appointments").json()["count"] == 1

    def test_text_turn_handoff_and_session_reset(self, client, mock_pipeline):
        mock_pipeline["llm"] = json.dumps({
            "tool": "handoff_to_owner",
            "args": {"reason": "caller requested human"},
        })
        r = client.post("/api/text-turn", json={
            "text": "Let me speak to the owner",
            "session_id": "txt-reset",
        })
        assert r.status_code == 200
        assert r.json()["tool"]["name"] == "handoff_to_owner"
        assert r.json()["tool"]["ok"] is True
        assert len(server.get_session_messages("txt-reset")) == 2

        res = client.post("/api/session/reset", json={"session_id": "txt-reset"})
        assert res.status_code == 200
        assert res.json()["cleared"] is True
        assert server.get_session_messages("txt-reset") == []

    def test_text_turn_validation_and_llm_fallback(self, client, mock_pipeline):
        r_empty = client.post("/api/text-turn", json={"text": "   "})
        assert r_empty.status_code == 400
        assert r_empty.json()["error"]["code"] == "empty_text"

        r_bad = client.post("/api/text-turn")
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["code"] == "invalid_payload"

        mock_pipeline["llm_exc"] = httpx.ConnectError(
            "refused", request=httpx.Request("POST", "http://x"))
        r_fb = client.post("/api/text-turn", json={"text": "Hello?"})
        assert r_fb.status_code == 200
        assert r_fb.json()["fallback"] is True
        assert "call you back" in r_fb.json()["reply_text"]


class TestUIAndHealthRoutes:
    def test_widget_and_dashboard_routes_render(self, client):
        rw = client.get("/")
        assert rw.status_code == 200
        assert "Talk to Maya" in rw.text
        assert "/api/turn" in rw.text
        assert "/api/text-turn" in rw.text
        assert "/dashboard" in rw.text

        rd = client.get("/dashboard")
        assert rd.status_code == 200
        assert "Receptionist Command" in rd.text
        assert "/api/leads" in rd.text
        assert "/api/appointments" in rd.text
        assert "/api/metrics" in rd.text
        assert "/api/turns" in rd.text
        assert "/api/dograh/workflow" in rd.text

    def test_health_includes_pipeline_and_business_config(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert "llm_reachable" in data
        assert data["business_config"]["name"] == "Pixalified"
        assert isinstance(data["business_config"]["services"], list)

    def test_turns_and_dograh_endpoints(self, client, mock_pipeline):
        client.post("/api/text-turn", json={"text": "Hello Maya"})
        turns_res = client.get("/api/turns").json()
        assert turns_res["ok"] is True
        assert turns_res["count"] == 1
        assert turns_res["turns"][0]["transcript"] == "Hello Maya"

        dg_status = client.get("/api/dograh/status").json()
        assert dg_status["ok"] is True
        assert isinstance(dg_status["sdk_installed"], bool)

        dg_wf = client.get("/api/dograh/workflow").json()
        assert dg_wf["ok"] is True
        types = {n["type"] for n in dg_wf["workflow"]["nodes"]}
        assert {"globalNode", "startCall", "agentNode", "webhook", "endCall"}.issubset(types)

        dg_sync = client.post("/api/dograh/sync", json={"api_key": "invalid-test-key"})
        assert dg_sync.status_code == 400
        assert dg_sync.json()["error"]["code"] == "dograh_sync_failed"

    def test_speaches_compat_and_dograh_webhook(self, client, monkeypatch):
        import numpy as np

        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        ids = {m["id"] for m in r_models.json()["data"]}
        assert {"whisper-1", "tts-1"}.issubset(ids)

        monkeypatch.setattr(
            server,
            "_synthesize_pcm_array",
            lambda text, target_rate=24000: (np.zeros(480, dtype=np.int16), target_rate or 24000),
        )
        r_pcm = client.post("/v1/audio/speech", json={"input": "Hello", "response_format": "pcm"})
        assert r_pcm.status_code == 200
        assert len(r_pcm.content) == 960

        r_wav = client.post("/v1/audio/speech", json={"input": "Hello", "response_format": "wav"})
        assert r_wav.status_code == 200
        assert r_wav.content[:4] == b"RIFF"

        class _Seg:
            start = 0.0
            end = 0.5
            text = "Hi Maya"

        class _Info:
            language = "en"
            duration = 0.5

        class _FakeWhisper:
            def transcribe(self, path, **kwargs):
                return [_Seg()], _Info()

        monkeypatch.setattr(server, "get_whisper", lambda: _FakeWhisper())
        r_stt = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("audio.wav", r_wav.content, "audio/wav")},
            data={"model": "whisper-1", "language": "en"},
        )
        assert r_stt.status_code == 200
        assert r_stt.json()["text"] == "Hi Maya"

        r_hook = client.post(
            "/api/dograh/webhook",
            json={"call_id": "42", "first_name": "Rohan", "duration": "12", "call_disposition": "completed"},
        )
        assert r_hook.status_code == 200
        assert r_hook.json() == {"ok": True, "call_id": "42"}
        turns = client.get("/api/turns").json()["turns"]
        assert any(t.get("source") == "dograh_ari_webhook" for t in turns)
