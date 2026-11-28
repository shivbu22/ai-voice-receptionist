import json
import subprocess
import threading

import httpx
import pytest

import server
from conftest import post_turn


# ---------------------------------------------------------------------------
# Business config + prompt building
# ---------------------------------------------------------------------------

class TestPromptBuilding:
    def test_default_prompt_is_pixalified(self):
        prompt = server.build_system_prompt()
        assert "Pixalified" in prompt
        assert "websites" in prompt
        assert "Never invent prices" in prompt
        assert "under 35 words" in prompt

    def test_custom_business_flows_into_prompt(self):
        biz = {
            "name": "Sharma Dental Clinic",
            "tagline": "gentle dental care",
            "services": ["root canal", "braces"],
            "hours": "Mon-Sat 10am-8pm",
            "language": "en",
            "owner_phone": "9876543210",
        }
        prompt = server.build_system_prompt(biz)
        assert "Sharma Dental Clinic" in prompt
        assert "root canal" in prompt and "braces" in prompt
        assert "Mon-Sat 10am-8pm" in prompt
        assert "9876543210" in prompt
        assert "Pixalified" not in prompt

    def test_optional_fields_omitted_when_empty(self):
        biz = {"name": "Solo Gym", "tagline": "", "services": ["training"],
               "hours": "", "language": "en", "owner_phone": ""}
        prompt = server.build_system_prompt(biz)
        assert "Opening hours" not in prompt

    def test_load_config_from_file(self, tmp_path):
        cfg = tmp_path / "biz.json"
        cfg.write_text(json.dumps({"name": "Test Salon", "services": ["haircut"]}))
        loaded = server.load_business_config(str(cfg))
        assert loaded["name"] == "Test Salon"
        assert loaded["services"] == ["haircut"]
        # unspecified keys fall back to defaults
        assert loaded["language"] == "en"

    def test_load_config_missing_file_uses_defaults(self, tmp_path):
        loaded = server.load_business_config(str(tmp_path / "nope.json"))
        assert loaded["name"] == server.DEFAULT_BUSINESS["name"]

    def test_load_config_malformed_uses_defaults(self, tmp_path):
        cfg = tmp_path / "bad.json"
        cfg.write_text("{not json")
        loaded = server.load_business_config(str(cfg))
        assert loaded["name"] == server.DEFAULT_BUSINESS["name"]

    def test_repo_business_json_matches_defaults(self):
        loaded = server.load_business_config()
        assert loaded["name"] == "Pixalified"


# ---------------------------------------------------------------------------
# Phone normalisation
# ---------------------------------------------------------------------------

class TestNormalizePhone:
    @pytest.mark.parametrize("raw,expected", [
        ("9876543210", "9876543210"),
        ("+919876543210", "9876543210"),
        ("+91 98765 43210", "9876543210"),
        ("91 98765 43210", "9876543210"),
        ("09876543210", "9876543210"),
        ("+91-98765-43210", "9876543210"),
        (9876543210, "9876543210"),
    ])
    def test_valid_numbers(self, raw, expected):
        assert server.normalize_phone(raw) == expected

    @pytest.mark.parametrize("raw", [
        "12345", "", None, "abcdefghij", "+1 555 123 4567",
        "987654321", "98765432109", "+44 20 7946 0958",
    ])
    def test_invalid_numbers(self, raw):
        assert server.normalize_phone(raw) is None


# ---------------------------------------------------------------------------
# Tool validation
# ---------------------------------------------------------------------------

class TestRunTool:
    def test_capture_lead_valid_normalises_phone(self):
        result = server.run_tool(
            "capture_lead",
            {"name": "Asha", "phone": "+91 98765 43210", "interest": "website"},
            "hello",
        )
        assert result["ok"] is True
        rows = server.read_json_list(server.LEADS_FILE)
        assert len(rows) == 1
        assert rows[0]["phone"] == "9876543210"
        assert rows[0]["name"] == "Asha"

    def test_capture_lead_missing_name_rejected(self):
        result = server.run_tool(
            "capture_lead", {"name": "", "phone": "9876543210"}, "hi")
        assert result["ok"] is False
        assert result["error"] == "missing_name"
        assert "name" in result["say"].lower()
        assert server.read_json_list(server.LEADS_FILE) == []

    def test_capture_lead_missing_phone_rejected(self):
        result = server.run_tool("capture_lead", {"name": "Asha"}, "hi")
        assert result["ok"] is False
        assert result["error"] == "invalid_phone"
        assert server.read_json_list(server.LEADS_FILE) == []

    def test_capture_lead_invalid_phone_rejected(self):
        result = server.run_tool(
            "capture_lead", {"name": "Asha", "phone": "12345"}, "hi")
        assert result["ok"] is False
        assert result["error"] == "invalid_phone"
        assert server.read_json_list(server.LEADS_FILE) == []

    def test_book_appointment_valid(self):
        result = server.run_tool(
            "book_appointment",
            {"name": "Ravi", "phone": "09876543210", "when": "tomorrow 5pm",
             "topic": "pricing"},
            "book me",
        )
        assert result["ok"] is True
        rows = server.read_json_list(server.APPTS_FILE)
        assert len(rows) == 1 and rows[0]["phone"] == "9876543210"

    def test_book_appointment_invalid_phone_rejected(self):
        result = server.run_tool(
            "book_appointment", {"name": "Ravi", "phone": "999"}, "book me")
        assert result["ok"] is False
        assert server.read_json_list(server.APPTS_FILE) == []

    def test_capture_lead_ungrounded_phone_rejected(self):
        # The model invents a valid-looking number the caller never said:
        # with conversation context supplied, it must NOT be saved.
        result = server.run_tool(
            "capture_lead",
            {"name": "Asha", "phone": "1234567890", "interest": "website"},
            "hello", context_text="Hi, I need a website for my shop")
        assert result["ok"] is False
        assert result["error"] == "phone_not_in_conversation"
        assert server.read_json_list(server.LEADS_FILE) == []

    def test_capture_lead_grounded_spaced_digits_accepted(self):
        result = server.run_tool(
            "capture_lead",
            {"name": "Asha", "phone": "9876543210", "interest": "website"},
            "hello", context_text="My number is 9 8 7 6 5 4 3 2 1 0")
        assert result["ok"] is True
        assert len(server.read_json_list(server.LEADS_FILE)) == 1

    def test_capture_lead_grounded_number_words_accepted(self):
        result = server.run_tool(
            "capture_lead",
            {"name": "Asha", "phone": "9876543210", "interest": "website"},
            "hello",
            context_text="nine eight seven six five four three two one zero")
        assert result["ok"] is True
        assert len(server.read_json_list(server.LEADS_FILE)) == 1

    def test_book_appointment_past_date_rejected(self):
        result = server.run_tool(
            "book_appointment",
            {"name": "Ravi", "phone": "9876543210",
             "when": "2023-10-05T17:00:00", "topic": "haircut"},
            "book me", context_text="My number is 98765 43210")
        assert result["ok"] is False
        assert result["error"] == "appointment_in_past"
        assert server.read_json_list(server.APPTS_FILE) == []

    def test_handoff_needs_no_validation(self):
        result = server.run_tool("handoff_to_owner", {"reason": "angry"}, "human please")
        assert result["ok"] is True

    def test_unknown_tool_ok_false(self):
        result = server.run_tool("delete_everything", {}, "hi")
        assert result["ok"] is False


# ---------------------------------------------------------------------------
# Session memory
# ---------------------------------------------------------------------------

class TestSessions:
    def test_store_and_recall(self):
        server.store_session_turn("s1", "hi", "hello", now=1000.0)
        msgs = server.get_session_messages("s1", now=1001.0)
        assert msgs == [{"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello"}]

    def test_unknown_session_is_empty(self):
        assert server.get_session_messages("nope") == []
        assert server.get_session_messages(None) == []
        assert server.get_session_messages("") == []

    def test_cap_at_six_turns(self):
        for i in range(9):
            server.store_session_turn("s1", f"u{i}", f"a{i}", now=1000.0 + i)
        msgs = server.get_session_messages("s1", now=1010.0)
        assert len(msgs) == 12  # 6 turns x (user+assistant)
        assert msgs[0]["content"] == "u3"  # oldest kept is turn 3
        assert msgs[-1]["content"] == "a8"

    def test_ttl_expiry(self):
        server.store_session_turn("s1", "hi", "hello", now=1000.0)
        later = 1000.0 + server.SESSION_TTL_SECONDS + 1
        assert server.get_session_messages("s1", now=later) == []

    def test_ttl_boundary_still_alive(self):
        server.store_session_turn("s1", "hi", "hello", now=1000.0)
        just_in_time = 1000.0 + server.SESSION_TTL_SECONDS - 1
        assert len(server.get_session_messages("s1", now=just_in_time)) == 2

    def test_sessions_are_independent(self):
        server.store_session_turn("a", "ua", "aa", now=1000.0)
        server.store_session_turn("b", "ub", "ab", now=1000.0)
        assert server.get_session_messages("a", now=1001.0)[0]["content"] == "ua"
        assert server.get_session_messages("b", now=1001.0)[0]["content"] == "ub"


# ---------------------------------------------------------------------------
# Atomic append_json
# ---------------------------------------------------------------------------

class TestAppendJson:
    def test_append_creates_and_extends(self, tmp_path):
        path = str(tmp_path / "rows.json")
        server.append_json(path, {"n": 1})
        server.append_json(path, {"n": 2})
        assert server.read_json_list(path) == [{"n": 1}, {"n": 2}]

    def test_append_recovers_from_corrupt_file(self, tmp_path):
        path = tmp_path / "rows.json"
        path.write_text("not json at all")
        server.append_json(str(path), {"n": 1})
        assert server.read_json_list(str(path)) == [{"n": 1}]

    def test_no_temp_files_left_behind(self, tmp_path):
        path = str(tmp_path / "rows.json")
        server.append_json(path, {"n": 1})
        leftovers = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
        assert leftovers == []

    def test_concurrent_appends_all_land(self, tmp_path):
        path = str(tmp_path / "rows.json")

        def worker(i):
            server.append_json(path, {"n": i})

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(25)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        rows = server.read_json_list(path)
        assert sorted(r["n"] for r in rows) == list(range(25))


# ---------------------------------------------------------------------------
# API: /api/turn with mocked STT/LLM/TTS
# ---------------------------------------------------------------------------

class TestTurnAPI:
    def test_happy_turn(self, client, mock_pipeline):
        r = post_turn(client)
        assert r.status_code == 200
        body = r.json()
        assert body["transcript"] == "I need a website for my shop"
        assert body["reply_text"] == mock_pipeline["llm"]
        assert body["tool"] is None
        assert body["fallback"] is False
        assert body["audio_b64"]
        assert body["latency_ms"]["total"] >= 0
        # v1 response keys still present
        for key in ("transcript", "reply_text", "tool", "audio_b64", "latency_ms"):
            assert key in body

    def test_tool_call_turn(self, client, mock_pipeline):
        mock_pipeline["transcript"] = (
            "I need a website for my shop. My number is 98765 43210.")
        mock_pipeline["llm"] = json.dumps({
            "tool": "capture_lead",
            "args": {"name": "Asha", "phone": "+91 98765 43210",
                     "interest": "a website"},
        })
        r = post_turn(client)
        assert r.status_code == 200
        body = r.json()
        assert body["tool"]["name"] == "capture_lead"
        assert body["tool"]["ok"] is True
        rows = server.read_json_list(server.LEADS_FILE)
        assert len(rows) == 1 and rows[0]["phone"] == "9876543210"

    def test_tool_call_invented_phone_rejected(self, client, mock_pipeline):
        # Default mock transcript never states a number; the mock LLM
        # invents one anyway (the real 1.5B failure mode). The guardrail
        # must reject it and save nothing.
        mock_pipeline["llm"] = json.dumps({
            "tool": "capture_lead",
            "args": {"name": "Asha", "phone": "1234567890",
                     "interest": "website"},
        })
        r = post_turn(client)
        body = r.json()
        assert r.status_code == 200
        assert body["tool"]["name"] == "capture_lead"
        assert body["tool"]["ok"] is False
        assert server.read_json_list(server.LEADS_FILE) == []

    def test_tool_call_invalid_phone_reasks(self, client, mock_pipeline):
        mock_pipeline["llm"] = json.dumps({
            "tool": "capture_lead",
            "args": {"name": "Asha", "phone": "123", "interest": "website"},
        })
        r = post_turn(client)
        body = r.json()
        assert r.status_code == 200
        assert body["tool"]["ok"] is False
        assert server.read_json_list(server.LEADS_FILE) == []

    def test_empty_audio_400(self, client, mock_pipeline):
        r = post_turn(client, data=b"")
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "empty_audio"

    def test_oversize_audio_413(self, client, mock_pipeline):
        big = b"x" * (server.MAX_AUDIO_BYTES + 1)
        r = post_turn(client, data=big)
        assert r.status_code == 413
        assert r.json()["error"]["code"] == "audio_too_large"

    def test_garbage_audio_422(self, client, mock_pipeline):
        mock_pipeline["convert_exc"] = subprocess.CalledProcessError(1, "ffmpeg")
        r = post_turn(client, data=b"this is not audio")
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "unconvertible_audio"

    def test_llm_down_fallback_still_speaks(self, client, mock_pipeline):
        mock_pipeline["llm_exc"] = httpx.ConnectError("refused", request=httpx.Request("POST", "http://x"))
        r = post_turn(client)
        assert r.status_code == 200
        body = r.json()
        assert body["fallback"] is True
        assert body["audio_b64"]  # TTS still produced audio
        assert mock_pipeline["synthesized"] == [body["reply_text"]]
        assert "call you back" in body["reply_text"]

    def test_llm_timeout_also_falls_back(self, client, mock_pipeline):
        mock_pipeline["llm_exc"] = httpx.ReadTimeout("slow", request=httpx.Request("POST", "http://x"))
        r = post_turn(client)
        assert r.status_code == 200
        assert r.json()["fallback"] is True

    def test_malformed_llm_json_is_plain_reply(self, client, mock_pipeline):
        mock_pipeline["llm"] = "{tool: capture_lead, args broken"
        r = post_turn(client)
        assert r.status_code == 200
        body = r.json()
        assert body["tool"] is None
        assert body["reply_text"] == "{tool: capture_lead, args broken"

    def test_unknown_tool_via_llm(self, client, mock_pipeline):
        mock_pipeline["llm"] = json.dumps({"tool": "fly_to_moon", "args": {}})
        r = post_turn(client)
        assert r.status_code == 200
        body = r.json()
        assert body["tool"]["name"] == "fly_to_moon"
        assert body["tool"]["ok"] is False

    def test_empty_transcript_reasks_without_llm(self, client, mock_pipeline):
        mock_pipeline["transcript"] = ""
        r = post_turn(client)
        assert r.status_code == 200
        body = r.json()
        assert body["reply_text"] == server.REASK_TEXT
        assert mock_pipeline["llm_calls"] == []  # LLM never troubled

    def test_session_history_reaches_llm(self, client, mock_pipeline):
        post_turn(client, session_id="sess-1")
        mock_pipeline["transcript"] = "a salon"
        post_turn(client, session_id="sess-1")
        second_call = mock_pipeline["llm_calls"][1]
        roles = [m["role"] for m in second_call]
        assert roles == ["system", "user", "assistant", "user"]
        assert second_call[1]["content"] == "I need a website for my shop"

    def test_no_session_means_no_history(self, client, mock_pipeline):
        post_turn(client)
        post_turn(client)
        second_call = mock_pipeline["llm_calls"][1]
        assert [m["role"] for m in second_call] == ["system", "user"]

    def test_errors_are_structured_json(self, client, mock_pipeline):
        r = post_turn(client, data=b"")
        body = r.json()
        assert set(body.keys()) == {"error"}
        assert set(body["error"].keys()) == {"code", "message"}

    def test_missing_audio_field_structured_400(self, client, mock_pipeline):
        # No audio file part at all: must be the app's structured error
        # (400 / missing_audio), not FastAPI's default 422 body.
        r = client.post("/api/turn", data={})
        assert r.status_code == 400
        body = r.json()
        assert set(body.keys()) == {"error"}
        assert body["error"]["code"] == "missing_audio"
        assert body["error"]["message"]


# ---------------------------------------------------------------------------
# Owner endpoints + health
# ---------------------------------------------------------------------------

class TestOwnerEndpoints:
    def test_health(self, client):
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True
        assert body["business"] == "Pixalified"

    def test_leads_empty_then_populated(self, client, mock_pipeline):
        assert client.get("/api/leads").json()["count"] == 0
        mock_pipeline["transcript"] = "My number is 98765 43210."
        mock_pipeline["llm"] = json.dumps({
            "tool": "capture_lead",
            "args": {"name": "Asha", "phone": "9876543210", "interest": "CRM"},
        })
        post_turn(client)
        body = client.get("/api/leads").json()
        assert body["count"] == 1
        assert body["leads"][0]["name"] == "Asha"

    def test_appointments_endpoint(self, client, mock_pipeline):
        mock_pipeline["transcript"] = "Book me in. My number is 98765 43210."
        mock_pipeline["llm"] = json.dumps({
            "tool": "book_appointment",
            "args": {"name": "Ravi", "phone": "9876543210",
                     "when": "Monday 10am", "topic": "website"},
        })
        post_turn(client)
        body = client.get("/api/appointments").json()
        assert body["count"] == 1
        assert body["appointments"][0]["when"] == "Monday 10am"

    def test_metrics_counts_turns_tools_fallbacks(self, client, mock_pipeline):
        mock_pipeline["transcript"] = "Hi, my number is 98765 43210."
        post_turn(client)  # plain turn
        mock_pipeline["llm"] = json.dumps({
            "tool": "capture_lead",
            "args": {"name": "Asha", "phone": "9876543210", "interest": "x"},
        })
        post_turn(client)  # tool turn
        mock_pipeline["llm_exc"] = httpx.ConnectError(
            "down", request=httpx.Request("POST", "http://x"))
        post_turn(client)  # fallback turn

        body = client.get("/api/metrics").json()
        assert body["turns"] == 3
        assert body["tools"] == {"capture_lead": 1}
        assert body["fallbacks"] == 1
        assert body["avg_total_latency_ms"] >= 0

    def test_metrics_starts_at_zero(self, client):
        body = client.get("/api/metrics").json()
        assert body["turns"] == 0
        assert body["tools"] == {}
        assert body["fallbacks"] == 0
        assert body["avg_total_latency_ms"] == 0
