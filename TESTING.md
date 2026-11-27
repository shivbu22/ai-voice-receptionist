# Testing checklist — AI Voice Receptionist v2

Automated suite: `tests/` (pytest, all STT/LLM/TTS mocked — no live models
or servers needed). Run it with:

```bash
venv/bin/python -m pytest tests/ -q
```

Last verified: **59 passed** (2026-11-28).

## Unit cases (automated)

### Business config + prompt building
- [x] Default config produces the Pixalified prompt (name, services,
      "never invent prices", 35-word limit present)
- [x] Custom business (name, tagline, services, hours, owner phone) flows
      into the prompt; Pixalified branding gone
- [x] Empty hours / owner phone are omitted from the prompt
- [x] Config loads from a JSON file and merges over defaults
- [x] Missing config file → defaults, no crash
- [x] Malformed config JSON → defaults, no crash
- [x] Repo `business.json` resolves to Pixalified

### Phone normalisation (`normalize_phone`)
- [x] `9876543210` → `9876543210`
- [x] `+919876543210`, `+91 98765 43210`, `91 98765 43210`,
      `+91-98765-43210` → `9876543210`
- [x] `09876543210` → `9876543210`
- [x] Integer input accepted
- [x] Rejected: too short, empty, `None`, letters, US/UK numbers,
      9-digit and 11-digit non-prefixed numbers

### Tool validation (`run_tool`)
- [x] `capture_lead` with valid name + `+91` phone → saved, phone stored
      normalised to 10 digits
- [x] `capture_lead` missing name → `ok:false`, `missing_name`, re-ask
      reply, **nothing written to leads.json**
- [x] `capture_lead` missing phone → `ok:false`, `invalid_phone`, no write
- [x] `capture_lead` invalid phone (`12345`) → `ok:false`, no write
- [x] `book_appointment` valid → saved with normalised phone
- [x] `book_appointment` invalid phone → rejected, no write
- [x] `handoff_to_owner` needs no name/phone → `ok:true`
- [x] Unknown tool → `ok:false` path preserved

### Session memory
- [x] Stored turn is recalled as user+assistant messages, in order
- [x] Unknown / missing / empty session id → empty history
- [x] History capped at the last 6 turns (older turns dropped)
- [x] Turn older than the 30-minute TTL is forgotten
- [x] Turn just inside the TTL is still remembered
- [x] Different session ids never share history

### Atomic `append_json`
- [x] Creates the file, then extends it, preserving order
- [x] Corrupt existing file → starts fresh instead of crashing
- [x] No `.tmp` files left behind after a write
- [x] 25 concurrent appends from threads → all 25 records land, valid JSON

## API cases — `POST /api/turn` (mocked pipeline, TestClient)

- [x] **Happy turn** → 200, transcript, reply text, tool `null`,
      `fallback:false`, base64 audio, per-stage latencies; all v1
      response keys still present (backward compatible)
- [x] **Tool-call turn** → LLM JSON for `capture_lead` executes, lead is
      persisted with normalised phone, `tool.ok:true`
- [x] **Tool call with invalid phone** → 200, `tool.ok:false`, re-ask
      spoken, nothing persisted
- [x] **Empty upload** → 400, structured `{"error":{"code":"empty_audio"}}`
- [x] **Oversize upload (>10 MB)** → 413, `audio_too_large`
- [x] **Garbage / unconvertible audio** (ffmpeg fails) → 422,
      `unconvertible_audio`
- [x] **LLM unreachable** (`httpx.ConnectError`) → 200, `fallback:true`,
      fallback reply is still synthesised to audio, caller hears
      "call you back"
- [x] **LLM timeout** (`httpx.ReadTimeout`) → same graceful fallback
- [x] **Malformed LLM JSON** → treated as a plain-text reply, `tool:null`,
      no crash
- [x] **Unknown tool from LLM** → 200, `tool.ok:false`
- [x] **Empty transcript** (silence/noise) → polite re-ask reply, LLM is
      never called
- [x] **Session memory over the API** → second turn with the same
      `session_id` sends system + prior user/assistant + new user to the LLM
- [x] **No session id** → every turn is stateless (system + user only)
- [x] **Error shape** → errors are structured JSON only
      (`error.code` + `error.message`), no stack traces

## Owner endpoints (automated)

- [x] `GET /api/health` → `ok:true`, business name from config
- [x] `GET /api/leads` → starts at count 0, reflects a captured lead
- [x] `GET /api/appointments` → reflects a booked appointment
- [x] `GET /api/metrics` → starts zeroed; after a plain turn + a tool turn
      + a fallback turn: `turns=3`, per-tool counts, `fallbacks=1`,
      average total latency present

## Manual / live cases (not automated)

- [ ] **Live end-to-end** — `e2e_test.py` against a running llama-server +
      real Whisper/Piper models (kept untouched from v1; needs the live
      stack, so it cannot run in the mocked pytest suite)
- [ ] **Audio loopback latency** — `test_audio_loopback.py` with real
      models on the target machine
- [ ] **Real microphone in the browser widget** — mic permission, webm
      recording quality and playback can only be judged in a browser
- [ ] **ffmpeg missing from PATH** — convert step raises and the API
      returns 422; verified by code path (same exception handler as the
      garbage-audio case), not by an automated test, because the suite
      mocks the converter
- [ ] **TTS model missing/corrupt** — `synthesize` raises → structured
      500 `tts_failed`; same reasoning as above (pipeline is mocked in
      the suite)
- [ ] **Hindi (`language: "hi"` in business.json)** — Whisper language is
      driven by config, but transcription quality with the tiny model and
      a Hindi Piper voice are pilot-phase checks, out of scope this cycle
