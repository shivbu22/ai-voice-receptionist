# Pixalified Voice Receptionist (in-house, zero cost)

Clean-room build. No cloud APIs, no API keys, no Jarvis code anywhere.
Browser demo: press 🎤, speak, Maya transcribes, thinks, and answers out loud.

**v2 (2026-11-28):** configurable per business (`business.json`), multi-turn
sessions, failure-proof `/api/turn`, validated tool calls (Indian phone
normalisation), owner endpoints + metrics, crash-safe storage. See
`TESTING.md` for the full error/testing checklist.

## Run with Docker (recommended)

```bash
# 1. Start the voice server (models auto-download on first run, ~140 MB)
docker compose up --build

# 2. Point it at an LLM — any OpenAI-compatible endpoint:
#    - llama-server on your machine: default just works
#      (http://host.docker.internal:11435/v1)
#    - Ollama:   LLM_API_URL=http://host.docker.internal:11434/v1 docker compose up
#    - Or run the LLM in Docker too (needs a GGUF file):
#      LLM_GGUF_PATH=/path/to/qwen2.5-1.5b-q4_k_m.gguf \
#      LLM_API_URL=http://llm:8080/v1 \
#      docker compose --profile llm up --build
```

Then open http://127.0.0.1:8765/ in a browser, allow the mic, press 🎤.

## Architecture

```
browser mic (webm/opus)
  -> ffmpeg -> 16kHz mono wav
  -> faster-whisper tiny (int8, CPU)          [STT]
  -> qwen2.5:1.5b-instruct Q4_K_M via llama-server, OpenAI-compatible API  [brain]
  -> optional JSON tool call (capture_lead / book_appointment / handoff_to_owner)
  -> Piper en_US-amy-medium                   [TTS]
  -> wav back to browser
```

The brain runs on **llama-server** (`http://127.0.0.1:11435/v1`, OpenAI-compatible),
not Ollama: Ollama's bundled runner delivered 0.1–0.2 tok/s on this 2-vCPU VM
(unusable), while llama-server gives 2–6 tok/s on the identical GGUF weights.
Point `LLM_API_URL` at any OpenAI-compatible endpoint (including Ollama on a
bigger box) to swap it.

## Run locally (without Docker)

Terminal 1 — LLM brain. Install
[llama.cpp](https://github.com/ggml-org/llama.cpp), then start its server
with any small instruct GGUF (qwen2.5-1.5b Q4_K_M works well):

```
llama-server -m /path/to/qwen2.5-1.5b-q4_k_m.gguf -t 2 -c 1024 --port 11435
```

Terminal 2 — voice server (API :8765, widget at http://127.0.0.1:8765/):

```
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python server.py
```

Then open http://127.0.0.1:8765/ in a browser, allow the mic, press 🎤.

Needs ~2.5 GB free RAM (LLM ~1.1 GB + STT/TTS ~0.7 GB). Below ~2 GB free the
OS OOM-kills the servers — that happened once during testing.

## Configure it for any business — `business.json`

The receptionist's identity comes from `business.json`, not from code:

```json
{
  "name": "Pixalified",
  "tagline": "a VelocitiQ Technologies venture",
  "services": ["websites", "automation", "CRM"],
  "hours": "",
  "language": "en",
  "owner_phone": ""
}
```

- `name`, `tagline`, `services`, `hours` and `owner_phone` are built into
  the system prompt (empty fields are simply omitted).
- `language` drives Whisper transcription (e.g. `"en"`, `"hi"`).
- Set the env var `BUSINESS_CONFIG=/path/to/other-business.json` to run a
  different business (clinic, salon, gym…) with zero code changes.
- A missing or malformed config file is not fatal — the Pixalified
  defaults are used.
- The prompt still forbids inventing prices; pricing questions get an
  owner-callback offer.

## API

| Endpoint | What it does |
|---|---|
| `POST /api/turn` | One voice turn: audio in → transcript, reply text, tool result, reply audio (base64), per-stage latencies |
| `GET /api/health` | Liveness + which LLM/business is configured |
| `GET /api/leads` | All captured leads (owner view) |
| `GET /api/appointments` | All booked appointments (owner view) |
| `GET /api/metrics` | Turn count, per-tool call counts, fallback count, average total latency |
| `GET /` | The mic widget |
| `GET /dashboard` | The owner dashboard (see below) |

### Owner dashboard

Open `http://127.0.0.1:8765/dashboard` while the server is running. It is a
single static page (`web/dashboard.html`, no build step) that reads the
owner endpoints above and shows the business name, calls handled, leads
captured, appointments booked and the fallback rate, with pill tabs to
switch between the leads and appointments tables and a circular refresh
button. Empty states are honest — a business with no bookings yet sees
"No appointments yet", not sample data.

![Owner dashboard](docs/dashboard.png)

### Sessions (multi-turn)

Send an optional `session_id` form field with `POST /api/turn`. Turns with
the same id share memory: the last 6 turns (30-minute TTL, in-memory) are
passed to the LLM, so "and what about for a salon?" works. No `session_id`
= stateless, exactly like v1. The response echoes `session_id` back.

### Error behaviour

Errors are structured JSON only — `{"error": {"code": ..., "message": ...}}`,
never a stack trace:

| Case | Result |
|---|---|
| Empty upload | `400 empty_audio` |
| Upload over 10 MB | `413 audio_too_large` |
| Audio ffmpeg can't convert | `422 unconvertible_audio` |
| LLM unreachable / timeout | `200` with `fallback: true` — a graceful spoken fallback reply, still synthesised to audio |
| Nothing heard (empty transcript) | `200` — polite re-ask, LLM not called |
| STT / TTS failure | `500 stt_failed` / `500 tts_failed` |

The v1 response shape is unchanged; v2 only **adds** `fallback` and
`session_id` fields.

### Tool-call validation

`capture_lead` and `book_appointment` are validated before anything is
saved: a name is required and the phone is normalised to an Indian
10-digit number (`+91` / `91` / leading `0` stripped). Missing name or an
invalid phone → nothing is written and the receptionist re-asks for the
missing piece. Unknown tools keep the `ok: false` path.

## Tests

```bash
pip install -r requirements-dev.txt   # pytest
python -m pytest tests/ -q            # 59 tests, all STT/LLM/TTS mocked
```

The pytest suite covers prompt building, phone normalisation, tool
validation, session memory (cap + TTL), atomic storage under concurrency,
and the full API surface including every error case above. `TESTING.md`
is the checklist. `e2e_test.py` and `test_audio_loopback.py` are the live
checks (real models) and are unchanged from v1.

## Files

- `server.py` — FastAPI app (see API table above).
- `business.json` — per-business configuration (see above).
- `widget.html` — mic-button demo page.
- `web/dashboard.html` — owner dashboard page, served at `/dashboard`.
- `docs/dashboard.png` — screenshot of the owner dashboard.
- `tests/` — pytest suite (mocked pipeline, no live models needed).
- `TESTING.md` — error + testing checklist.
- `e2e_test.py` — live end-to-end test (synthesizes a caller with Piper,
  drives `/api/turn`, asserts transcript/reply/tool/audio and the lead JSON).
- `test_audio_loopback.py` — STT/TTS loopback latency check.
- `test_caller.wav` — sample caller audio.
- `models/piper/en_US-amy-medium.onnx` — TTS voice.
- `models/whisper-tiny/` — faster-whisper model files.
- `leads.json` / `appointments.json` — tool output (created on first tool call).
- `metrics.json` — persisted per-turn metrics log.
- `LICENSE` — MIT, © Shivam Yadav.

## Measured latencies (2 vCPU, no GPU)

| Stage | Measurement |
|---|---|
| STT (12.2 s audio) | 1271 ms (RTF ≈ 0.10) |
| LLM (trimmed prompt) | 8579 ms total (prompt 12.5 tok/s, decode ~2–6 tok/s by context length) |
| TTS (~9 s reply) | 2960 ms (RTF ≈ 0.33) |
| **Full turn** | **≈ 13 s** |

A long system prompt tripled LLM time (32 s) — prompt length dominates via
KV-cache size, so the prompt is kept tight.

## Honest tradeoffs

- **Speed**: ~13 s/turn on this VM. Usable for a click-to-demo, not for live
  phone calls. On a 4–8 vCPU box this stack should do ~3–5 s/turn. Streaming
  (tokens → sentence-by-sentence TTS → chunked audio) would cut perceived
  latency a lot — not implemented yet.
- **Brain quality**: 1.5B is the biggest model that fits this VM's RAM
  (3B would not load). It follows the tool JSON protocol and keeps replies
  short, but it is noticeably less sharp than a 7B+ model. It once invented
  a "$500" price with the loose prompt — the shipped prompt forbids inventing
  prices and it obeyed in testing.
- **STT accuracy**: tiny model got "Pixalified" as "Pixalfide" once and nails
  clear speech otherwise, including spoken digit strings → "9876543210".
- **Session memory is in-memory**: restarting the server forgets ongoing
  conversations (leads, appointments and metrics are persisted to JSON).
- **Not yet**: no public URL (runs on localhost only — deployment is a later
  step), no real phone/SIP path, no streaming.
