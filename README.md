<h1 align="center">AI Voice Receptionist</h1>

<p align="center"><b>A zero-cloud AI voice receptionist powered by local faster-whisper, Ollama / llama.cpp, Piper TTS, a broadcast-grade Studio Desk dashboard, Dograh workflow integration, and optional $0 open-source Asterisk ARI + SIP telephony.</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/tests-74%20passing-brightgreen" alt="74 tests passing">
  <img src="https://img.shields.io/badge/cloud%20APIs-0-blue" alt="Zero cloud APIs">
  <img src="https://img.shields.io/badge/deploy-Docker-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License">
</p>

<p align="center"><img src="docs/dashboard.png" alt="Voice receptionist dashboard" width="720"></p>

## Key Features

- **Zero-cloud pipeline** — `faster-whisper` (STT) → local OpenAI-compatible LLM (`llama.cpp` / `Ollama`) → `Piper` (TTS)
- **Studio Desk Broadcast UI (`/` & `/dashboard`)** — push-to-talk Talkback widget with real-time Web Audio VU meter (`/`), plus a cinematic **Receptionist Command** dashboard (`/dashboard`) with 40-band oscilloscope canvas, KPI rack, Master Tape Log (`Leads`, `Appointments`, `Turn Telemetry`), quick text-turn tester, and Dograh Workflow inspector
- **Dograh Workflow Bridge & Webhook (`dograh_bridge.py`)** — builds and syncs a typed multi-agent flow (`GlobalNode -> StartCall -> Lead Capture / Appointment Booking / Owner Handoff -> EndCall`) via `dograh-sdk` and logs post-call webhook events (`POST /api/dograh/webhook`)
- **OpenAI / Speaches-compatible Local Audio API (`/v1/audio/*`)** — exposes `/v1/models`, `/v1/audio/transcriptions` (Whisper), and `/v1/audio/speech` (24 kHz PCM / WAV via Piper) so Dograh pipelines can use 100% local STT/TTS alongside Ollama
- **Open-Source Asterisk ARI + SIP Templates (`integrations/dograh-asterisk/`)** — ready-to-use `Asterisk 23` + `chan_websocket` + `PJSIP` configs for free PC (`MicroSIP`) and mobile Wi-Fi (`Linphone`) SIP calls into Dograh
- **Validated Lead Capture, Booking & Owner Handoff** — Indian phone normalization (`+91`), past-date rejection, hallucinated-phone grounding guard, and crash-safe JSON persistence

## By the Numbers

| Metric | Value |
|---|---|
| Automated tests | **74 passing** (mocked audio/LLM pipeline) |
| Cloud APIs required | **0** |
| Model download (first run) | ~140 MB (`setup_models.py`) |
| Turn pipeline stages | 3 (`STT` → `LLM` → `TTS`) |

## Quickstart

### 1. Local Python + Ollama / llama.cpp

```bash
pip install -r requirements.txt
python setup_models.py            # downloads whisper-tiny + Piper en_US-amy-medium (~140 MB)

# Point at Ollama or llama-server (default http://127.0.0.1:11435/v1)
export LLM_API_URL=http://127.0.0.1:11434/v1
export LLM_MODEL=llama3.2:1b
python server.py                  # serves widget (/), dashboard (/dashboard), & /v1/audio/* on :8765
```

### 2. Docker Compose

```bash
docker compose up --build
# With Ollama on host:
LLM_API_URL=http://host.docker.internal:11434/v1 LLM_MODEL=llama3.2:1b docker compose up --build
```

### 3. Optional: Dograh + $0 Asterisk ARI SIP Calling

1. Run Dograh (`http://127.0.0.1:8000` API / `http://127.0.0.1:3010` UI).
2. Set `DOGRAH_API_KEY` (or `DOGRAH_EMAIL` + `DOGRAH_PASSWORD`) to sync the blueprint via `/dashboard` or `POST /api/dograh/sync`.
3. To connect Dograh to free SIP calling over Wi-Fi (`MicroSIP` / `Linphone`), copy the sanitized templates from [integrations/dograh-asterisk/](integrations/dograh-asterisk/) into your Dograh directory, replace the `CHANGE_ME_*`, `YOUR_LAN_IP`, and `YOUR_STASIS_APP_NAME` placeholders, and connect Dograh's **Speaches** model providers to `http://host.docker.internal:11434/v1` (LLM) and `http://host.docker.internal:8765/v1` (STT & TTS).

## Testing

```bash
python -m pytest tests/ -q        # 74 unit & API route tests (mocked audio/LLM)
python test_audio_loopback.py     # real Piper TTS -> faster-whisper STT loopback check
```

## Project Structure

```
server.py                         FastAPI voice pipeline, /api/*, /v1/audio/*, /api/dograh/*
dograh_bridge.py                  Dograh SDK workflow generator, prober, and sync helper
dograh_workflow.json              Cached Dograh workflow blueprint
setup_models.py                   First-run Whisper + Piper model downloader
widget.html                       Talkback caller UI (/)
web/dashboard.html                Receptionist Command broadcast console (/dashboard)
integrations/dograh-asterisk/     Sanitized Asterisk 23 ARI + PJSIP templates for Dograh
tests/                            pytest suite (74 tests)
```

## License

MIT — see [LICENSE](LICENSE).
