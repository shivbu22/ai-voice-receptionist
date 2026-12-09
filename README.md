<div align="center">

# AI Voice Receptionist — Maya

**A zero-cloud, broadcast-grade AI voice receptionist powered by local `faster-whisper`, Ollama / `llama.cpp`, Piper TTS, a Studio Desk command dashboard, Dograh multi-agent workflows, and $0 open-source Asterisk ARI + SIP telephony.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#quickstart)
[![Tests](https://img.shields.io/badge/tests-74%20passing-10b981)](#verification--testing)
[![Zero Cloud APIs](https://img.shields.io/badge/cloud%20APIs-0%20required-f59e0b)](#zero-cloud-voice-pipeline-architecture)
[![Docker](https://img.shields.io/badge/deploy-Docker-2496ED?logo=docker&logoColor=white)](#docker-compose)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<br/>

<img src="docs/agent-hero-mockup.jpg" alt="Maya AI Voice Receptionist — Studio Desk & SIP Mobile Hero Mockup" width="880" />

</div>

---

## Why This Exists

Local businesses miss high-intent calls after hours or during rush periods. **Maya** answers every call locally on your own hardware—transcribing speech, reasoning with structured tool calls, speaking naturally out loud, capturing validated leads, and booking appointments—without sending caller audio to external cloud APIs or paying per-minute fees.

---

## Visual Tour & Interface Gallery

### Receptionist Command Dashboard (`/dashboard`)

Real-time **Studio Desk** broadcast operations console featuring a 40-band acoustic spectrum & latency oscilloscope, embedded Live Quick-Test Deck, conversion KPIs, 3-tab Master Tape Log (`Leads`, `Appointments`, `Turn Telemetry`), Caller Dossier inspector, and live Dograh workflow controls.

<div align="center">
  <img src="docs/dashboard.png" alt="Receptionist Command Dashboard (/dashboard)" width="880" />
</div>

---

### Talkback Caller Console (`/`) & Agent Triage

Low-latency push-to-talk browser caller interface (`Space` or click **TALK**) with a 20-segment Web Audio dBFS VU meter, audio replay controls, mic-free text-turn simulator, and validated CRM capture / booking badges.

<table>
  <tr>
    <td width="52%" valign="top">
      <img src="docs/widget.png" alt="Talkback Voice Widget (/)" width="100%" />
      <p align="center"><sub><b>Talkback Widget (<code>/</code>)</b> — Live capture confirmation &amp; turn timings</sub></p>
    </td>
    <td width="48%" valign="top">
      <img src="docs/agent-triage-mockup.jpg" alt="Maya Multi-Agent Triage Mockup" width="100%" />
      <p align="center"><sub><b>Agent Triage</b> — Lead Capture, Booking Slot &amp; SIP / Owner Handoff</sub></p>
    </td>
  </tr>
</table>

---

### Zero-Cloud Voice Pipeline Architecture

<div align="center">
  <img src="docs/agent-pipeline-mockup.jpg" alt="Zero-Cloud Voice Pipeline: SIP Call -> Whisper STT -> Local LLM -> Piper TTS" width="880" />
</div>

`server.py` also exposes OpenAI / **Speaches**-compatible local endpoints (`/v1/models`, `/v1/audio/transcriptions`, `/v1/audio/speech` returning 24 kHz PCM or WAV), allowing both the standalone web desk and **Dograh** pipelines to run 100% locally against Ollama.

```text
  Browser Mic (/api/turn)  ─┐
  Simulated Text (/text)   ─┼─► faster-whisper ──► Local LLM (Ollama / llama.cpp) ──► Piper TTS
  SIP / Asterisk ARI (:5060)┘          │                         │
                                /v1/audio/transcriptions   Tool Validation:
                                                           • capture_lead (grounded 10-digit mobile)
                                                           • book_appointment (rejects past dates)
                                                           • handoff_to_owner
```

---

### Dograh Visual Workflow Studio Integration

`dograh_bridge.py` compiles your `business.json` persona into a typed `dograh_sdk.Workflow` (`GlobalNode -> StartCall -> Lead Capture / Appointment Booking / Owner Handoff -> EndCall`) and pushes post-call telemetry back to `/api/dograh/webhook`.

<div align="center">
  <img src="docs/dograh-studio.png" alt="Dograh Visual Workflow Canvas for Pixalified — Maya Voice Receptionist" width="880" />
</div>

---

## Core Capabilities

- **Zero-Cloud Voice Loop** — `faster-whisper` (int8 CPU) → `Ollama` / `llama.cpp` → `Piper` (`en_US-amy-medium`), keeping latency predictable and bills at **$0**.
- **Speaches-Compatible Local API** — Drop-in `/v1/audio/transcriptions` and `/v1/audio/speech` endpoints so external voice orchestrators (including **Dograh**) use your local Whisper & Piper weights directly.
- **Anti-Hallucination Phone & Date Guards** — Extracts/normalizes Indian mobile numbers (`+91` / spoken digit words), verifies numbers are grounded in the caller's actual utterance before saving, and rejects past appointment dates.
- **Crash-Safe Storage & Multi-Turn Sessions** — Atomic JSON persistence (`leads.json`, `appointments.json`, `metrics.json`) with per-session context windows and CSV/JSON exports from `/dashboard`.
- **Optional Free SIP Softphone & Wi-Fi Mobile Calling** — Sanitized Asterisk 23 ARI (`chan_websocket` + `PJSIP`) + Dograh Docker templates in [`integrations/dograh-asterisk/`](integrations/dograh-asterisk/) for calling via **MicroSIP** (Windows) or **Linphone** (Android/iOS over Wi-Fi).

---

## Quickstart

### 1. Local Python + Ollama / llama.cpp

```bash
git clone https://github.com/shivbu22/ai-voice-receptionist.git
cd ai-voice-receptionist

pip install -r requirements.txt
python setup_models.py            # downloads whisper-tiny + Piper voice (~140 MB)

# Point at Ollama (or llama-server on :11435)
export LLM_API_URL=http://127.0.0.1:11434/v1
export LLM_MODEL=llama3.2:1b
python server.py
```

Open:
- **Talkback Caller UI:** `http://127.0.0.1:8765/`
- **Receptionist Command Dashboard:** `http://127.0.0.1:8765/dashboard`

### Docker Compose

```bash
docker compose up --build
# With Ollama running on the Docker host:
LLM_API_URL=http://host.docker.internal:11434/v1 LLM_MODEL=llama3.2:1b docker compose up --build
```

---

## Optional: Dograh + $0 Asterisk ARI Telephony

To answer/place free SIP calls from **MicroSIP** (PC) or **Linphone** (smartphone over Wi-Fi) through Dograh:

1. Start Dograh (`http://127.0.0.1:8000` API / `http://127.0.0.1:3010` UI).
2. Set `DOGRAH_API_KEY` (or `DOGRAH_EMAIL` + `DOGRAH_PASSWORD`) and sync your workflow from `/dashboard` or `POST /api/dograh/sync`.
3. Copy [`integrations/dograh-asterisk/`](integrations/dograh-asterisk/) templates into your Dograh folder, replace the `CHANGE_ME_*`, `YOUR_LAN_IP`, and `YOUR_STASIS_APP_NAME` placeholders, and start the Asterisk 23 container.
4. Connect Dograh's **Speaches** provider connections to:
   - **LLM:** `http://host.docker.internal:11434/v1`
   - **STT & TTS:** `http://host.docker.internal:8765/v1`

---

## Verification & Testing

```bash
python -m pytest tests/ -q        # 74 unit & API tests (audio/LLM mocked via tests/conftest.py)
python test_audio_loopback.py     # end-to-end Piper TTS -> faster-whisper STT loopback check
```

| Check | Result | Notes |
|---|---|---|
| `pytest tests/ -q` | **74 passing** | Covers `/api/turn`, `/api/text-turn`, `/v1/audio/*`, `/api/dograh/*`, UI routes, & validation guards (mocked pipeline) |
| `test_audio_loopback.py` | **Pass** | Verifies real Piper synthesis and faster-whisper transcription locally |

---

## Project Structure

```text
.
├── server.py                         FastAPI server: /api/*, /v1/audio/*, /api/dograh/*
├── widget.html                       Talkback caller UI (/)
├── web/dashboard.html                Receptionist Command broadcast dashboard (/dashboard)
├── dograh_bridge.py                  Dograh SDK workflow generator, prober & sync helper
├── dograh_workflow.json              Exported Dograh ReactFlow workflow definition
├── setup_models.py                   First-run faster-whisper & Piper model downloader
├── business.json                     Per-business name, hours, services & owner phone config
├── integrations/dograh-asterisk/     Sanitized Asterisk 23 ARI + PJSIP + Compose templates
├── docs/                             Live UI screenshots & Studio Desk agent mockups
└── tests/                            pytest suite (74 tests)
```

---

## License

[MIT](LICENSE)
