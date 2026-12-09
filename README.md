<h1 align="center">AI Voice Receptionist</h1>

<p align="center"><b>A zero-cloud AI receptionist that answers calls for local businesses — speech in, speech out, leads captured, appointments booked. No cloud APIs, no API keys, no subscriptions.</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/tests-65%20passing-brightgreen" alt="65 tests passing">
  <img src="https://img.shields.io/badge/cloud%20APIs-0-blue" alt="Zero cloud APIs">
  <img src="https://img.shields.io/badge/deploy-Docker-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License">
</p>

<p align="center"><img src="docs/dashboard.png" alt="Voice receptionist dashboard" width="720"></p>

## Overview

Most small businesses lose every call they can't pick up. This receptionist answers instead: a caller speaks, the agent transcribes, reasons, and replies out loud — then captures the lead and books the appointment, configured per business from a single `business.json`. The whole stack runs on the business's own machine: **faster-whisper** for speech-to-text, a local LLM behind any OpenAI-compatible endpoint (llama.cpp, Ollama), and **Piper** for text-to-speech.

Live-tested end to end on 9 Dec 2026: a spoken caller request was transcribed **word-perfect** by Whisper and answered with generated speech, with the test suite at **65/65 passing**.

## Key Features

- **Zero-cloud pipeline** — faster-whisper → LLM → Piper TTS; nothing leaves the machine, no API keys anywhere
- **Lead capture** — caller name, need and contact are extracted and stored automatically
- **Appointment booking** — validated tool calls write straight into the appointments store
- **Per-business configuration** — name, services, hours and FAQs come from `business.json`; one build serves any business
- **Indian phone normalisation** — tool-call inputs are validated and normalised before anything is stored
- **Failure-proof turns** — the `/api/turn` endpoint degrades gracefully instead of dropping the caller
- **Owner endpoints + metrics** — see leads, appointments and call metrics; crash-safe JSON storage
- **One-command deploy** — `docker compose up --build`, models auto-download on first run (~140 MB)

## By the Numbers

| Metric | Value |
|---|---|
| Automated tests | **65 passing** |
| Cloud APIs required | **0** |
| API keys required | **0** |
| Model download (first run) | ~140 MB, automatic |
| Turn pipeline stages | 3 (STT → LLM → TTS) |
| Live end-to-end test | 2026-12-09 — transcription word-perfect |

## How It Works

```
Caller speech ──► faster-whisper (STT) ──► LLM (any OpenAI-compatible endpoint)
                                                │
                          lead capture ◄── tool calls ──► appointment booking
                                                │
Caller hears reply ◄── Piper (TTS) ◄──── response text
```

Multi-turn sessions keep context across the call. Every tool call is validated before it touches storage, and `leads.json` / `appointments.json` / `metrics.json` are written crash-safely.

## Tech Stack

| Layer | Technology |
|---|---|
| Server | FastAPI, Uvicorn |
| Speech-to-text | faster-whisper |
| LLM | Any OpenAI-compatible endpoint (llama.cpp / Ollama) |
| Text-to-speech | Piper TTS |
| Deploy | Docker, docker-compose |
| Tests | pytest (65) |

## Quickstart

```bash
# Recommended — Docker
docker compose up --build        # models auto-download on first run

# Point it at an LLM (any one of):
#   llama-server on your machine — the default just works
#   Ollama:  LLM_API_URL=http://host.docker.internal:11434/v1 docker compose up
```

```bash
# Local (no Docker)
pip install -r requirements.txt
python server.py                 # browser demo + API on port 8765
python -m pytest tests/ -q       # 65 tests
```

Then open the browser demo, press the mic, and talk to it. See `TESTING.md` for the full error/testing checklist.

## Project Structure

```
server.py            Voice server: /api/turn pipeline, owner endpoints, metrics
business.json        Per-business config (name, services, hours, FAQs)
web/dashboard.html   Owner dashboard (single file, no build step)
docs/dashboard.png   Dashboard screenshot
tests/               pytest suite (65 tests)
Dockerfile           One-command container deploy
docker-compose.yml
```

## Status

Working and live-tested. v2 added per-business configuration, multi-turn sessions, validated tool calls, owner endpoints and crash-safe storage. The LLM runs on the host (llama.cpp/Ollama); everything else ships in the container.

## License

MIT — see [LICENSE](LICENSE).
