"""
AI voice receptionist (clean-room build, zero cloud, no external services).

Pipeline per turn:
  browser mic (webm) -> ffmpeg -> wav 16k mono -> faster-whisper (STT)
  -> local LLM (llama-server, OpenAI-compatible) -> optional tool call
  -> Piper (TTS) -> wav back to browser

The business being answered for is configured in business.json
(or the file named by the BUSINESS_CONFIG env var) — name, tagline,
services, hours, language and owner phone all flow into the prompt.

Run:
  1. Start an OpenAI-compatible LLM server (e.g. llama-server from the
     llama.cpp project, or Ollama) and set LLM_API_URL if it is not at
     the default http://127.0.0.1:11435/v1
  2. python server.py   (serves API on :8765 and the widget at /)
"""
import base64
import io
import json
import os

# Sandbox NO_PROXY contains bracketed IPv6 entries that crash httpx's
# proxy-pattern parser. Sanitize before httpx is imported/used.
os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"

import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from datetime import datetime, timezone

import httpx
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

BASE = os.path.dirname(os.path.abspath(__file__))
LLM_API_URL = os.environ.get("LLM_API_URL", "http://127.0.0.1:11435/v1").rstrip("/")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5-1.5b")
PIPER_MODEL = os.path.join(BASE, "models", "piper", "en_US-amy-medium.onnx")
WHISPER_MODEL = os.environ.get(
    "WHISPER_MODEL", os.path.join(BASE, "models", "whisper-small"))
LEADS_FILE = os.path.join(BASE, "leads.json")
APPTS_FILE = os.path.join(BASE, "appointments.json")
METRICS_FILE = os.path.join(BASE, "metrics.json")

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB upload cap on /api/turn
SESSION_TTL_SECONDS = 30 * 60       # conversation memory lives 30 minutes
SESSION_MAX_TURNS = 6               # keep only the last 6 turns per session

REASK_TEXT = "Sorry, I didn't catch that. Could you please say that again?"

# ---------------------------------------------------------------------------
# Business configuration
# ---------------------------------------------------------------------------

DEFAULT_BUSINESS = {
    "name": "Pixalified",
    "tagline": "a VelocitiQ Technologies venture",
    "services": ["websites", "automation", "CRM"],
    "hours": "",
    "language": "en",
    "owner_phone": "",
}


def load_business_config(path=None):
    """Load business config from JSON, merged over the Pixalified defaults.

    Path resolution: explicit argument > $BUSINESS_CONFIG > ./business.json.
    A missing or malformed file is not fatal — defaults are used.
    """
    cfg_path = path or os.environ.get("BUSINESS_CONFIG") or os.path.join(BASE, "business.json")
    config = dict(DEFAULT_BUSINESS)
    try:
        with open(cfg_path) as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            for key in DEFAULT_BUSINESS:
                value = loaded.get(key)
                if value not in (None, "", []):
                    config[key] = value
    except (OSError, json.JSONDecodeError) as exc:
        print(f"business config: using defaults ({exc})", file=sys.stderr)
    return config


BUSINESS = load_business_config()


def build_system_prompt(business=None) -> str:
    """Build the receptionist system prompt from a business config dict."""
    b = business or BUSINESS
    services = b.get("services") or []
    if isinstance(services, (list, tuple)):
        services_text = ", ".join(str(s) for s in services)
    else:
        services_text = str(services)
    intro = f"You are Maya, AI receptionist for {b.get('name', 'the business')}"
    details = services_text
    if b.get("tagline"):
        details = f"{details} — {b['tagline']}" if details else str(b["tagline"])
    if details:
        intro += f" ({details})"
    intro += "."
    lines = [intro]
    if b.get("hours"):
        lines.append(f"Opening hours: {b['hours']}.")
    if b.get("owner_phone"):
        lines.append(f"If a caller needs the owner urgently, they can be reached on {b['owner_phone']}.")
    lines.append(
        "Reply in under 35 words, warm and conversational. Never invent prices or offers; "
        "if asked, say pricing depends on requirements and offer an owner callback."
    )
    lines.append(
        'Tools: to use one, output ONLY JSON like {"tool":"capture_lead","args":{"name":"...","phone":"...","interest":"..."}}.'
    )
    lines.append(
        "Tools: capture_lead(name,phone,interest), book_appointment(name,phone,when,topic), handoff_to_owner(reason)."
    )
    lines.append("Ask for name and phone before capture_lead/book_appointment. If they want a human, use handoff_to_owner.")
    lines.append(
        "If the caller wants to book, schedule or fix an appointment or meeting, use book_appointment, not capture_lead."
    )
    lines.append(
        "Copy the caller's name and phone number exactly from their own words; never invent, guess or complete a phone number."
    )
    return "\n".join(lines)


SYSTEM_PROMPT = build_system_prompt()

app = FastAPI(title="Pixalified Voice Receptionist")

_whisper = None
_piper = None


def get_whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _whisper


def get_piper():
    global _piper
    if _piper is None:
        from piper import PiperVoice
        _piper = PiperVoice.load(PIPER_MODEL)
    return _piper


# ---------------------------------------------------------------------------
# Audio pipeline
# ---------------------------------------------------------------------------

def convert_to_wav16k(raw: bytes) -> bytes:
    """Convert arbitrary browser audio (webm/opus) to 16kHz mono 16-bit WAV."""
    with tempfile.NamedTemporaryFile(suffix=".in", delete=False) as f:
        f.write(raw)
        in_path = f.name
    out_path = in_path + ".wav"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", in_path,
             "-ar", "16000", "-ac", "1", "-f", "wav", out_path],
            check=True, timeout=30,
        )
        with open(out_path, "rb") as f:
            return f.read()
    finally:
        for p in (in_path, out_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def transcribe(wav_bytes: bytes) -> str:
    model = get_whisper()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav_bytes)
        path = f.name
    try:
        language = (BUSINESS.get("language") or "en").strip() or "en"
        segments, _info = model.transcribe(path, beam_size=5, language=language,
                                           vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()
    finally:
        os.unlink(path)


def synthesize(text: str) -> bytes:
    voice = get_piper()
    chunks = [(c.audio_float_array * 32767).astype(np.int16)
              for c in voice.synthesize(text)]
    pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(voice.config.sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def llm_reply(messages: list, max_tokens: int = 80) -> str:
    r = httpx.post(
        f"{LLM_API_URL}/chat/completions",
        json={"model": LLM_MODEL, "messages": messages,
              "max_tokens": max_tokens, "temperature": 0.7},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def fallback_reply() -> str:
    name = BUSINESS.get("name") or "us"
    return (f"Sorry, I'm having a little trouble right now. Please leave your "
            f"name and number, and someone from {name} will call you back shortly.")


def parse_tool_call(text: str):
    """Return (tool_name, args) if the model emitted a JSON tool call, else None.

    Malformed JSON is not an error: it simply means the reply is plain text.
    """
    t = text.strip()
    # tolerate the model wrapping JSON in code fences
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and "tool" in obj and isinstance(obj.get("args"), dict):
        return obj["tool"], obj["args"]
    return None


# ---------------------------------------------------------------------------
# Storage (crash-safe append)
# ---------------------------------------------------------------------------

_file_lock = threading.Lock()


def append_json(path: str, record: dict):
    """Append a record to a JSON list file, atomically and under a lock.

    The whole list is rewritten via a temp file in the same directory +
    os.replace, so a crash mid-write can never corrupt the existing file
    and concurrent appends cannot interleave.
    """
    with _file_lock:
        rows = []
        if os.path.exists(path):
            try:
                with open(path) as f:
                    rows = json.load(f)
                if not isinstance(rows, list):
                    rows = []
            except (json.JSONDecodeError, OSError):
                rows = []
        rows.append(record)
        directory = os.path.dirname(os.path.abspath(path))
        fd, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(rows, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
    return rows


def read_json_list(path: str):
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            rows = json.load(f)
        return rows if isinstance(rows, list) else []
    except (json.JSONDecodeError, OSError):
        return []


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def normalize_phone(raw) -> str | None:
    """Normalise an Indian mobile number to 10 digits, or None if invalid.

    Strips spaces/punctuation and a leading +91, 91 or 0 prefix.
    """
    if raw is None:
        return None
    digits = re.sub(r"\D", "", str(raw))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) == 10:
        return digits
    return None


def _reask_missing(name, phone_norm):
    if not (name or "").strip():
        return "I'd love to help with that. Could I get your name, please?"
    return ("Thanks! Could I get a valid 10-digit mobile number, please? "
            "The one I heard doesn't look complete.")


_NUMBER_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9",
}


def _digit_stream(text: str) -> str:
    """Every digit in the text, with spoken number words turned into digits.

    Callers state numbers as digit groups ("99. 99. 99."), spaced digits
    ("9 8 7 6...") or words ("nine eight seven...") — all three collapse
    to the same digit stream here.
    """
    lowered = re.sub(r"[^a-z0-9]+", " ", (text or "").lower())
    tokens = [_NUMBER_WORDS.get(tok, tok) for tok in lowered.split()]
    return re.sub(r"\D", "", " ".join(tokens))


def _phone_grounded(phone: str, context_text: str) -> bool:
    """True only if the caller actually said this number in the conversation."""
    return phone in _digit_stream(context_text)


def _parse_when_date(when: str):
    """Parse an ISO date/datetime the model produced, else None (free text)."""
    text = (when or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        pass
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def run_tool(name: str, args: dict, transcript: str, context_text: str = None):
    ts = datetime.now(timezone.utc).isoformat()
    if name in ("capture_lead", "book_appointment"):
        caller = (args.get("name") or "").strip()
        phone = normalize_phone(args.get("phone"))
        if not caller or phone is None:
            return {"ok": False,
                    "error": "missing_name" if not caller else "invalid_phone",
                    "say": _reask_missing(caller, phone)}
        if context_text is not None and not _phone_grounded(phone, context_text):
            # The model produced a number the caller never said (the 1.5B
            # model invents valid-looking numbers). Never save it — re-ask.
            return {"ok": False, "error": "phone_not_in_conversation",
                    "say": "I want to save the right number for you. "
                           "Could you tell me your 10-digit mobile number, please?"}
        if name == "book_appointment":
            when_date = _parse_when_date(str(args.get("when", "")))
            if when_date is not None and when_date < datetime.now(timezone.utc).date():
                return {"ok": False, "error": "appointment_in_past",
                        "say": "That date looks like it has already passed. "
                               "Could you confirm which day you'd like to book?"}
        if name == "capture_lead":
            append_json(LEADS_FILE, {"ts": ts, "name": caller,
                                     "phone": phone,
                                     "interest": args.get("interest", ""),
                                     "transcript": transcript})
            return {"ok": True,
                    "say": f"Thanks {caller}! I've saved your details and noted you're interested in {args.get('interest', 'our services')}. Someone from {BUSINESS.get('name', 'our team')} will call you back shortly."}
        append_json(APPTS_FILE, {"ts": ts, "name": caller,
                                 "phone": phone,
                                 "when": args.get("when", ""),
                                 "topic": args.get("topic", ""),
                                 "transcript": transcript})
        return {"ok": True,
                "say": f"Done! I've booked {args.get('when', 'a slot')} for you to discuss {args.get('topic', 'your requirements')}. We'll confirm on your phone shortly."}
    if name == "handoff_to_owner":
        return {"ok": True,
                "say": "Of course. I've flagged this for the owner and they will call you back shortly. Anything else I can help with?"}
    return {"ok": False, "say": "Sorry, I couldn't complete that request."}


# ---------------------------------------------------------------------------
# Sessions (in-memory conversation history)
# ---------------------------------------------------------------------------

_sessions = {}
_sessions_lock = threading.Lock()


def _prune_session(session_id: str, now: float):
    entry = _sessions.get(session_id)
    if entry is not None and now - entry["updated"] > SESSION_TTL_SECONDS:
        del _sessions[session_id]
        return None
    return entry


def get_session_messages(session_id: str, now: float = None):
    """Return stored history as LLM messages (oldest first), TTL-pruned."""
    if not session_id:
        return []
    now = time.time() if now is None else now
    with _sessions_lock:
        entry = _prune_session(session_id, now)
        if entry is None:
            return []
        messages = []
        for turn in entry["turns"]:
            messages.append({"role": "user", "content": turn["user"]})
            messages.append({"role": "assistant", "content": turn["assistant"]})
        return messages


def store_session_turn(session_id: str, user_text: str, assistant_text: str,
                       now: float = None):
    """Append one turn to a session, keeping only the last SESSION_MAX_TURNS."""
    if not session_id:
        return
    now = time.time() if now is None else now
    with _sessions_lock:
        entry = _prune_session(session_id, now)
        if entry is None:
            entry = {"turns": [], "updated": now}
            _sessions[session_id] = entry
        entry["turns"].append({"user": user_text, "assistant": assistant_text})
        entry["turns"] = entry["turns"][-SESSION_MAX_TURNS:]
        entry["updated"] = now


def clear_sessions():
    with _sessions_lock:
        _sessions.clear()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

_metrics_lock = threading.Lock()
_metrics = {"turns": 0, "tools": {}, "fallbacks": 0, "total_latency_ms_sum": 0}


def reset_metrics():
    with _metrics_lock:
        _metrics.update({"turns": 0, "tools": {}, "fallbacks": 0,
                         "total_latency_ms_sum": 0})


def record_turn(tool_name=None, fallback: bool = False, total_ms: int = 0):
    with _metrics_lock:
        _metrics["turns"] += 1
        if tool_name:
            _metrics["tools"][tool_name] = _metrics["tools"].get(tool_name, 0) + 1
        if fallback:
            _metrics["fallbacks"] += 1
        _metrics["total_latency_ms_sum"] += int(total_ms)
        snapshot = {"turns": _metrics["turns"], "tools": dict(_metrics["tools"]),
                    "fallbacks": _metrics["fallbacks"],
                    "total_latency_ms_sum": _metrics["total_latency_ms_sum"]}
    try:
        append_json(METRICS_FILE, {"ts": datetime.now(timezone.utc).isoformat(),
                                   "tool": tool_name, "fallback": bool(fallback),
                                   "total_ms": int(total_ms)})
    except OSError:
        pass  # metrics persistence must never break a live turn
    return snapshot


def metrics_snapshot():
    with _metrics_lock:
        turns = _metrics["turns"]
        total = _metrics["total_latency_ms_sum"]
        return {
            "turns": turns,
            "tools": dict(_metrics["tools"]),
            "fallbacks": _metrics["fallbacks"],
            "avg_total_latency_ms": round(total / turns) if turns else 0,
            "total_latency_ms_sum": total,
        }


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message}})


@app.post("/api/turn")
async def voice_turn(audio: UploadFile | None = File(default=None),
                     session_id: str | None = Form(default=None)):
    """One full voice turn: audio in -> transcript -> reply (+ tool) -> audio out.

    Optional form field `session_id` enables multi-turn memory.
    Response shape is backward-compatible with v1; v2 adds `fallback`
    and `session_id` fields.
    """
    t_all = time.time()
    if audio is None:
        return error_response(400, "missing_audio", "No audio file was provided.")
    raw = await audio.read()

    if not raw:
        return error_response(400, "empty_audio", "No audio was uploaded.")
    if len(raw) > MAX_AUDIO_BYTES:
        return error_response(413, "audio_too_large",
                              f"Audio exceeds the {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit.")

    t0 = time.time()
    try:
        wav = convert_to_wav16k(raw)
    except Exception:
        return error_response(422, "unconvertible_audio",
                              "That audio could not be understood as a recording.")
    t_convert = time.time() - t0

    t0 = time.time()
    try:
        transcript = transcribe(wav)
    except Exception:
        return error_response(500, "stt_failed",
                              "Speech recognition failed. Please try again.")
    t_stt = time.time() - t0

    fallback = False
    tool_info = None
    if not transcript:
        # Nothing heard: politely re-ask instead of troubling the LLM.
        reply_text = REASK_TEXT
        t_llm = 0.0
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += get_session_messages(session_id)
        messages.append({"role": "user", "content": transcript})
        t0 = time.time()
        try:
            raw_reply = llm_reply(messages)
        except Exception:
            raw_reply = None
        t_llm = time.time() - t0

        if raw_reply is None:
            fallback = True
            reply_text = fallback_reply()
        else:
            tool = parse_tool_call(raw_reply)
            if tool:
                name, targs = tool
                context_text = " ".join(
                    m["content"] for m in messages if m["role"] == "user")
                result = run_tool(name, targs, transcript,
                                  context_text=context_text)
                reply_text = result["say"]
                tool_info = {"name": name, "args": targs, "ok": result["ok"]}
            else:
                reply_text = raw_reply

    t0 = time.time()
    try:
        reply_wav = synthesize(reply_text)
    except Exception:
        return error_response(500, "tts_failed",
                              "Speech synthesis failed. Please try again.")
    t_tts = time.time() - t0

    total_ms = round((time.time() - t_all) * 1000)
    if transcript:
        store_session_turn(session_id, transcript, reply_text)
    record_turn(tool_name=tool_info["name"] if tool_info else None,
                fallback=fallback, total_ms=total_ms)

    return JSONResponse({
        "transcript": transcript,
        "reply_text": reply_text,
        "tool": tool_info,
        "audio_b64": base64.b64encode(reply_wav).decode(),
        "fallback": fallback,
        "session_id": session_id,
        "latency_ms": {
            "convert": round(t_convert * 1000),
            "stt": round(t_stt * 1000),
            "llm": round(t_llm * 1000),
            "tts": round(t_tts * 1000),
            "total": total_ms,
        },
    })


@app.get("/api/health")
def health():
    return {"ok": True, "llm": LLM_API_URL, "model": LLM_MODEL,
            "business": BUSINESS.get("name"),
            "whisper": os.path.isdir(WHISPER_MODEL),
            "piper": os.path.exists(PIPER_MODEL)}


@app.get("/api/leads")
def leads():
    rows = read_json_list(LEADS_FILE)
    return {"ok": True, "count": len(rows), "leads": rows}


@app.get("/api/appointments")
def appointments():
    rows = read_json_list(APPTS_FILE)
    return {"ok": True, "count": len(rows), "appointments": rows}


@app.get("/api/metrics")
def metrics():
    snap = metrics_snapshot()
    return {"ok": True, **snap}


@app.get("/")
def widget():
    return FileResponse(os.path.join(BASE, "widget.html"))


@app.get("/dashboard")
def dashboard():
    return FileResponse(os.path.join(BASE, "web", "dashboard.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765)
