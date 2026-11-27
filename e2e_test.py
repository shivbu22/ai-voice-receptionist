"""End-to-end test: fake caller audio in -> transcript -> LLM (+tool) -> audio out.

Strict by design (the old version false-passed on a pre-existing demo lead):
  * snapshots leads.json BEFORE the run,
  * uses a UNIQUE caller name ("E2E Check <random 4 digits>") and the test
    phone 9999999999,
  * asserts the turn response shows capture_lead actually fired (tool present,
    ok, and fallback is False),
  * asserts a NEW lead was appended by THIS run whose name carries the unique
    suffix and whose phone is 9999999999,
  * FAILS LOUDLY (exit 1) if the LLM is unreachable — never passes or skips.
"""
import base64
import io
import json
import os
import random
import re
import sys
import wave

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
# Sandbox NO_PROXY contains bracketed IPv6 entries that crash httpx; sanitize.
os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"
sys.path.insert(0, BASE)
os.environ["LLM_API_URL"] = "http://127.0.0.1:11435/v1"

import httpx

LEADS_PATH = os.path.join(BASE, "leads.json")
TEST_PHONE = "9999999999"
SUFFIX = f"{random.randint(1000, 9999)}"
TEST_NAME = f"E2E Check {SUFFIX}"


def fail(msg):
    print(f"E2E FAIL: {msg}", flush=True)
    sys.exit(1)


def read_leads():
    if not os.path.exists(LEADS_PATH):
        return []
    with open(LEADS_PATH) as f:
        rows = json.load(f)
    return rows if isinstance(rows, list) else []


# 0. LLM must be reachable, or this test means nothing. Fail loudly.
try:
    h = httpx.get("http://127.0.0.1:11435/health", timeout=10)
    h.raise_for_status()
except Exception as exc:
    fail(f"LLM server unreachable at http://127.0.0.1:11435 ({exc!r}). "
         "Start llama-server first; the e2e test cannot pass without it.")

# Snapshot BEFORE the run so a stale demo lead can never fake a pass.
leads_before = read_leads()
print(f"leads before run: {len(leads_before)}", flush=True)
print(f"test caller: name={TEST_NAME!r} phone={TEST_PHONE}", flush=True)

# 1. Synthesize caller utterances with Piper (acts as the "user's mic").
# Two short turns over one session, because phrasing/length matter with
# whisper-tiny (verified with a probe script): ten bare "nine"s garble into
# "NEN. NEN. ...", a bare 4-digit suffix loses digits, and one long clip
# makes Whisper inflate the repeated "99" groups (which then reads as an
# invalid phone and the model hands off instead of capturing). Short clips
# transcribe stably: the suffix as digit-words, and "ninety nine" x5 as
# "99. 99. 99. 99. 99." — the same 9999999999 once punctuation is stripped.
from piper import PiperVoice
voice = PiperVoice.load(os.path.join(BASE, "models", "piper", "en_US-amy-medium.onnx"))
_DIGIT_WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
                "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
spoken_suffix = " ".join(_DIGIT_WORDS[d] for d in SUFFIX)
spoken_phone = ", ".join(["ninety nine"] * 5)
turn_texts = [
    f"Hello, my name is E2E Check {spoken_suffix}. I need a new website for my shop.",
    f"My phone number is {spoken_phone}.",
]
SESSION_ID = f"e2e-{SUFFIX}"


def synth_wav(text):
    chunks = [(c.audio_float_array * 32767).astype(np.int16) for c in voice.synthesize(text)]
    pcm = np.concatenate(chunks)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(voice.config.sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def post_turn(wav_bytes):
    try:
        r = httpx.post("http://127.0.0.1:8765/api/turn",
                       files={"audio": ("caller.wav", wav_bytes, "audio/wav")},
                       data={"session_id": SESSION_ID},
                       timeout=600)
    except Exception as exc:
        fail(f"receptionist server unreachable at http://127.0.0.1:8765 ({exc!r})")
    if r.status_code != 200:
        fail(f"/api/turn returned HTTP {r.status_code}: {r.text[:500]}")
    return r.json()


# 2. Drive the real HTTP endpoint, turn by turn.
turns = []
for i, text in enumerate(turn_texts, 1):
    d = post_turn(synth_wav(text))
    turns.append(d)
    print(f"turn {i} transcript:", d.get("transcript"), flush=True)
    print(f"turn {i} reply:     ", d.get("reply_text"), flush=True)
    print(f"turn {i} tool:      ", json.dumps(d.get("tool")), flush=True)
    print(f"turn {i} fallback:  ", d.get("fallback"), flush=True)
    print(f"turn {i} latency_ms:", json.dumps(d.get("latency_ms")), flush=True)

# 3. Assertions — all scoped to THIS run.
for i, d in enumerate(turns, 1):
    if not d.get("transcript") or len(d["transcript"]) <= 5:
        fail(f"turn {i}: empty/short transcript: {d.get('transcript')!r}")
    if not d.get("reply_text") or len(d["reply_text"]) <= 5:
        fail(f"turn {i}: empty/short reply: {d.get('reply_text')!r}")
    audio = base64.b64decode(d["audio_b64"])
    if not (audio[:4] == b"RIFF" and len(audio) > 10000):
        fail(f"turn {i}: reply audio is not a real WAV")
    if d.get("fallback") is not False:
        fail(f"turn {i} used the LLM-down fallback reply — tool-calling was not exercised")
print(f"reply audio: {len(audio)/1024:.0f} KB wav (last turn)", flush=True)

capture_turns = [d for d in turns
                 if d.get("tool") and d["tool"].get("name") == "capture_lead"]
if not capture_turns:
    fired = [d.get("tool") for d in turns]
    fail(f"capture_lead never fired across the turns (tools seen: {json.dumps(fired)})")
if capture_turns[-1]["tool"].get("ok") is not True:
    fail(f"capture_lead did not succeed: {json.dumps(capture_turns[-1]['tool'])}")

leads_after = read_leads()
if len(leads_after) <= len(leads_before):
    fail(f"no new lead appended (before={len(leads_before)}, after={len(leads_after)})")
new_leads = leads_after[len(leads_before):]
# Name match is digit-normalised: Whisper may hyphenate the spoken suffix
# ("E2E check 2-426"), which is the same caller name for this run.
match = [row for row in new_leads
         if row.get("phone") == TEST_PHONE
         and SUFFIX in re.sub(r"\D", "", str(row.get("name", "")))]
if not match:
    fail(f"no new lead matches this run (name suffix {SUFFIX!r}, phone {TEST_PHONE}); "
         f"new leads were: {json.dumps(new_leads)}")
print("lead saved:", json.dumps(match[-1]), flush=True)

print("E2E PASS", flush=True)
