"""Download local STT (faster-whisper-tiny) and TTS (Piper en_US-amy-medium) models.

Run once before starting server.py locally if ./models/ is empty:
    python setup_models.py
"""
import os
import sys

import httpx

BASE = os.path.dirname(os.path.abspath(__file__))

MODEL_FILES = [
    (
        "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/config.json",
        os.path.join(BASE, "models", "whisper-tiny", "config.json"),
    ),
    (
        "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/model.bin",
        os.path.join(BASE, "models", "whisper-tiny", "model.bin"),
    ),
    (
        "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/tokenizer.json",
        os.path.join(BASE, "models", "whisper-tiny", "tokenizer.json"),
    ),
    (
        "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/vocabulary.txt",
        os.path.join(BASE, "models", "whisper-tiny", "vocabulary.txt"),
    ),
    (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx",
        os.path.join(BASE, "models", "piper", "en_US-amy-medium.onnx"),
    ),
    (
        "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json",
        os.path.join(BASE, "models", "piper", "en_US-amy-medium.onnx.json"),
    ),
]


def ensure_models() -> None:
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass

    for url, dest in MODEL_FILES:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"[ok] {os.path.relpath(dest, BASE)} ({os.path.getsize(dest)} bytes)")
            continue
        print(f"[fetch] {url}", flush=True)
        tmp = dest + ".tmp"
        with httpx.stream("GET", url, follow_redirects=True, timeout=180) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(65536):
                    f.write(chunk)
        os.replace(tmp, dest)
        print(f"[saved] {os.path.relpath(dest, BASE)} ({os.path.getsize(dest)} bytes)", flush=True)


if __name__ == "__main__":
    try:
        ensure_models()
    except Exception as exc:
        print(f"Model setup failed: {exc}", file=sys.stderr)
        sys.exit(1)
