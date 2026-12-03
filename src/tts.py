"""Optional realistic text-to-speech through ElevenLabs or Cartesia.

Keys live in .env (never committed) and are used only on the server; the browser calls POST /tts.
Pick a provider with TTS_PROVIDER=elevenlabs|cartesia, or leave it empty to use whichever key is set.
Both handle Hindi, English and Hinglish (Roman-script Hindi).
"""
from __future__ import annotations

import os
import re

import httpx
from dotenv import load_dotenv

from src.common import ROOT

load_dotenv(ROOT / ".env")

_client: httpx.AsyncClient | None = None
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_HINGLISH = re.compile(r"\b(hai|hain|kya|nahi|nahin|aap|mera|meri|mujhe|kab|kaise|kyun|aur|ka|ki|ko|se|mein|ho|tha|raha|rahi|karo|kar|abhi|bhi|toh|lekin|paise|dhanyavad)\b", re.I)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def provider() -> str | None:
    """Which provider is usable right now (None = fall back to the browser voice)."""
    want = _env("TTS_PROVIDER").lower()
    eleven = bool(_env("ELEVENLABS_API_KEY"))
    cartesia = bool(_env("CARTESIA_API_KEY") and (_env("CARTESIA_VOICE_ID") or _env("CARTESIA_VOICE_ID_HI")))
    if want == "elevenlabs":
        return "elevenlabs" if eleven else None
    if want == "cartesia":
        return "cartesia" if cartesia else None
    return "elevenlabs" if eleven else ("cartesia" if cartesia else None)


def _language(text: str) -> str:
    return "hi" if _DEVANAGARI.search(text) or len(_HINGLISH.findall(text)) >= 2 else "en"


def _voice(provider_name: str, lang: str, default: str = "") -> str:
    """Per-language voice: <PROVIDER>_VOICE_ID_HI / _EN, falling back to <PROVIDER>_VOICE_ID."""
    return _env(f"{provider_name}_VOICE_ID_{lang.upper()}") or _env(f"{provider_name}_VOICE_ID", default)


async def synth(text: str) -> bytes:
    """Returns MP3 bytes for one short chunk of text. Raises httpx.HTTPError on provider failure."""
    global _client
    _client = _client or httpx.AsyncClient(timeout=30)
    p = provider()
    lang = _language(text)
    if p == "elevenlabs":
        voice = _voice("ELEVENLABS", lang, "21m00Tcm4TlvDq8ikWAM")  # "Rachel" fallback; set HI/EN voices in .env
        r = await _client.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
            params={"output_format": "mp3_44100_128"},
            headers={"xi-api-key": _env("ELEVENLABS_API_KEY")},
            json={"text": text, "model_id": _env("ELEVENLABS_MODEL", "eleven_multilingual_v2")},
        )
    elif p == "cartesia":
        r = await _client.post(
            "https://api.cartesia.ai/tts/bytes",
            headers={"X-API-Key": _env("CARTESIA_API_KEY"), "Cartesia-Version": "2024-11-13"},
            json={
                "model_id": _env("CARTESIA_MODEL", "sonic-latest"),
                "transcript": text,
                "voice": {"mode": "id", "id": _voice("CARTESIA", lang)},
                "language": lang,
                "output_format": {"container": "mp3", "bit_rate": 128000, "sample_rate": 44100},
            },
        )
    else:
        raise RuntimeError("no TTS provider configured")
    r.raise_for_status()
    return r.content
