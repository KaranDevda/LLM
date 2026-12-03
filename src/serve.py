"""FastAPI wrapper: POST /classify -> schema-valid JSON + handoff + latency.

    SAMJHO_MODEL=models/samjho-1.5b uv run uvicorn src.serve:app --port 8000
    curl -s localhost:8000/classify -H 'content-type: application/json' -d '{"text":"mera refund kab aayega"}'

Guarantees valid output: extract first JSON -> Pydantic validate -> retry once (sampled) -> safe fallback.
The handoff flag comes from the code rule in configs/schema.py, never from the model.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import resource
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import tts as tts_mod
from src.common import ROOT, full_output, needs_handoff, parse_output

MODEL = os.environ.get("SAMJHO_MODEL", str(ROOT / "models/samjho-1.5b"))
ADAPTER = os.environ.get("SAMJHO_ADAPTER") or None
BACKEND = os.environ.get("SAMJHO_BACKEND", "mlx")  # "mlx" (Mac GPU) or "gguf" (CPU, for hosting)
# General chat model (set SAMJHO_CHAT_MODEL="" to disable). Bigger = smarter but slower.
CHAT_MODEL = os.environ.get("SAMJHO_CHAT_MODEL", "mlx-community/Qwen2.5-3B-Instruct-4bit")
# NOTE: `async def` on purpose. MLX streams are per-thread; the model is loaded on the event-loop thread,
# and sync endpoints would run in a worker thread and fail with "no Stream(gpu)". Generation is serial anyway.
RETRY_TEMPS = (0.0, 0.3)  # attempt 1 greedy; the retry samples, otherwise it would repeat the same output

log = logging.getLogger("samjho")
_state: dict[str, Any] = {}
_lock = threading.Lock()  # one generation at a time on the GPU


@asynccontextmanager
async def lifespan(app: FastAPI):
    if BACKEND == "gguf":
        from src.gguf_infer import GGUFChat, GGUFClassifier

        _state["clf"] = GGUFClassifier(MODEL)
        if CHAT_MODEL:
            _state["chat"] = GGUFChat(CHAT_MODEL)
    else:
        from src.mlx_infer import MLXClassifier

        _state["clf"] = MLXClassifier(MODEL, adapter_path=ADAPTER, prompt="plain")  # load once at startup
        if CHAT_MODEL:
            from src.chat import ChatModel

            _state["chat"] = ChatModel(CHAT_MODEL)
    yield


app = FastAPI(title="Samjho", lifespan=lifespan)


class ClassifyRequest(BaseModel):
    text: str = Field(max_length=2000)


class ClassifyResponse(BaseModel):
    intent: str
    slots: dict[str, Any]
    language: str
    handoff: bool
    latency_ms: float
    fallback: bool
    attempts: int


def classify_text(clf: Any, text: str) -> dict[str, Any]:
    """Pure logic (testable with a fake classifier)."""
    t0 = time.perf_counter()
    out, attempts = None, 0
    if text.strip():
        for temp in RETRY_TEMPS:
            attempts += 1
            try:
                with _lock:
                    raw = clf.generate(text, temp=temp)
            except Exception:
                log.exception("generation failed (attempt %d)", attempts)
                continue
            out, _err = parse_output(raw)
            if out is not None:
                break
    fallback = out is None
    if fallback:
        out = full_output("out_of_scope", {}, "hinglish")
    return {**out, "handoff": needs_handoff(out["intent"]), "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "fallback": fallback, "attempts": attempts}


app.mount("/web", StaticFiles(directory=ROOT / "web"), name="web")  # logo + favicon


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(ROOT / "web/chat.html")


@app.get("/intent", include_in_schema=False)
async def intent_page() -> FileResponse:
    return FileResponse(ROOT / "web/index.html")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=12000)


CHAT_SYSTEM = (
    "You are Samjho, a helpful assistant. Always reply in the same language as the user's latest message: "
    "Hindi (Devanagari script) if they write Hindi, English if they write English, and Roman-script Hinglish if they write Hinglish. "
    "Never switch language on your own."
)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=60)
    temperature: float = Field(0.7, ge=0, le=1.5)
    max_tokens: int = Field(1024, ge=16, le=4096)


@app.post("/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    """Streams NDJSON lines: {"t": "<text piece>"} ... then {"done": true, stats}."""
    if "chat" not in _state:
        return StreamingResponse(iter([json.dumps({"error": "chat model disabled"}) + "\n"]), media_type="application/x-ndjson")
    msgs = [m.model_dump() for m in req.messages[-16:]]  # keep the prompt short = fast
    if not any(m["role"] == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": CHAT_SYSTEM})

    async def gen():
        t0, last = time.perf_counter(), None
        try:
            # iterated on the event-loop thread on purpose (MLX streams are thread-bound)
            for r in _state["chat"].stream(msgs, max_tokens=req.max_tokens, temp=req.temperature):
                last = r
                if r.text:
                    yield json.dumps({"t": r.text}, ensure_ascii=False) + "\n"
                await asyncio.sleep(0)  # lets a client "stop" cancel us between tokens
        except Exception as e:  # surface errors to the UI instead of a silent hang
            log.exception("chat generation failed")
            yield json.dumps({"error": f"{type(e).__name__}: {e}"}) + "\n"
            return
        yield json.dumps({
            "done": True,
            "tokens": getattr(last, "generation_tokens", 0),
            "tps": round(getattr(last, "generation_tps", 0.0), 1),
            "prompt_tps": round(getattr(last, "prompt_tps", 0.0), 1),
            "finish": getattr(last, "finish_reason", None),
            "seconds": round(time.perf_counter() - t0, 2),
        }) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


@app.post("/tts")
async def tts(req: TTSRequest) -> Response:
    """Realistic voice for one chunk of text (ElevenLabs/Cartesia). 503 = not configured, UI falls back."""
    if not tts_mod.provider():
        raise HTTPException(503, "no TTS provider configured")
    try:
        return Response(await tts_mod.synth(req.text), media_type="audio/mpeg")
    except httpx.HTTPStatusError as e:
        log.warning("tts provider error %s: %s", e.response.status_code, e.response.text[:200])
        raise HTTPException(502, f"TTS provider returned {e.response.status_code}: {e.response.text[:200]}")
    except httpx.HTTPError as e:
        raise HTTPException(502, f"TTS request failed: {type(e).__name__}")


@app.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest) -> dict[str, Any]:
    return classify_text(_state["clf"], req.text)


@app.get("/health")
def health() -> dict[str, Any]:
    from src.mlx_infer import peak_memory_gb

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # bytes on macOS -> MB
    return {"model": MODEL, "adapter": ADAPTER, "chat_model": CHAT_MODEL if "chat" in _state else None, "tts": tts_mod.provider(), "max_rss_mb": round(rss, 1), "mlx_peak_gb": peak_memory_gb()}
