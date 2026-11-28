"""FastAPI wrapper: POST /classify -> schema-valid JSON + handoff + latency.

    SAMJHO_MODEL=models/samjho-1.5b uv run uvicorn src.serve:app --port 8000
    curl -s localhost:8000/classify -H 'content-type: application/json' -d '{"text":"mera refund kab aayega"}'

Guarantees valid output: extract first JSON -> Pydantic validate -> retry once (sampled) -> safe fallback.
The handoff flag comes from the code rule in configs/schema.py, never from the model.
"""
from __future__ import annotations

import os
import resource
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.common import ROOT, full_output, needs_handoff, parse_output

MODEL = os.environ.get("SAMJHO_MODEL", str(ROOT / "models/samjho-1.5b"))
ADAPTER = os.environ.get("SAMJHO_ADAPTER") or None
RETRY_TEMPS = (0.0, 0.3)  # attempt 1 greedy; the retry samples, otherwise it would repeat the same output

_state: dict[str, Any] = {}
_lock = threading.Lock()  # one generation at a time on the GPU


@asynccontextmanager
async def lifespan(app: FastAPI):
    from src.mlx_infer import MLXClassifier

    _state["clf"] = MLXClassifier(MODEL, adapter_path=ADAPTER, prompt="plain")  # load once at startup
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
                continue
            out, _err = parse_output(raw)
            if out is not None:
                break
    fallback = out is None
    if fallback:
        out = full_output("out_of_scope", {}, "hinglish")
    return {**out, "handoff": needs_handoff(out["intent"]), "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "fallback": fallback, "attempts": attempts}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> dict[str, Any]:
    return classify_text(_state["clf"], req.text)


@app.get("/health")
def health() -> dict[str, Any]:
    from src.mlx_infer import peak_memory_gb

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # bytes on macOS -> MB
    return {"model": MODEL, "adapter": ADAPTER, "max_rss_mb": round(rss, 1), "mlx_peak_gb": peak_memory_gb()}
