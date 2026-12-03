"""CPU backend (llama.cpp via llama-cpp-python) for hosting without a Mac GPU, e.g. a Hugging Face Space.

Same two classes and method names as src/mlx_infer.py and src/chat.py, so src/serve.py can swap backends
with SAMJHO_BACKEND=gguf. The classifier uses the exact same chat messages as the MLX path (plain_messages).
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Iterator

from src.chat import SYSTEM_PROMPT
from src.prompts import fewshot_messages, plain_messages


def _llama(path: str, n_ctx: int, n_threads: int | None):
    from llama_cpp import Llama

    return Llama(model_path=path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)


class GGUFClassifier:
    def __init__(self, path: str, prompt: str = "plain", shots: list[dict[str, Any]] | None = None, n_threads: int | None = None):
        self.llm = _llama(path, 1024, n_threads)
        self.prompt, self.shots = prompt, shots or []

    def messages(self, text: str) -> list[dict[str, str]]:
        return fewshot_messages(text, self.shots) if self.prompt == "fewshot" else plain_messages(text)

    def generate(self, text: str, temp: float = 0.0, max_tokens: int = 120) -> str:
        out = self.llm.create_chat_completion(messages=self.messages(text), temperature=temp, max_tokens=max_tokens)
        return out["choices"][0]["message"]["content"]


class GGUFChat:
    def __init__(self, path: str, n_threads: int | None = None):
        self.name = path
        self.llm = _llama(path, 4096, n_threads)

    def stream(self, messages: list[dict[str, str]], max_tokens: int = 1024, temp: float = 0.7, top_p: float = 0.9) -> Iterator[Any]:
        msgs = [m for m in messages if m["role"] != "system"]
        sysmsg = next((m for m in messages if m["role"] == "system"), None)
        full = [{"role": "system", "content": SYSTEM_PROMPT + (" " + sysmsg["content"] if sysmsg else "")}, *msgs]
        t0, n, finish = time.perf_counter(), 0, None
        for chunk in self.llm.create_chat_completion(messages=full, max_tokens=max_tokens, temperature=temp, top_p=top_p, repeat_penalty=1.05, stream=True):
            ch = chunk["choices"][0]
            finish = ch.get("finish_reason") or finish
            piece = ch["delta"].get("content") or ""
            if piece:
                n += 1
                yield SimpleNamespace(text=piece, generation_tokens=n, generation_tps=n / max(time.perf_counter() - t0, 1e-6), prompt_tps=0.0, finish_reason=finish)
