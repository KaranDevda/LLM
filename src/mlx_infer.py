"""Thin wrapper around mlx-lm for single-utterance classification (used by predict.py and serve.py)."""
from __future__ import annotations

from typing import Any

from src.prompts import fewshot_messages, plain_messages


class MLXClassifier:
    def __init__(
        self,
        model: str,
        adapter_path: str | None = None,
        prompt: str = "plain",
        shots: list[dict[str, Any]] | None = None,
    ):
        from mlx_lm import load  # imported lazily so tests/eval work without MLX

        self.model, self.tokenizer = load(model, adapter_path=adapter_path)
        self.prompt = prompt
        self.shots = shots or []

    def messages(self, text: str) -> list[dict[str, str]]:
        if self.prompt == "fewshot":
            return fewshot_messages(text, self.shots)
        return plain_messages(text)

    def generate(self, text: str, temp: float = 0.0, max_tokens: int = 120) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(
            self.messages(text), tokenize=False, add_generation_prompt=True
        )
        return generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=temp),
            verbose=False,
        )


def peak_memory_gb() -> float | None:
    try:
        import mlx.core as mx

        fn = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        return round(fn() / 1e9, 3)
    except Exception:
        return None
