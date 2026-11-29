"""Free, local text generation with an MLX model (replaces the paid Claude API calls).

One model is loaded once and reused. MLX streams are per-thread, so call it from one thread only.
"""
from __future__ import annotations

from typing import Callable


def make_completer(model: str, temp: float = 0.7, max_tokens: int = 1800, top_p: float = 0.95) -> Callable[[str], str]:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    m, tok = load(model)
    sampler = make_sampler(temp=temp, top_p=top_p)

    def complete(prompt: str) -> str:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        return generate(m, tok, prompt=text, max_tokens=max_tokens, sampler=sampler, verbose=False)

    return complete


def make_classifier_completer(model: str) -> Callable[[str], str]:
    """Greedy decoding, short outputs: used for blind label checking."""
    return make_completer(model, temp=0.0, max_tokens=400)
