"""Robustness check: add typos / drop words, seeded so runs are reproducible."""
from __future__ import annotations

import random


def perturb_text(text: str, rng: random.Random, p_char: float = 0.15, p_word_drop: float = 0.10) -> str:
    out = []
    words = text.split()
    for w in words:
        if len(words) > 3 and rng.random() < p_word_drop:
            continue  # drop the word
        if len(w) > 3 and rng.random() < p_char:
            i = rng.randrange(1, len(w) - 1)
            kind = rng.choice(["drop", "swap", "dup"])
            if kind == "drop":
                w = w[:i] + w[i + 1 :]
            elif kind == "swap":
                w = w[: i - 1] + w[i] + w[i - 1] + w[i + 1 :]
            else:
                w = w[:i] + w[i] + w[i:]
        out.append(w)
    return " ".join(out) if out else text
