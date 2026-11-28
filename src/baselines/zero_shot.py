"""B2: the small base model (no fine-tuning) with a few-shot prompt: how much does fine-tuning actually add?"""
from __future__ import annotations

from src.common import ROOT, load_records
from src.mlx_infer import MLXClassifier
from src.prompts import pick_shots


def build(model: str, shots_per_intent: int = 1) -> MLXClassifier:
    shots = pick_shots(load_records(ROOT / "data/seed/seed.jsonl", "seed"), shots_per_intent)
    return MLXClassifier(model, prompt="fewshot", shots=shots)
