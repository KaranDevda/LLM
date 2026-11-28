"""B0: always predict the most common training intent (the floor)."""
from __future__ import annotations

from collections import Counter

from src.common import ROOT, full_output, load_chat_dataset, output_json


class MajorityBaseline:
    def __init__(self, train_path: str = str(ROOT / "data/final/train.jsonl")):
        rows = load_chat_dataset(train_path)
        self.intent = Counter(o["intent"] for _, o in rows).most_common(1)[0][0]
        self.language = Counter(o["language"] for _, o in rows).most_common(1)[0][0]

    def predict_json(self, text: str) -> str:
        return output_json(full_output(self.intent, {}, self.language))
