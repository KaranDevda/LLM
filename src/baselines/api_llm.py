"""B3: a large API model (Claude Haiku / Sonnet) with the same few-shot prompt. Records token counts for cost."""
from __future__ import annotations

from typing import Any

from src.common import ROOT, load_records
from src.prompts import fewshot_messages, pick_shots


class APIClassifier:
    def __init__(self, model: str, shots_per_intent: int = 1):
        from anthropic import Anthropic
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        self.client = Anthropic()
        self.model = model
        self.shots = pick_shots(load_records(ROOT / "data/seed/seed.jsonl", "seed"), shots_per_intent)
        self._send_temperature = True

    def classify(self, text: str) -> tuple[str, int, int]:
        import anthropic

        msgs = fewshot_messages(text, self.shots)
        kwargs: dict[str, Any] = dict(model=self.model, max_tokens=200, system=msgs[0]["content"], messages=msgs[1:])
        try:
            resp = self.client.messages.create(**kwargs, **({"temperature": 0} if self._send_temperature else {}))
        except anthropic.BadRequestError as e:
            if "temperature" not in str(e).lower():
                raise
            self._send_temperature = False  # some models reject the parameter
            resp = self.client.messages.create(**kwargs)
        raw = "".join(b.text for b in resp.content if b.type == "text")
        return raw, resp.usage.input_tokens, resp.usage.output_tokens
