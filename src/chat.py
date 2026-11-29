"""General-purpose local chat model (MLX), separate from the intent classifier.

Streams tokens with mlx_lm.stream_generate. MLX GPU streams are bound to the thread that loaded the
model, so the server must iterate this generator on the event-loop thread (see /chat in serve.py).
"""
from __future__ import annotations

from typing import Any, Iterator

SYSTEM_PROMPT = (
    "You are Samjho, a helpful, accurate and friendly assistant running fully offline on the user's Mac. "
    "Answer clearly and get to the point; use Markdown (headings, lists, tables, fenced code) when it helps. "
    "Reply in the user's language: English, Hindi or Hinglish. If you are not sure about something, say so. "
    "You have no internet access and your knowledge has a cutoff, so you cannot know today's news or prices."
)


class ChatModel:
    def __init__(self, model: str):
        from mlx_lm import load

        self.name = model
        self.model, self.tokenizer = load(model)

    def stream(self, messages: list[dict[str, str]], max_tokens: int = 1024, temp: float = 0.7, top_p: float = 0.9) -> Iterator[Any]:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, *messages], tokenize=False, add_generation_prompt=True
        )
        yield from stream_generate(
            self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens,
            sampler=make_sampler(temp=temp, top_p=top_p),
            logits_processors=make_logits_processors(repetition_penalty=1.05),
        )
