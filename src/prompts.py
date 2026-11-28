"""Prompts for the few-shot baselines (B2, B3) and the plain prompt used by fine-tuned models."""
from __future__ import annotations

import random
from typing import Any

from src.common import SYSTEM_PROMPT, gold_output, output_json

INTENT_BRIEF = {
    "order_status": "where is my order / when will it arrive",
    "cancel_order": "wants an order cancelled (not delivered yet)",
    "refund_status": "asks about a refund that has not arrived",
    "return_request": "wants to send a delivered product back",
    "payment_issue": "money debited but order failed, double debit, payment stuck",
    "complaint": "anger or bad experience is the main point",
    "talk_to_human": "explicitly asks for a person/agent/manager",
    "update_details": "change address, phone, email or name",
    "product_query": "question about a product (specs, stock, size, warranty)",
    "callback_request": "asks to be called later, usually with a time",
    "greeting_smalltalk": "hello / filler with no request",
    "out_of_scope": "unrelated to the store",
}

SLOT_RULES = """Slots (null when not mentioned, never guess):
- order_id: string as heard ("45821", "OD 7731")
- amount: JSON number in rupees ("paanch sau" -> 500)
- payment_method: one of upi, card, netbanking, cod, wallet
- time_reference: phrase as spoken ("kal shaam", "6 baje"); do not convert to a date
language: hinglish (Roman-script Hindi/English mix), hindi (Devanagari) or english.
If there are two intents, label the one the caller needs solved first."""


def instructions() -> str:
    intents = "\n".join(f"- {k}: {v}" for k, v in INTENT_BRIEF.items())
    return (
        f"{SYSTEM_PROMPT}\n\nThe input is speech-to-text from a customer-support call for an Indian "
        f"online store (Hinglish, Hindi or English).\n\nIntents:\n{intents}\n\n{SLOT_RULES}\n\n"
        'Output format: {"intent": ..., "slots": {"order_id": ..., "amount": ..., '
        '"payment_method": ..., "time_reference": ...}, "language": ...}'
    )


def pick_shots(seed_records: list[dict[str, Any]], per_intent: int = 1, seed: int = 0) -> list[dict[str, Any]]:
    """Deterministic few-shot examples taken from the seed set (never from the test set)."""
    by_intent: dict[str, list[dict[str, Any]]] = {}
    for r in seed_records:
        by_intent.setdefault(r["intent"], []).append(r)
    shots = [r for rs in by_intent.values() for r in rs[:per_intent]]
    random.Random(seed).shuffle(shots)
    return shots


def plain_messages(text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def fewshot_messages(text: str, shots: list[dict[str, Any]]) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": instructions()}]
    for s in shots:
        msgs.append({"role": "user", "content": s["text"]})
        msgs.append({"role": "assistant", "content": output_json(gold_output(s))})
    msgs.append({"role": "user", "content": text})
    return msgs
