"""Single source of truth for intents, slots, language and the output schema.

The handoff decision is NOT a model output. It is a code rule (HANDOFF_INTENTS)
so the business rule is auditable and changeable without retraining.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, field_validator


class Intent(str, Enum):
    order_status = "order_status"
    cancel_order = "cancel_order"
    refund_status = "refund_status"
    return_request = "return_request"
    payment_issue = "payment_issue"
    complaint = "complaint"
    talk_to_human = "talk_to_human"
    update_details = "update_details"
    product_query = "product_query"
    callback_request = "callback_request"
    greeting_smalltalk = "greeting_smalltalk"
    out_of_scope = "out_of_scope"


class PaymentMethod(str, Enum):
    upi = "upi"
    card = "card"
    netbanking = "netbanking"
    cod = "cod"
    wallet = "wallet"


class Language(str, Enum):
    hinglish = "hinglish"  # Hindi + English, Roman script
    hindi = "hindi"  # Devanagari
    english = "english"


HANDOFF_INTENTS = frozenset({Intent.payment_issue, Intent.complaint, Intent.talk_to_human})


def needs_handoff(intent: Intent | str) -> bool:
    """Business rule: should this call go to a human?"""
    return Intent(intent) in HANDOFF_INTENTS


class Slots(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str | None = None  # "45821", "OD 7731" (as heard)
    # strict: the string "500" is rejected, only a JSON number is valid
    amount: StrictInt | StrictFloat | None = None  # rupees, normalised
    payment_method: PaymentMethod | None = None
    time_reference: str | None = None  # phrase as spoken, never converted to a date

    @field_validator("order_id", "time_reference")
    @classmethod
    def _non_empty(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("must not be an empty string (use null)")
        return v

    @field_validator("amount")
    @classmethod
    def _amount(cls, v: int | float | None) -> int | float | None:
        if v is None:
            return v
        if isinstance(v, bool) or v < 0:
            raise ValueError("amount must be a non-negative number")
        return int(v) if float(v).is_integer() else v


class CallOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    slots: Slots = Field(default_factory=Slots)
    language: Language

    def to_dict(self) -> dict[str, Any]:
        """Full, JSON-ready dict with all four slot keys present (nulls included)."""
        return self.model_dump(mode="json")
