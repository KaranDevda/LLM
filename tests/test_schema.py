import pytest
from pydantic import ValidationError

from configs.schema import CallOutput, Intent, needs_handoff


def test_valid_full_output():
    out = CallOutput.model_validate(
        {"intent": "payment_issue", "slots": {"order_id": "45821", "amount": 500, "payment_method": "upi", "time_reference": None}, "language": "hinglish"}
    )
    d = out.to_dict()
    assert d["intent"] == "payment_issue" and d["slots"]["amount"] == 500


def test_missing_slots_default_to_null():
    d = CallOutput.model_validate({"intent": "order_status", "language": "english"}).to_dict()
    assert d["slots"] == {"order_id": None, "amount": None, "payment_method": None, "time_reference": None}


@pytest.mark.parametrize(
    "bad",
    [
        {"intent": "nope", "language": "english"},
        {"intent": "order_status", "language": "french"},
        {"intent": "order_status", "language": "english", "slots": {"payment_method": "bitcoin"}},
        {"intent": "order_status", "language": "english", "slots": {"amount": "500"}},  # string, not number
        {"intent": "order_status", "language": "english", "slots": {"amount": -5}},
        {"intent": "order_status", "language": "english", "slots": {"order_id": 45821}},  # int, must be string
        {"intent": "order_status", "language": "english", "slots": {"order_id": "  "}},
        {"intent": "order_status", "language": "english", "slots": {"colour": "red"}},  # unknown slot
        {"intent": "order_status", "language": "english", "extra": 1},
        {"language": "english"},
    ],
)
def test_rejects_bad(bad):
    with pytest.raises(ValidationError):
        CallOutput.model_validate(bad)


def test_handoff_rule():
    assert {i.value for i in Intent if needs_handoff(i)} == {"payment_issue", "complaint", "talk_to_human"}
