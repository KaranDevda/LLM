from src.clean import dedupe, leak_filter
from src.common import normalize_record


def rec(text, intent="order_status"):
    return normalize_record({"text": text, "intent": intent, "language": "hinglish"}, "synthetic")


def test_dedupe_exact_near_and_reference():
    seed = [rec("mera order kab tak aayega")]
    syn = [
        rec("mera order kab tak aayega"),  # copies seed
        rec("Mera order kab tak aayega!"),  # copies seed (punctuation/case)
        rec("order status batao bhai abhi"),
        rec("order status batao bhai abhi."),  # near-dup of previous
        rec("refund kab milega mujhe", "refund_status"),
    ]
    kept, dropped = dedupe(syn, reference=seed)
    assert sorted(r["text"] for r in kept) == ["order status batao bhai abhi", "refund kab milega mujhe"] or len(kept) == 2
    assert len(dropped) == 3


def test_leak_filter_removes_test_lookalikes():
    test = [rec("paisa kat gaya order nahi hua", "payment_issue")]
    pool = [rec("paisa kat gaya order nahi hua", "payment_issue"), rec("paisa kat gaya aur order nahi hua", "payment_issue"), rec("hello haan ji bolo", "greeting_smalltalk")]
    kept, removed = leak_filter(pool, test)
    assert [r["text"] for r in kept] == ["hello haan ji bolo"] and len(removed) == 2
