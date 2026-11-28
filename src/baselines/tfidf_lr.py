"""B1: char n-gram TF-IDF + logistic regression (intent, language) + regex slot extractor.

Character n-grams cope with Hinglish spelling variants ("nahi"/"nhi") better than word features.
"""
from __future__ import annotations

import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.common import ROOT, full_output, load_chat_dataset, output_json

_MONEY = r"(?:rs\.?|₹|rupees?|rupaye|rupay|rupiye|रुपये|रुपए)"
AMOUNT_RE = re.compile(rf"(?:{_MONEY}\s*(\d+))|(?:(\d+)\s*{_MONEY})", re.I)
ORDER_RE = re.compile(r"\b(od\s?\d{3,}|\d{4,})\b", re.I)
PAYMENT_KEYWORDS = [
    ("upi", ("upi", "gpay", "google pay", "phonepe", "यूपीआई")),
    ("netbanking", ("netbanking", "net banking", "नेटबैंकिंग")),
    ("cod", ("cod", "cash on delivery")),
    ("wallet", ("wallet", "वॉलेट")),
    ("card", ("card", "credit", "debit", "कार्ड")),
]
TIME_RE = re.compile(
    r"(?:\b(?:kal|aaj|parso)\s+(?:subah|shaam|raat|dopahar)\b|\b(?:shaam\s+)?\d{1,2}\s*baje\b|"
    r"\b(?:tomorrow|yesterday|today)(?:\s+(?:morning|evening|night))?\b|\blater\s+in\s+the\s+\w+\b|"
    r"\b(?:do|teen|char|paanch|\d+)\s+(?:ghante|din)(?:\s+baad)?\b|कल\s+(?:सुबह|शाम)|शाम\s+को)",
    re.I,
)


def extract_slots(text: str) -> dict[str, Any]:
    slots: dict[str, Any] = {"order_id": None, "amount": None, "payment_method": None, "time_reference": None}
    rest = text
    m = AMOUNT_RE.search(text)
    if m:
        slots["amount"] = int(m.group(1) or m.group(2))
        rest = text[: m.start()] + " " + text[m.end() :]  # don't re-read the amount as an order id
    m = ORDER_RE.search(rest)
    if m:
        slots["order_id"] = m.group(1)
    low = text.lower()
    for method, kws in PAYMENT_KEYWORDS:
        if any(re.search(rf"\b{re.escape(k)}\b", low) if k.isascii() else k in low for k in kws):
            slots["payment_method"] = method
            break
    m = TIME_RE.search(text)
    if m:
        slots["time_reference"] = m.group(0)
    return slots


class TfidfBaseline:
    def __init__(self, train_path: str = str(ROOT / "data/final/train.jsonl")):
        rows = load_chat_dataset(train_path)
        texts = [t for t, _ in rows]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
        X = self.vec.fit_transform(texts)
        self.intent_clf = LogisticRegression(max_iter=3000, C=10, class_weight="balanced").fit(X, [o["intent"] for _, o in rows])
        self.lang_clf = LogisticRegression(max_iter=3000, C=10).fit(X, [o["language"] for _, o in rows])

    def predict_json(self, text: str) -> str:
        x = self.vec.transform([text])
        intent = self.intent_clf.predict(x)[0]
        lang = self.lang_clf.predict(x)[0]
        return output_json(full_output(intent, extract_slots(text), lang))
