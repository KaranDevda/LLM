"""Shared helpers: IO, record normalisation, robust JSON parsing, similarity, test-set freeze check."""
from __future__ import annotations

import hashlib
import json
import string
from pathlib import Path
from typing import Any, Iterable

from pydantic import ValidationError

from configs.schema import CallOutput, Intent, Language, Slots, needs_handoff  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = "Extract intent and slots from the caller utterance. Reply with JSON only."
INTENTS = [i.value for i in Intent]
LANGUAGES = [lang.value for lang in Language]
SLOT_KEYS = list(Slots.model_fields)
INVALID = "__invalid__"

TEST_PATH = ROOT / "data/test/test.jsonl"
TEST_HASH = ROOT / "data/test/test.sha256"


# ---------- IO ----------
def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- records ----------
def make_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def full_output(intent: str, slots: dict | None, language: str) -> dict[str, Any]:
    """Validate and return the full output dict (all 4 slot keys, nulls included)."""
    return CallOutput(intent=intent, slots=slots or {}, language=language).to_dict()


def normalize_record(rec: dict[str, Any], source: str | None = None) -> dict[str, Any]:
    """Validate one labelled example against the schema. Raises on bad data."""
    text = " ".join(str(rec["text"]).split())
    if not text:
        raise ValueError("empty text")
    out = full_output(rec["intent"], rec.get("slots"), rec["language"])
    return {
        "id": rec.get("id") or make_id(text),
        "text": text,
        **out,
        "source": source or rec.get("source", "unknown"),
    }


def load_records(path: str | Path, source: str | None = None) -> list[dict[str, Any]]:
    return [normalize_record(r, source) for r in read_jsonl(path)]


def gold_output(rec: dict[str, Any]) -> dict[str, Any]:
    return {"intent": rec["intent"], "slots": rec["slots"], "language": rec["language"]}


def output_json(out: dict[str, Any]) -> str:
    return json.dumps(out, ensure_ascii=False)


def chat_example(text: str, out: dict[str, Any]) -> dict[str, Any]:
    """MLX chat format. Same system prompt in training and at inference."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
            {"role": "assistant", "content": output_json(out)},
        ]
    }


def load_chat_dataset(path: str | Path) -> list[tuple[str, dict[str, Any]]]:
    rows = []
    for r in read_jsonl(path):
        msgs = r["messages"]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        asst = next(m["content"] for m in msgs if m["role"] == "assistant")
        rows.append((user, json.loads(asst)))
    return rows


# ---------- robust model-output parsing ----------
def extract_first_json(text: str) -> str | None:
    """Return the first balanced {...} object in text (string-aware), or None."""
    start = text.find("{")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_output(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the first JSON object and validate with Pydantic.

    Returns (full_output_dict, None) or (None, error_code). Failures must be
    counted as wrong answers by the caller, never silently skipped.
    """
    blob = extract_first_json(text or "")
    if blob is None:
        return None, "no_json"
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return None, "bad_json"
    try:
        return CallOutput.model_validate(data).to_dict(), None
    except ValidationError as e:
        first = e.errors()[0]
        return None, f"schema:{'.'.join(str(x) for x in first['loc'])}:{first['type']}"


# ---------- similarity (character 3-grams) ----------
_PUNCT = str.maketrans({c: " " for c in string.punctuation + "।"})


def norm_text(t: str) -> str:
    # strip only ASCII punctuation + danda: \w would break Devanagari vowel signs
    return " ".join(t.lower().translate(_PUNCT).split())


def shingles(t: str, n: int = 3) -> frozenset[str]:
    s = f" {norm_text(t)} "
    return frozenset(s[i : i + n] for i in range(max(len(s) - n + 1, 1)))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def has_devanagari(t: str) -> bool:
    return any("ऀ" <= c <= "ॿ" for c in t)


# ---------- test set freeze ----------
def verify_test_frozen() -> bool:
    """True if locked and unchanged. Warns if not locked yet. Exits if changed after lock."""
    if not TEST_HASH.exists():
        print("WARNING: test set is not locked yet (run `make lock-test` once it is final).")
        return False
    expected = TEST_HASH.read_text().split()[0]
    if sha256_file(TEST_PATH) != expected:
        raise SystemExit("ERROR: data/test/test.jsonl changed after it was locked. The test set is frozen.")
    return True
