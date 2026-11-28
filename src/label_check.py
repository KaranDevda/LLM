"""Blind re-labelling with Haiku, then human review of every disagreement.

    python -m src.label_check            # Haiku labels data/clean/synthetic_clean.jsonl without seeing our labels
                                         #   -> data/review/disagreements.csv  (fill `decision` = keep | fix | drop)
    python -m src.label_check --apply    # applies your decisions -> data/clean/synthetic_checked.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
from typing import Any

from src.common import INTENTS, ROOT, normalize_record, read_jsonl, write_jsonl
from src.prompts import INTENT_BRIEF

REVIEW_DIR = ROOT / "data/review"
SRC = ROOT / "data/clean/synthetic_clean.jsonl"
CSV_PATH = REVIEW_DIR / "disagreements.csv"
LABELS = REVIEW_DIR / "haiku_labels.jsonl"
FIELDS = ["id", "text", "original_intent", "haiku_intent", "decision", "fixed_intent"]


def ask_haiku(client: Any, model: str, batch: list[dict[str, Any]], guide: str) -> dict[str, str]:
    defs = "\n".join(f"- {k}: {v}" for k, v in INTENT_BRIEF.items())
    items = "\n".join(f"{i}. {r['text']}" for i, r in enumerate(batch))
    prompt = (
        f"Classify each customer-support utterance (Indian online store, speech-to-text) into exactly one intent.\n\n"
        f"Intents:\n{defs}\n\nLabel guide:\n{guide}\n\nUtterances:\n{items}\n\n"
        f'Reply with ONLY a JSON array like [{{"i": 0, "intent": "..."}}] covering every index. Valid intents: {INTENTS}'
    )
    resp = client.messages.create(model=model, max_tokens=1500, messages=[{"role": "user", "content": prompt}])
    raw = "".join(b.text for b in resp.content if b.type == "text")
    arr = json.loads(raw[raw.find("[") : raw.rfind("]") + 1])
    out = {}
    for a in arr:
        if 0 <= a["i"] < len(batch) and a["intent"] in INTENTS:
            out[batch[a["i"]]["id"]] = a["intent"]
    return out


def cmd_check(model: str, batch_size: int) -> None:
    from anthropic import Anthropic
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    client = Anthropic()
    guide = (ROOT / "docs/label_guide.md").read_text(encoding="utf-8")
    recs = read_jsonl(SRC)
    labels: dict[str, str] = {r["id"]: r["haiku_intent"] for r in read_jsonl(LABELS)} if LABELS.exists() else {}
    todo = [r for r in recs if r["id"] not in labels]  # resumable
    for i in range(0, len(todo), batch_size):
        labels.update(ask_haiku(client, model, todo[i : i + batch_size], guide))
        print(f"  labelled {min(i + batch_size, len(todo))}/{len(todo)}")
    write_jsonl(LABELS, [{"id": k, "haiku_intent": v} for k, v in labels.items()])

    rows = [
        {"id": r["id"], "text": r["text"], "original_intent": r["intent"], "haiku_intent": labels[r["id"]], "decision": "", "fixed_intent": ""}
        for r in recs
        if r["id"] in labels and labels[r["id"]] != r["intent"]
    ]
    unlabelled = sum(1 for r in recs if r["id"] not in labels)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    checked = len(recs) - unlabelled
    stats = {"checked": checked, "disagreements": len(rows), "disagreement_rate": round(len(rows) / checked, 4) if checked else None, "unlabelled": unlabelled, "checker_model": model}
    (ROOT / "results/data_report").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/data_report/label_check.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Review {CSV_PATH}: set decision to keep / fix / drop (fix needs fixed_intent), then `make label-apply`.")


def cmd_apply() -> None:
    with CSV_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    blank = [r["id"] for r in rows if r["decision"].strip() not in {"keep", "fix", "drop"}]
    if blank:
        raise SystemExit(f"{len(blank)} disagreements have no valid decision (keep|fix|drop). Review every one first.")
    decisions = {r["id"]: r for r in rows}
    out, counts = [], {"keep": 0, "fix": 0, "drop": 0}
    for rec in read_jsonl(SRC):
        d = decisions.get(rec["id"])
        if d is None or d["decision"] == "keep":
            out.append(rec)
            counts["keep"] += d is not None
        elif d["decision"] == "fix":
            if d["fixed_intent"] not in INTENTS:
                raise SystemExit(f"row {d['id']}: fixed_intent '{d['fixed_intent']}' is not a valid intent")
            out.append(normalize_record({**rec, "intent": d["fixed_intent"]}, "synthetic"))
            counts["fix"] += 1
        else:
            counts["drop"] += 1
    write_jsonl(ROOT / "data/clean/synthetic_checked.jsonl", out)
    p = ROOT / "results/data_report/label_check.json"
    stats = json.loads(p.read_text()) if p.exists() else {}
    stats["review_outcome"] = counts
    p.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"applied: {counts}; wrote {len(out)} records to data/clean/synthetic_checked.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--batch-size", type=int, default=10)
    args = ap.parse_args()
    cmd_apply() if args.apply else cmd_check(args.model, args.batch_size)


if __name__ == "__main__":
    main()
