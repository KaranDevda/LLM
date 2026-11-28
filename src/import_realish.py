"""Convert the CSV you collect from friends/family (with their consent, personal details stripped)
into data/test/realish.jsonl. You label it yourself using docs/label_guide.md.

CSV columns: text,intent,language,order_id,amount,payment_method,time_reference   (slots may be blank)

    python -m src.import_realish path/to/realish.csv
"""
from __future__ import annotations

import csv
import sys

from src.common import ROOT, TEST_HASH, normalize_record, write_jsonl


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    if TEST_HASH.exists():
        raise SystemExit("Test set is locked; cannot add examples.")
    rows = []
    with open(sys.argv[1], newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            slots = {}
            for k in ("order_id", "payment_method", "time_reference"):
                if (r.get(k) or "").strip():
                    slots[k] = r[k].strip()
            if (r.get("amount") or "").strip():
                slots["amount"] = float(r["amount"]) if "." in r["amount"] else int(r["amount"])
            try:
                rows.append(normalize_record({"text": r["text"], "intent": r["intent"].strip(), "language": r["language"].strip(), "slots": slots}, "realish"))
            except Exception as e:
                raise SystemExit(f"line {i}: {e}")
    n = write_jsonl(ROOT / "data/test/realish.jsonl", rows)
    print(f"wrote {n} examples -> data/test/realish.jsonl. Now run `make freeze-test`.")


if __name__ == "__main__":
    main()
