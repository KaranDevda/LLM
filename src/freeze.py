"""Build and lock the test set.

data/test/ holds parts: handwritten.jsonl, realish.jsonl (friends, with consent), synthetic_verified.jsonl.

    python -m src.freeze --merge   # validate + merge parts -> data/test/test.jsonl
    python -m src.freeze --lock    # write data/test/test.sha256; later changes are detected
"""
from __future__ import annotations

import argparse

from src.common import ROOT, TEST_HASH, TEST_PATH, load_records, sha256_file, write_jsonl

PARTS = {  # file -> source tag used for the real-ish vs synthetic comparison
    "handwritten.jsonl": "handwritten",
    "realish.jsonl": "realish",
    "synthetic_verified.jsonl": "synthetic_verified",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-merge even though the test set is locked")
    args = ap.parse_args()

    if args.merge:
        if TEST_HASH.exists() and not args.force:
            raise SystemExit("Test set is locked. Refusing to rebuild (use --force only if you really mean it).")
        rows, seen = [], set()
        for fname, source in PARTS.items():
            p = ROOT / "data/test" / fname
            if not p.exists():
                continue
            for r in load_records(p, source):
                if r["id"] not in seen:
                    seen.add(r["id"])
                    rows.append(r)
        n = write_jsonl(TEST_PATH, rows)
        print(f"wrote {n} test examples to {TEST_PATH.relative_to(ROOT)} (SOP target: ~600; hand-verify every label)")
        if TEST_HASH.exists():
            TEST_HASH.unlink()
    if args.lock:
        if not TEST_PATH.exists():
            raise SystemExit("run --merge first")
        TEST_HASH.write_text(f"{sha256_file(TEST_PATH)}  test.jsonl\n")
        print(f"locked: {TEST_HASH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
