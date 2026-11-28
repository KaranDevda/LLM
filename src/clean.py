"""Clean the data.

    python -m src.clean dedupe   # synthetic: schema check, exact + near-dup (char 3-gram Jaccard > 0.9), drop seed copies
    python -m src.clean merge    # seed + checked synthetic -> pool; dedupe; leak-check against data/test
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.common import (
    ROOT,
    TEST_PATH,
    INTENTS,
    jaccard,
    load_records,
    normalize_record,
    norm_text,
    read_jsonl,
    shingles,
    verify_test_frozen,
    write_jsonl,
)

NEAR_DUP = 0.9  # within train/valid and vs seed
LEAK = 0.8  # vs test: stricter, because leakage inflates results
MIN_PER_INTENT = 150
STATS_DIR = ROOT / "results/data_report"


def dedupe(
    records: list[dict[str, Any]], reference: list[dict[str, Any]] | None = None, threshold: float = NEAR_DUP
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Drop exact duplicates, near-duplicates, and (if reference given) near-copies of reference items.

    Returns (kept, [(dropped_record, reason)]). Deterministic: records are processed sorted by id.
    """
    ref_sh = [shingles(r["text"]) for r in (reference or [])]
    ref_norm = {norm_text(r["text"]) for r in (reference or [])}
    kept: list[dict[str, Any]] = []
    kept_sh: list[frozenset[str]] = []
    seen: set[str] = set()
    dropped: list[tuple[dict[str, Any], str]] = []

    def near(sh: frozenset[str], pool: list[frozenset[str]]) -> bool:
        for other in pool:
            lo, hi = sorted((len(sh), len(other)))
            if hi and lo / hi < threshold:  # jaccard <= lo/hi, so it cannot reach the threshold
                continue
            if jaccard(sh, other) > threshold:
                return True
        return False

    for r in sorted(records, key=lambda x: x["id"]):
        key = norm_text(r["text"])
        sh = shingles(r["text"])
        if key in ref_norm or near(sh, ref_sh):
            dropped.append((r, "copies_reference"))
        elif key in seen:
            dropped.append((r, "exact_duplicate"))
        elif near(sh, kept_sh):
            dropped.append((r, "near_duplicate"))
        else:
            kept.append(r)
            kept_sh.append(sh)
            seen.add(key)
    return kept, dropped


def leak_filter(
    records: list[dict[str, Any]], test: list[dict[str, Any]], threshold: float = LEAK
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove anything too similar to a test example. Returns (kept, removed)."""
    test_sh = [shingles(t["text"]) for t in test]
    test_norm = {norm_text(t["text"]) for t in test}
    kept, removed = [], []
    for r in records:
        sh = shingles(r["text"])
        if norm_text(r["text"]) in test_norm or any(jaccard(sh, t) >= threshold for t in test_sh):
            removed.append(r)
        else:
            kept.append(r)
    return kept, removed


def _load_synthetic() -> tuple[list[dict[str, Any]], int]:
    recs, bad = [], 0
    for p in sorted((ROOT / "data/synthetic").glob("*.jsonl")):
        for row in read_jsonl(p):
            try:
                recs.append(normalize_record(row, "synthetic"))
            except Exception:
                bad += 1
    return recs, bad


def _save_stats(name: str, stats: dict[str, Any]) -> None:
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    (STATS_DIR / name).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_dedupe() -> None:
    seed = load_records(ROOT / "data/seed/seed.jsonl", "seed")
    syn, bad = _load_synthetic()
    kept, dropped = dedupe(syn, reference=seed)
    write_jsonl(ROOT / "data/clean/synthetic_clean.jsonl", kept)
    reasons = Counter(r for _, r in dropped)
    stats = {"raw_synthetic": len(syn), "schema_invalid": bad, "kept": len(kept), "dropped": dict(reasons)}
    _save_stats("clean_stats.json", stats)
    print(json.dumps(stats, indent=2))
    print("next: make label-check")


def cmd_merge() -> None:
    seed = load_records(ROOT / "data/seed/seed.jsonl", "seed")
    checked = ROOT / "data/clean/synthetic_checked.jsonl"
    if checked.exists():
        syn = read_jsonl(checked)
    else:
        print("WARNING: no data/clean/synthetic_checked.jsonl (label check not applied); using synthetic_clean.jsonl if present")
        sc = ROOT / "data/clean/synthetic_clean.jsonl"
        syn = read_jsonl(sc) if sc.exists() else []
    pool, dropped = dedupe(seed + syn)
    stats: dict[str, Any] = {"before": len(seed) + len(syn), "after_dedupe": len(pool), "dedupe_dropped": dict(Counter(r for _, r in dropped))}

    if TEST_PATH.exists():
        verify_test_frozen()
        pool, removed = leak_filter(pool, read_jsonl(TEST_PATH))
        stats["leak_removed"] = len(removed)
        # prove it: after filtering, nothing should be similar to the test set
        assert not leak_filter(pool, read_jsonl(TEST_PATH))[1], "leak check failed"
        stats["leak_check_clean"] = True
    else:
        print("WARNING: data/test/test.jsonl missing - no leak check possible (run `make freeze-test`).")
        stats["leak_check_clean"] = None

    per_intent = Counter(r["intent"] for r in pool)
    stats["per_intent"] = {i: per_intent.get(i, 0) for i in INTENTS}
    low = {i: n for i, n in stats["per_intent"].items() if n < MIN_PER_INTENT}
    stats["intents_below_min_for_train"] = low
    write_jsonl(ROOT / "data/clean/pool.jsonl", pool)
    _save_stats("merge_stats.json", stats)
    print(json.dumps(stats, indent=2))
    if low:
        print(f"NOTE: {len(low)} intents have < {MIN_PER_INTENT} examples in the pool (train will have fewer). Generate more data.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dedupe", "merge"])
    args = ap.parse_args()
    {"dedupe": cmd_dedupe, "merge": cmd_merge}[args.cmd]()


if __name__ == "__main__":
    main()
