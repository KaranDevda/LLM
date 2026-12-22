"""Split the cleaned pool (stratified) and write MLX chat-format train.jsonl / valid.jsonl.

    python -m src.format_mlx [--valid-frac 0.12] [--subsets 500 1500 3000]

The test set is built and frozen separately (src.freeze); the pool has already been leak-filtered against it.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from typing import Any

from src.common import ROOT, TEST_PATH, chat_example, gold_output, read_jsonl, verify_test_frozen, write_jsonl


def stratified_split(pool: list[dict[str, Any]], valid_frac: float, seed: int) -> tuple[list, list]:
    rng = random.Random(seed)
    by_intent: dict[str, list] = defaultdict(list)
    for r in sorted(pool, key=lambda x: x["id"]):
        by_intent[r["intent"]].append(r)
    train, valid = [], []
    for rows in by_intent.values():
        rng.shuffle(rows)
        n_valid = max(1, round(len(rows) * valid_frac)) if len(rows) > 1 else 0
        valid += rows[:n_valid]
        train += rows[n_valid:]
    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def stratified_subset(train: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Proportional per-intent sample of n examples (keeps every intent present)."""
    rng = random.Random(seed)
    by_intent: dict[str, list] = defaultdict(list)
    for r in train:
        by_intent[r["intent"]].append(r)
    out = []
    for rows in by_intent.values():
        k = max(1, round(n * len(rows) / len(train)))
        out += rng.sample(rows, min(k, len(rows)))
    rng.shuffle(out)
    return out[:n]


def to_chat(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [chat_example(r["text"], gold_output(r)) for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(ROOT / "data/clean/pool.jsonl"))
    ap.add_argument("--valid-frac", type=float, default=0.12)
    ap.add_argument("--subsets", type=int, nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-per-intent", type=int, default=0, help="cap train examples per intent (0 = no cap) to limit class imbalance")
    args = ap.parse_args()

    if TEST_PATH.exists():
        verify_test_frozen()
    pool = read_jsonl(args.pool)
    train, valid = stratified_split(pool, args.valid_frac, args.seed)
    if args.max_per_intent:
        seen: dict[str, int] = defaultdict(int)
        capped = []
        for r in train:  # train is already shuffled, so the cap drops a random subset
            seen[r["intent"]] += 1
            if seen[r["intent"]] <= args.max_per_intent:
                capped.append(r)
        print(f"capped train {len(train)} -> {len(capped)} (max {args.max_per_intent} per intent)")
        train = capped
    out = ROOT / "data/final"
    write_jsonl(out / "train.jsonl", to_chat(train))
    write_jsonl(out / "valid.jsonl", to_chat(valid))
    write_jsonl(out / "train_records.jsonl", train)  # traceability: ids + source for every training example
    write_jsonl(out / "valid_records.jsonl", valid)
    print(f"train={len(train)} valid={len(valid)} -> {out.relative_to(ROOT)}")
    split_stats = {"train": len(train), "valid": len(valid), "valid_frac": args.valid_frac, "max_per_intent": args.max_per_intent or None,
                   "seed": args.seed, "subsets": {}}

    for n in args.subsets:
        d = ROOT / f"data/final_n{n}"
        if n >= len(train):
            print(f"  skip subset {n}: only {len(train)} training examples")
            shutil.rmtree(d, ignore_errors=True)
            continue
        sub = stratified_subset(train, n, args.seed)
        write_jsonl(d / "train.jsonl", to_chat(sub))
        shutil.copy(out / "valid.jsonl", d / "valid.jsonl")
        split_stats["subsets"][n] = len(sub)
        print(f"  subset {n} -> {d.relative_to(ROOT)} ({len(sub)} examples)")
    rep = ROOT / "results/data_report"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "split_stats.json").write_text(json.dumps(split_stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
