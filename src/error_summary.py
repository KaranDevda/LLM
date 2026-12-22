"""Count the hand-assigned cause tags of a run's errors (SOP Phase 5 error analysis).

    python -m src.error_summary --run <run>

Input: results/<run>/error_tags.csv, a copy of error_review.csv (one row per wrong intent, wrong slots or invalid
output on the test set) where every row's `cause_tag` was filled in by reading the utterance:
  unclear_label | two_intents | slot_format | hindi_weakness | transcription_noise | model_mistake
Writes results/<run>/error_tag_counts.json and prints a markdown table for docs/error_analysis.md.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import pandas as pd

from src.common import ROOT

TAGS = ["unclear_label", "two_intents", "slot_format", "hindi_weakness", "transcription_noise", "model_mistake"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run_dir = ROOT / "results" / args.run
    df = pd.read_csv(run_dir / "error_tags.csv", dtype=str).fillna("")
    review = pd.read_csv(run_dir / "error_review.csv", dtype=str).fillna("")
    if set(df["id"]) != set(review["id"]):
        raise SystemExit("error_tags.csv does not cover exactly the rows of error_review.csv (re-copy and re-tag)")
    bad = df[~df["cause_tag"].isin(TAGS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows have no valid cause_tag: {bad['id'].tolist()[:10]}")
    kind = df.apply(lambda r: "invalid_output" if r["error"] else ("wrong_intent" if r["gold_intent"] != r["pred_intent"] else "slots_only"), axis=1)
    counts = {
        "run": args.run, "n_error_rows": len(df), "by_cause": dict(Counter(df["cause_tag"]).most_common()),
        "by_kind": dict(Counter(kind).most_common()), "by_language": dict(Counter(df["language"]).most_common()),
        "cause_by_language": {lang: dict(Counter(g["cause_tag"]).most_common()) for lang, g in df.groupby("language")},
    }
    (run_dir / "error_tag_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(f"| cause | count | share |\n|---|---|---|")
    for tag, n in counts["by_cause"].items():
        print(f"| {tag} | {n} | {100 * n / len(df):.0f}% |")
    print(f"\n{len(df)} error rows; by kind: {counts['by_kind']}; by language: {counts['by_language']}")


if __name__ == "__main__":
    main()
