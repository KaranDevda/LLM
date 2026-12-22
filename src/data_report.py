"""Dataset report: counts per intent/language/split, label-check disagreement rate, 10 random examples per split."""
from __future__ import annotations

import json
import random
from collections import Counter
from typing import Any

import pandas as pd

from src.common import INTENTS, LANGUAGES, ROOT, TEST_PATH, load_chat_dataset, read_jsonl

OUT = ROOT / "results/data_report"


def md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    return "\n".join(lines)


def main() -> None:
    splits: dict[str, list[dict[str, Any]]] = {}
    for name in ("train", "valid"):
        p = ROOT / f"data/final/{name}.jsonl"
        if p.exists():
            splits[name] = [{"text": t, **o} for t, o in load_chat_dataset(p)]
    if TEST_PATH.exists():
        splits["test"] = read_jsonl(TEST_PATH)
    if not splits:
        raise SystemExit("No data yet. Run `make data` first.")

    intent_df = pd.DataFrame({s: Counter(r["intent"] for r in rows) for s, rows in splits.items()}).reindex(INTENTS).fillna(0).astype(int)
    intent_df.index.name = "intent"
    lang_df = pd.DataFrame({s: Counter(r["language"] for r in rows) for s, rows in splits.items()}).reindex(LANGUAGES).fillna(0).astype(int)
    lang_df.index.name = "language"
    lang_share = (lang_df / lang_df.sum() * 100).round(1)
    lang_share.index.name = "language (% of split)"

    sources: dict[str, Any] = {}
    for name in ("train", "valid"):
        p = ROOT / f"data/final/{name}_records.jsonl"
        if p.exists():
            sources[name] = dict(Counter(r["source"] for r in read_jsonl(p)))
    if "test" in splits:
        sources["test"] = dict(Counter(r["source"] for r in splits["test"]))

    lc_path = OUT / "label_check.json"
    label_check = json.loads(lc_path.read_text()) if lc_path.exists() else None
    merge_path = OUT / "merge_stats.json"
    merge_stats = json.loads(merge_path.read_text()) if merge_path.exists() else None
    split_path = OUT / "split_stats.json"
    split_stats = json.loads(split_path.read_text()) if split_path.exists() else None

    rng = random.Random(0)
    md = ["# Dataset report", "", "## Counts per intent and split", md_table(intent_df), "", "## Counts per language and split",
          md_table(lang_df), "", md_table(lang_share), "", "## Sources", "```", json.dumps(sources, indent=2), "```", ""]
    md += ["## Label check (blind re-label by a second, larger local model; disagreements dropped)", "```", json.dumps(label_check, indent=2) if label_check else "not run yet", "```", ""]
    md += ["## Leak check / cleaning", "```", json.dumps(merge_stats, indent=2) if merge_stats else "not run yet", "```", ""]
    md += ["## Split (stratified; FT4 subsets)", "```", json.dumps(split_stats, indent=2) if split_stats else "not run yet", "```", ""]
    for s, rows in splits.items():
        md += [f"## 10 random examples: {s}", ""]
        for r in rng.sample(rows, min(10, len(rows))):
            md.append(f"- `{r['intent']}` ({r['language']}): {r['text']}")
        md.append("")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "counts.json").write_text(
        json.dumps({"per_intent": intent_df.to_dict(), "per_language": lang_df.to_dict(), "sources": sources}, indent=2), encoding="utf-8"
    )
    print(md_table(intent_df))
    print(f"\nwrote {OUT.relative_to(ROOT)}/report.md")


if __name__ == "__main__":
    main()
