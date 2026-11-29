"""Publish to Hugging Face. Prints the plan (dry run) unless you pass --yes: uploads are public and hard to undo.

    python -m src.publish --user <hf-username>                 # dry run
    python -m src.publish --user <hf-username> --yes           # upload
Real-ish examples from friends are NEVER uploaded unless you pass --include-realish (only if they agreed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.common import ROOT, read_jsonl, write_jsonl

MODEL_CARD = """---
license: apache-2.0
base_model: {base}
library_name: mlx
tags: [mlx, lora, intent-classification, hinglish, hindi]
---
# Samjho - Hinglish call-intent model

Fine-tuned (LoRA, 4-bit base) to read a speech-to-text utterance (Hinglish / Hindi / English) from an Indian
online-store support call and return JSON: `{{"intent", "slots", "language"}}`. Handoff-to-human is a code rule, not a model output.

- **Base model:** `{base}` (check its license before reuse)
- **Intended use:** 12 fixed intents, one domain. Not a general assistant.
- **Training data:** {data_note}
- **Limitations:** synthetic-heavy training data, 12 fixed intents, one domain, transcription noise.

## Run it
```python
from mlx_lm import load, generate
model, tok = load("{user}/samjho-1.5b")
msgs = [{{"role": "system", "content": "Extract intent and slots from the caller utterance. Reply with JSON only."}}, {{"role": "user", "content": "mera refund abhi tak nahi aaya"}}]
print(generate(model, tok, prompt=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), max_tokens=120))
```

## Results
{comparison}
"""

DATA_CARD = """---
license: cc-by-4.0
language: [hi, en]
task_categories: [text-classification]
---
# Samjho call-intent dataset

Utterances for 12 customer-support intents, mixed Hinglish (Roman), Hindi (Devanagari) and English.
**How it was made:** ~200 hand-written seed examples (written by an AI assistant, labelled against `docs/label_guide.md`) plus examples
generated locally with Qwen2.5-3B-Instruct (4-bit, MLX) using persona/mood/noise controls, schema-validated, with slot values required to
appear in the text, exact + near-duplicate removal (char-3-gram Jaccard > 0.9), blind re-labelling by Qwen2.5-7B-Instruct where every
disagreement (42%) was dropped automatically (model-vs-model agreement, **not human review**), and a leak check against the frozen
test set (not included here). Small: 338 train / 48 validation. Five intents have seed examples only. No real caller data.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--base", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    ap.add_argument("--fused", default="models/samjho-1.5b")
    ap.add_argument("--adapter", default="adapters/q15b_r8/best")
    ap.add_argument("--include-realish", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    stage = ROOT / "results/publish_stage"
    comp = ROOT / "results/comparison.md"
    comparison = comp.read_text() if comp.exists() else "(run `make compare` first)"
    (stage / "model").mkdir(parents=True, exist_ok=True)
    (stage / "model/README.md").write_text(MODEL_CARD.format(base=args.base, user=args.user, comparison=comparison, data_note="338 train / 48 valid: AI-written seeds + locally generated (Qwen2.5-3B) examples, label-checked by Qwen2.5-7B; see the dataset repo. No real caller data."), encoding="utf-8")
    (stage / "dataset").mkdir(parents=True, exist_ok=True)
    (stage / "dataset/README.md").write_text(DATA_CARD, encoding="utf-8")
    for name in ("train", "valid"):
        rows = read_jsonl(ROOT / f"data/final/{name}_records.jsonl")
        if not args.include_realish:
            rows = [r for r in rows if r["source"] != "realish"]
        write_jsonl(stage / f"dataset/{name}.jsonl", rows)

    plan = {
        "model repo": f"{args.user}/samjho-1.5b <- {args.fused} (+ README)",
        "adapter repo": f"{args.user}/samjho-1.5b-lora <- {args.adapter}",
        "dataset repo": f"{args.user}/samjho-intents <- {stage / 'dataset'}",
    }
    print(json.dumps(plan, indent=2))
    if not args.yes:
        print("DRY RUN. Add --yes to upload publicly.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    for repo, folder, kind in (
        (f"{args.user}/samjho-1.5b", ROOT / args.fused, "model"),
        (f"{args.user}/samjho-1.5b-lora", ROOT / args.adapter, "model"),
        (f"{args.user}/samjho-intents", stage / "dataset", "dataset"),
    ):
        api.create_repo(repo, repo_type=kind, exist_ok=True)
        api.upload_folder(folder_path=str(folder), repo_id=repo, repo_type=kind)
        if repo.endswith("samjho-1.5b"):
            api.upload_file(path_or_fileobj=str(stage / "model/README.md"), path_in_repo="README.md", repo_id=repo, repo_type="model")
        print("uploaded", repo)


if __name__ == "__main__":
    main()
