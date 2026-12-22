"""Publish to Hugging Face. Prints the plan (dry run) unless you pass --yes: uploads are public and hard to undo.

    python -m src.publish --user <hf-username>                 # dry run: writes the cards to results/publish_stage/
    python -m src.publish --user <hf-username> --yes           # upload
Real-ish examples from friends are NEVER uploaded unless you pass --include-realish (only if they agreed).
Every number in the cards is read from results/ files (data report, comparison), never typed by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.common import ROOT, SYSTEM_PROMPT, read_jsonl, write_jsonl

STAGE = ROOT / "results/publish_stage"
REPORT = ROOT / "results/data_report"

MODEL_CARD = """---
license: apache-2.0
base_model: {base}
library_name: mlx
language: [hi, en]
tags: [mlx, lora, qlora, intent-classification, slot-filling, hinglish, hindi]
---
# Samjho - Hinglish call-intent model ({variant})

Fine-tuned (LoRA on a 4-bit base, i.e. QLoRA, with MLX on a 16 GB Mac) to read one speech-to-text utterance from an Indian
online-store support call (Hinglish, Hindi or English) and return JSON: `{{"intent", "slots", "language"}}`.
Handoff to a human is a code rule on the intent, not a model output.

- **Base model:** `{base}` (Apache-2.0)
- **Intended use:** 12 fixed intents, one domain (an online store's support line). Not a general assistant.
- **Training data:** {data_note} Dataset: [{user}/samjho-intents](https://huggingface.co/datasets/{user}/samjho-intents)
- **Limitations:** synthetic-heavy training data with labels checked by a second model (not by people), no real caller data,
  12 fixed intents, one domain. The test set is small (278), so differences of a few points are noise.
- **Code:** https://github.com/{user}/LLM

{run_it}

## Results (locked 278-example test set)
{comparison}
"""

RUN_MLX = """## Run it
```python
from mlx_lm import load, generate
model, tok = load("{user}/samjho-1.5b")
msgs = [{{"role": "system", "content": {system!r}}}, {{"role": "user", "content": "mera refund abhi tak nahi aaya"}}]
print(generate(model, tok, prompt=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), max_tokens=120))
```
The system prompt must be exactly the one above (it is the one used in training)."""

RUN_GGUF = """## Run it (CPU, llama.cpp)
```python
from llama_cpp import Llama
llm = Llama.from_pretrained("{user}/samjho-1.5b-gguf", "samjho-1.5b-q4_k_m.gguf", n_ctx=512, verbose=False)
msgs = [{{"role": "system", "content": {system!r}}}, {{"role": "user", "content": "mera refund abhi tak nahi aaya"}}]
print(llm.create_chat_completion(msgs, temperature=0, max_tokens=120)["choices"][0]["message"]["content"])
```
Q4_K_M quantization of the fused model. Its own test score is the `*_gguf_q4km` row below."""

ADAPTER_CARD = """---
license: apache-2.0
base_model: {base}
library_name: mlx
tags: [mlx, lora, peft]
---
# Samjho LoRA adapter

LoRA adapter (rank {rank}, {layers} layers, checkpoint with the lowest validation loss) for `{base}`.
Fused version: [{user}/samjho-1.5b](https://huggingface.co/{user}/samjho-1.5b). Code: https://github.com/{user}/LLM

```python
from mlx_lm import load
model, tok = load("{base}", adapter_path="<this repo, downloaded>")
```
"""

DATA_CARD = """---
license: cc-by-4.0
language: [hi, en]
task_categories: [text-classification]
pretty_name: Samjho call-intent dataset
---
# Samjho call-intent dataset

Utterances for 12 customer-support intents of an Indian online store, mixed Hinglish (Roman script), Hindi (Devanagari)
and English, each labelled with `intent`, `slots` (order_id, amount, payment_method, time_reference) and `language`.

**Size:** {n_train} train / {n_valid} validation. Sources (train): {sources_train}. The locked test set is **not** included.

**How it was made**
1. 200 seed examples, written by an AI assistant and labelled against the project's label guide (`docs/label_guide.md`).
2. Synthetic examples generated locally with Qwen2.5-3B-Instruct (4-bit, MLX) using persona / mood / noise controls,
   schema-validated, slot values required to appear in the text. {raw_synthetic} generated.
3. Cleaning: exact and near-duplicate removal (char-3-gram Jaccard > 0.9) and removal of copies of seed examples
   ({clean_kept} kept).
4. Label check: a second, larger local model ({checker}) re-labelled every synthetic example without seeing our label.
   {disagree} disagreed and were dropped automatically; examples it could not label were dropped too. This is
   model-vs-model agreement, **not human review**.
5. Leak check: anything too similar to a test example (char-3-gram Jaccard >= 0.8) was removed ({leak_removed} removed).
6. Stratified split into train / validation{cap_note}.

No real caller data. Per-intent counts are in `counts.json`.
"""


def _json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text()) if p.exists() else {}


def data_facts() -> dict[str, Any]:
    counts, lc, merge, clean, split = (_json(REPORT / n) for n in ("counts.json", "label_check.json", "merge_stats.json", "clean_stats.json", "split_stats.json"))
    n_train = sum(1 for _ in read_jsonl(ROOT / "data/final/train_records.jsonl"))
    n_valid = sum(1 for _ in read_jsonl(ROOT / "data/final/valid_records.jsonl"))
    rate = lc.get("disagreement_rate")
    return {
        "n_train": n_train, "n_valid": n_valid,
        "sources_train": ", ".join(f"{k} {v}" for k, v in counts.get("sources", {}).get("train", {}).items()),
        "raw_synthetic": clean.get("raw_synthetic", "?"), "clean_kept": clean.get("kept", "?"),
        "checker": lc.get("checker_model", "?"),
        "disagree": f"{lc.get('disagreements', '?')} of {lc.get('checked', '?')} ({100 * rate:.0f}%)" if rate is not None else "?",
        "leak_removed": merge.get("leak_removed", "?"),
        "cap_note": f" (train capped at {split['max_per_intent']} per intent to limit class imbalance)" if split.get("max_per_intent") else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--base", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    ap.add_argument("--fused", default="models/samjho-1.5b")
    ap.add_argument("--gguf", default="models/samjho-1.5b-q4_k_m.gguf")
    ap.add_argument("--adapter", default="adapters/q15b_r8/best")
    ap.add_argument("--skip-gguf", action="store_true", help="leave the GGUF repo as it is (e.g. its file was not rebuilt from this model)")
    ap.add_argument("--include-realish", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    comp = ROOT / "results/comparison.md"
    comparison = comp.read_text().split("\n", 1)[1] if comp.exists() else "(run `make compare` first)"  # drop its H1
    facts = data_facts()
    data_note = (f"{facts['n_train']} train / {facts['n_valid']} validation examples: AI-written seeds + examples generated locally with "
                 f"Qwen2.5-3B, label-checked by {facts['checker']} (disagreements dropped). No real caller data.")
    cfg = _json(ROOT / args.adapter / "adapter_config.json")
    lora = cfg.get("lora_parameters", {})

    for d in ("model", "gguf", "adapter", "dataset"):
        (STAGE / d).mkdir(parents=True, exist_ok=True)
    fmt = {"base": args.base, "user": args.user, "comparison": comparison, "data_note": data_note}
    (STAGE / "model/README.md").write_text(MODEL_CARD.format(**fmt, variant="MLX, fused 4-bit", run_it=RUN_MLX.format(user=args.user, system=SYSTEM_PROMPT)), encoding="utf-8")
    (STAGE / "gguf/README.md").write_text(
        MODEL_CARD.format(**fmt, variant="GGUF Q4_K_M", run_it=RUN_GGUF.format(user=args.user, system=SYSTEM_PROMPT)).replace("library_name: mlx", "library_name: gguf"),
        encoding="utf-8")
    (STAGE / "adapter/README.md").write_text(ADAPTER_CARD.format(base=args.base, user=args.user, rank=lora.get("rank", "?"), layers=cfg.get("num_layers", "?")), encoding="utf-8")
    (STAGE / "dataset/README.md").write_text(DATA_CARD.format(**facts), encoding="utf-8")
    for name in ("train", "valid"):
        rows = read_jsonl(ROOT / f"data/final/{name}_records.jsonl")
        if not args.include_realish:
            rows = [r for r in rows if r["source"] != "realish"]
        write_jsonl(STAGE / f"dataset/{name}.jsonl", rows)
    if (REPORT / "counts.json").exists():
        (STAGE / "dataset/counts.json").write_text((REPORT / "counts.json").read_text(), encoding="utf-8")

    uploads = [  # (repo, kind, [(local file or folder, path in repo)])
        (f"{args.user}/samjho-1.5b", "model", [(ROOT / args.fused, ""), (STAGE / "model/README.md", "README.md")]),
        (f"{args.user}/samjho-1.5b-gguf", "model", [(ROOT / args.gguf, Path(args.gguf).name), (STAGE / "gguf/README.md", "README.md")]),
        (f"{args.user}/samjho-1.5b-lora", "model", [(ROOT / args.adapter, ""), (STAGE / "adapter/README.md", "README.md")]),
        (f"{args.user}/samjho-intents", "dataset", [(STAGE / "dataset", "")]),
    ]
    if args.skip_gguf:
        uploads = [u for u in uploads if not u[0].endswith("-gguf")]
    print(json.dumps({repo: [str(Path(p).relative_to(ROOT)) for p, _ in items] for repo, _, items in uploads}, indent=2))
    missing = [str(p) for _, _, items in uploads for p, _ in items if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    if not args.yes:
        print(f"DRY RUN. Cards written to {STAGE.relative_to(ROOT)}/. Add --yes to upload publicly.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    for repo, kind, items in uploads:
        api.create_repo(repo, repo_type=kind, exist_ok=True)
        for local, in_repo in items:
            local = Path(local)
            if local.is_dir():
                api.upload_folder(folder_path=str(local), repo_id=repo, repo_type=kind, commit_message="Samjho: update")
            else:
                api.upload_file(path_or_fileobj=str(local), path_in_repo=in_repo, repo_id=repo, repo_type=kind, commit_message="Samjho: update")
        print("uploaded", f"https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo}")


if __name__ == "__main__":
    main()
