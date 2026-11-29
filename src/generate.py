"""Synthetic data with Claude: per-intent batches with explicit variety controls.

Each batch gives the model one spec per utterance (persona, mood, length, noise, slot hint, code-mix),
5 seed examples of that intent as style anchors, and the label guide. Output is validated against the schema.

    uv run python -m src.generate --per-intent 300            # 12 intents x 300
    uv run python -m src.generate --hard --hard-per-pair 40   # near-miss + two-intent examples
    uv run python -m src.generate --dry-run                   # show plan + one prompt, no API call
"""
from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.common import (
    INTENTS,
    ROOT,
    has_devanagari,
    load_records,
    normalize_record,
    write_jsonl,
)
from src.prompts import INTENT_BRIEF, SLOT_RULES

PERSONAS = [
    "college student", "shopkeeper", "elderly caller", "homemaker", "working professional in a hurry",
    "first-time online shopper", "small-town customer", "teenager", "caller on a bad phone network",
]
MOODS = ["calm", "angry", "confused", "impatient", "polite", "worried"]
LENGTHS = ["very short (3-6 words)", "short (7-12 words)", "medium (13-22 words)"]
NOISES = [
    "clean speech-to-text", "a couple of speech-to-text mistakes",
    "spelling variants like nahi/nhi/nai", "filler words (haan, matlab, bhaiya, arre) and a repeated word",
    "no punctuation, run-on",
]
CODEMIX = [
    "light (mostly Hindi words in Roman script, few English words)",
    "medium (balanced Hindi and English)",
    "heavy English nouns with Hindi grammar",
]
SLOT_HINTS = [
    "include an order id", "include an amount in rupees", "include a payment method",
    "include a time reference", "no slots at all", "no slots at all", "include two slots",
]
NO_SLOT_INTENTS = {"greeting_smalltalk", "out_of_scope"}
LANG_CYCLE = ["hinglish", "hinglish", "hindi", "english"]  # ~50/25/25
HARD_PAIRS = [
    ("refund_status", "complaint"), ("cancel_order", "return_request"), ("payment_issue", "refund_status"),
    ("order_status", "complaint"), ("update_details", "cancel_order"), ("talk_to_human", "complaint"),
    ("product_query", "return_request"), ("callback_request", "talk_to_human"),
]
LANG_DESC = {
    "hinglish": "Hinglish: Hindi + English written in Roman script",
    "hindi": "Hindi written in Devanagari script",
    "english": "plain English (Indian speaker)",
}


def make_specs(intent: str, language: str, n: int, rng: random.Random) -> list[dict[str, str]]:
    specs = []
    for _ in range(n):
        spec = {
            "persona": rng.choice(PERSONAS), "mood": rng.choice(MOODS), "length": rng.choice(LENGTHS),
            "noise": rng.choice(NOISES),
            "slots": "no slots at all" if intent in NO_SLOT_INTENTS else rng.choice(SLOT_HINTS),
        }
        if language == "hinglish":
            spec["code_mix"] = rng.choice(CODEMIX)
        specs.append(spec)
    return specs


def build_prompt(intents: list[str], language: str, specs: list[dict], anchors: list[dict], guide: str, hard: bool) -> str:
    defs = "\n".join(f"- {i}: {INTENT_BRIEF[i]}" for i in intents)
    anchor_lines = "\n".join(
        json.dumps({"text": a["text"], "intent": a["intent"], "slots": {k: v for k, v in a["slots"].items() if v is not None}, "language": a["language"]}, ensure_ascii=False)
        for a in anchors
    )
    if hard:
        task = (
            f"Write {len(specs)} HARD utterances that sit on the boundary between these intents: {', '.join(intents)}. "
            "Alternate between near-miss pairs (look similar, different label) and utterances containing two intents. "
            "Label each with the label guide's rules (for two intents, the one the caller needs solved first). "
            'Each output object needs an "intent" field.'
        )
    else:
        task = f"Write {len(specs)} different caller utterances whose intent is `{intents[0]}`."
    return f"""You are generating training data for a call-intent classifier for an Indian online store.
Utterances are speech-to-text output: lowercase, little punctuation, natural spoken style.

{task}
Language: {LANG_DESC[language]}.

Label guide (follow it exactly):
{guide}

{SLOT_RULES}

Intents involved:
{defs}

Style anchors (real examples, do NOT copy them):
{anchor_lines}

Write exactly one utterance per spec, in order. Specs:
{json.dumps(specs, ensure_ascii=False, indent=1)}

Reply with ONLY a JSON array of {len(specs)} objects: {{"text": str, "slots": {{only non-null slots}}, "language": "{language}"{', "intent": str' if hard else ''}}}.
Every utterance must be distinct. No commentary."""


def slots_grounded(rec: dict) -> bool:
    """A small local model likes to invent slot values. Keep a record only if its slots really appear in the text."""
    t = rec["text"].lower()
    sl = rec["slots"]
    if sl.get("order_id") and sl["order_id"].lower() not in t:
        return False
    if sl.get("time_reference") and sl["time_reference"].lower() not in t:
        return False
    if sl.get("amount") is not None and str(int(sl["amount"])) not in t.replace(",", ""):
        return False
    return True


def parse_batch(raw: str, intents: list[str], language: str, hard: bool) -> tuple[list[dict], int]:
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1:
        return [], 0
    try:
        items = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return [], 0
    good, bad = [], 0
    for it in items:
        try:
            intent = it["intent"] if hard else intents[0]
            if intent not in intents:
                raise ValueError("intent outside requested set")
            rec = normalize_record({"text": it["text"], "intent": intent, "slots": it.get("slots") or {}, "language": language}, "synthetic")
            if has_devanagari(rec["text"]) != (language == "hindi"):
                raise ValueError("script does not match requested language")
            if not slots_grounded(rec):
                raise ValueError("slot value not found in text")
            good.append(rec)
        except Exception:
            bad += 1
    return good, bad


def run_batch(complete: Any, intents: list[str], language: str, n: int, seed_by_intent: dict, guide: str,
              hard: bool, rng_seed: int, out_dir: Path, tag: str) -> dict[str, Any]:
    rng = random.Random(rng_seed)
    specs = make_specs(intents[0], language, n, rng)
    pool = [r for i in intents for r in seed_by_intent[i]]
    anchors = rng.sample(pool, min(5, len(pool)))
    prompt = build_prompt(intents, language, specs, anchors, guide, hard)
    for attempt in range(3):
        try:
            raw = complete(prompt)
            recs, bad = parse_batch(raw, intents, language, hard)
            if recs:
                path = out_dir / f"{tag}_{language}_{uuid.uuid4().hex[:6]}.jsonl"
                write_jsonl(path, recs)
                return {"tag": tag, "language": language, "kept": len(recs), "rejected": bad}
        except Exception as e:  # network / rate-limit: back off and retry
            print(f"  retry {attempt + 1} for {tag}/{language}: {type(e).__name__}: {e}")
            time.sleep(2 * (attempt + 1))
    return {"tag": tag, "language": language, "kept": 0, "rejected": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["local", "anthropic"], default="local", help="local = free MLX model (default)")
    ap.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    ap.add_argument("--per-intent", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--intents", nargs="*", help="only these intents (resume a partial run)")
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--hard-per-pair", type=int, default=40)
    ap.add_argument("--workers", type=int, default=1, help="keep 1 for local MLX")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    seed = load_records(ROOT / "data/seed/seed.jsonl", "seed")
    seed_by_intent = {i: [r for r in seed if r["intent"] == i] for i in INTENTS}
    guide = (ROOT / "docs/label_guide.md").read_text(encoding="utf-8")
    out_dir = ROOT / "data/synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []  # (intents, language, n, tag)
    if args.hard:
        for a, b in HARD_PAIRS:
            n_batches = max(1, args.hard_per_pair // args.batch_size)
            for k in range(n_batches):
                jobs.append(([a, b], LANG_CYCLE[k % 4], args.batch_size, f"hard_{a}_{b}"))
    else:
        n_batches = max(1, args.per_intent // args.batch_size)
        for intent in (args.intents or INTENTS):
            for k in range(n_batches):
                jobs.append(([intent], LANG_CYCLE[k % 4], args.batch_size, intent))

    print(f"{len(jobs)} batches x {args.batch_size} = up to {len(jobs) * args.batch_size} examples with {args.model}")
    if args.dry_run:
        intents, lang, n, tag = jobs[0]
        rng = random.Random(args.seed)
        pool = [r for i in intents for r in seed_by_intent[i]]
        print(build_prompt(intents, lang, make_specs(intents[0], lang, n, rng), rng.sample(pool, 5), guide, args.hard))
        return

    if args.backend == "local":
        from src.local_llm import make_completer

        complete = make_completer(args.model)
    else:
        from anthropic import Anthropic
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        client = Anthropic()

        def complete(prompt: str) -> str:
            resp = client.messages.create(model=args.model, max_tokens=4000, messages=[{"role": "user", "content": prompt}])
            return "".join(b.text for b in resp.content if b.type == "text")

    kept = rejected = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(run_batch, complete, i, l, n, seed_by_intent, guide, args.hard, args.seed * 100003 + idx, out_dir, t)
            for idx, (i, l, n, t) in enumerate(jobs)
        ]
        for f in as_completed(futs):
            r = f.result()
            kept += r["kept"]
            rejected += r["rejected"]
            print(f"  {r['tag']:<40} {r['language']:<9} kept={r['kept']} rejected={r['rejected']}")
    print(f"done: kept={kept} rejected_by_schema={rejected}")


if __name__ == "__main__":
    main()
