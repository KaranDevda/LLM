# Samjho: a small LLM for Hinglish call intent (MLX LoRA on a Mac)

Fine-tune a 1.5B model (4-bit LoRA, MLX) to turn a speech-to-text utterance in Hinglish / Hindi / English into
`{"intent", "slots", "language"}`, then measure it against TF-IDF and the untrained small model on accuracy, speed and cost (100% free: local MLX models only, no paid API).
Plan: [docs/SOP.md](docs/SOP.md). Label definitions: [docs/label_guide.md](docs/label_guide.md). Decisions: [docs/decisions.md](docs/decisions.md).

## Results (frozen 278-example test set; every number is in `results/`)

| Model | Intent macro-F1 | Slot F1 | Valid JSON | Handoff recall | p50 latency |
|---|---|---|---|---|---|
| Majority class | 0.013 | 0.000 | 100% | 0% | n/a |
| TF-IDF + logistic regression | 0.845 | 0.770 | 100% | 92.8% | ~0 ms |
| Qwen2.5-1.5B few-shot (no training) | 0.783 | 0.671 | 91.4% | 66.7% | 1980 ms |
| **Fine-tuned 1.5B, LoRA r=8 (adapter)** | **0.891** | 0.763 | 99.3% | 95.7% | 937 ms |
| Same, fused into one 4-bit model | 0.877 | 0.763 | 98.2% | 95.7% | 512 ms |

**Headline:** LoRA fine-tuning lifts intent macro-F1 from 0.783 (few-shot) to 0.891 and handoff recall from 66.7% to 95.7%, on a laptop.
It does **not** beat TF-IDF on slot F1 (0.763 vs 0.770), and TF-IDF is far faster and close on intent (0.845 vs 0.891), so a classic model is a strong baseline.
By language (adapter): English 0.95, Hinglish 0.91, Hindi 0.81. With typos/dropped words, macro-F1 falls 0.852 -> 0.770 (50 examples).
Serving (fused model, FastAPI, 500 requests, one at a time): p50 496 ms, p95 545 ms, ~2 req/s, 1.08 GB peak MLX memory; 10/500 (2%) hit the safe fallback.
Full table and charts: [results/comparison.md](results/comparison.md). Decisions and caveats: [docs/decisions.md](docs/decisions.md).

## Pipeline

```
seed (hand-written) ─┐
synthetic (Claude) ──┼─ clean ─ Haiku label check ─ human review ─ pool ─ leak check ─ split ─ MLX chat format
test (hand/real-ish) ─ freeze + sha256 lock ───────────────────────────────┘
B0..B3 baselines ─┐
LoRA runs (FT1..6) ┴─ predict.py ─ evaluate.py ─ compare.py ─ fuse ─ serve (FastAPI) ─ publish
```

## Setup

```bash
brew install uv            # if missing
make setup                 # uv sync
cp .env.example .env       # add ANTHROPIC_API_KEY (set a monthly spend limit) and HF_TOKEN
make smoke                 # Phase 0: 4-bit model generates, prints tokens/sec + peak memory
make test                  # unit tests (no MLX / API needed)
```

Always run modules from the repo root: `uv run python -m src.<module>`.

## Workflow (what to run, in order)

| Step | Command | Notes |
|---|---|---|
| Seed + test parts | edit `data/seed/seed.jsonl`, `data/test/handwritten.jsonl` | ~300 seed (25/intent); starter files have 60 seed / 44 test |
| Real-ish test data | `python -m src.import_realish friends.csv` | consent, no personal details, you label it |
| Build test set | `make freeze-test` then **`make lock-test`** when final | target ~600, hand-verified |
| Generate | `python -m src.generate --dry-run`, then `make generate generate-hard` | costs API money |
| Clean | `make clean-data` | schema, dedupe, drop seed copies |
| Label check | `make label-check` → review `data/review/disagreements.csv` → `make label-apply` | every row needs keep/fix/drop |
| Dataset | `make data` | pool, leak check, split, MLX files, report in `results/data_report/` |
| Baselines | `make baseline` (B0, B1) · `make baseline-llm` (B2, B3) | |
| Train | `make dry-run` then `make train` · `make experiments` | logs, loss plot, best-val checkpoint |
| Evaluate | `make eval RUN=ft1_q15b_r8` · `make robustness` · `make compare` | |
| Fuse + serve | `make fuse` · `make eval-fused` · `make serve` · `make loadtest` | |
| Publish | `make publish ARGS="--user <you>"` (dry run) | `--yes` uploads publicly |

## Layout

See [docs/SOP.md](docs/SOP.md) (repository structure). Code: `src/` (generate, clean, label_check, freeze, format_mlx, data_report, predict, evaluate, compare, train, serve, load_test, publish, baselines/). Configs: `configs/schema.py`, `configs/train/*.yaml`, `configs/pricing.json`.

## Honest status

- **Small data:** 338 train / 48 valid (SOP: ~3,000 / 400) and a 278-example test set (SOP: ~600). 234 test examples and ~200 seeds were written by an AI assistant, not real callers; there is no friends' data. One test example is about 0.6 points, so differences of a few points are noise.
- **Label quality:** generated labels were checked by a 7B model only; 42% disagreed and were dropped automatically, no human review.
- **Not done:** the large-model baseline (needs a paid API; the free 7B stand-in stalled on 16 GB), the FT2-FT6 experiments, GGUF/Ollama conversion, `mlx_lm.server` comparison, and the demo video.
- **Known weakness:** junk input such as `asdf qwerty 12345 !!!` was labelled `update_details`, not `out_of_scope`.
- Fusing into one 4-bit model cost 1.4 macro-F1 points (0.891 -> 0.877), slightly more than the SOP's "about 1 point".
- Prices in `configs/pricing.json` are blank; local runs cost 0.
