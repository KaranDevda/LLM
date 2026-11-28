# Samjho: a small LLM for Hinglish call intent (MLX LoRA on a Mac)

Fine-tune a 1.5B model (4-bit LoRA, MLX) to turn a speech-to-text utterance in Hinglish / Hindi / English into
`{"intent", "slots", "language"}`, then measure it against TF-IDF, the untrained small model and Claude on accuracy, speed and cost.
Plan: [docs/SOP.md](docs/SOP.md). Label definitions: [docs/label_guide.md](docs/label_guide.md). Decisions: [docs/decisions.md](docs/decisions.md).

> **Results:** none yet. Every number must come from `results/<run>/summary.json`; `make compare` writes `results/comparison.md`.
> Fill the headline and resume bullets only from that file.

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

- Starter seed/test sets are small and written by an AI assistant for pipeline testing. The SOP's test set (hand-verified, with friends' real-ish data) is **your** job and the most valuable part: do not report numbers from the starter test set as results.
- Prices in `configs/pricing.json` are blank until you fill them.
- Training, API calls and Hugging Face upload have not been run by the scaffolding.
