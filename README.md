# Samjho: a small LLM for Hinglish call intent (MLX LoRA on a Mac)

Fine-tune a 1.5B model (4-bit LoRA, MLX) to turn a speech-to-text utterance in Hinglish / Hindi / English into
`{"intent", "slots", "language"}`, then measure it against TF-IDF and the untrained small model on accuracy, speed and cost (100% free: local MLX models only, no paid API).
Plan: [docs/SOP.md](docs/SOP.md). Label definitions: [docs/label_guide.md](docs/label_guide.md). Decisions: [docs/decisions.md](docs/decisions.md).

**Try it:** [in-browser demo (Hugging Face Space)](https://huggingface.co/spaces/KaranDevda/samjho) · [GGUF model](https://huggingface.co/KaranDevda/samjho-1.5b-gguf) · locally: `make serve PORT=8001`, then open http://127.0.0.1:8001 (chat) or http://127.0.0.1:8001/intent (classifier)

```
"mera order 4521 abhi tak nahi aaya"  ->  {"intent": "order_status", "slots": {"order_id": "4521", ...}, "language": "hinglish"}
```

## How it works

```mermaid
flowchart TB
  subgraph DATA["1 · Build the data with free local models"]
    direction LR
    S["Seed examples<br/>200, written to the label guide"]
    G["Synthetic utterances<br/>Qwen2.5-3B on MLX"]
    C["Clean<br/>dedupe · near-dup"]
    L["Blind label check<br/>Qwen2.5-7B"]
    P["Leak check<br/>vs locked test set"]
    SP["Split<br/>570 train · 78 valid"]
    S --> C
    G --> C --> L -->|"both agree"| P --> SP
  end
  subgraph TRAIN["2 · Train on a 16 GB Mac"]
    direction LR
    B["Baselines<br/>majority · TF-IDF · few-shot"]
    FT["LoRA runs FT1-FT6<br/>4-bit base, MLX"]
    V["Pick the model<br/>on validation only"]
    FT --> V
  end
  subgraph EVAL["3 · Measure"]
    direction LR
    T[("Locked test set<br/>278 · sha256")]
    E["predict + evaluate<br/>F1 · slots · JSON · latency"]
    CMP["comparison.md<br/>+ charts"]
    T -.->|"never trained on"| E --> CMP
  end
  subgraph SHIP["4 · Ship"]
    direction LR
    F["Fused<br/>4-bit model"]
    API["FastAPI /classify<br/>+ chat UI"]
    Q["GGUF Q4_K_M<br/>llama.cpp, CPU"]
    HF["Hugging Face<br/>model · data · Space"]
    F --> API
    F --> Q --> HF
  end
  DATA ==> TRAIN
  TRAIN ==>|"every run"| EVAL
  TRAIN ==>|"chosen run"| SHIP

  classDef data fill:#E0EDFF,stroke:#3B82F6,color:#0B2545
  classDef train fill:#FFF1D6,stroke:#F59E0B,color:#3D2600
  classDef eval fill:#DCF5E3,stroke:#22C55E,color:#0F3D1F
  classDef ship fill:#EDE3FF,stroke:#8B5CF6,color:#2E1065
  class S,G,C,L,P,SP data
  class B,FT,V train
  class T,E,CMP eval
  class F,Q,API,HF ship
  style DATA fill:#F5F9FF,stroke:#93C5FD
  style TRAIN fill:#FFFBF2,stroke:#FCD34D
  style EVAL fill:#F4FCF6,stroke:#86EFAC
  style SHIP fill:#FAF7FF,stroke:#C4B5FD
```

Handoff to a human is a code rule on the predicted intent (`configs/schema.py`), not a model output, so it can change without retraining.

## Status: v2 in progress (2026-12-22)

v1 was trained on only 338 examples. v2 merges all the generated data, retrains, and runs the SOP's experiments (FT1-FT6).
Every number below comes from a file in `results/`.

| Step | State | Where |
|---|---|---|
| Clean 1,129 raw synthetic examples | done: 889 kept (156 exact duplicates, 50 seed copies, 34 near-duplicates dropped) | `results/data_report/clean_stats.json` |
| Blind label check (Qwen2.5-7B) | done: 839 labelled, 387 disagreed (46.1%) and dropped, 50 unlabelled and dropped | `results/data_report/label_check.json` |
| Merge + leak check + split | done: pool 648 (3 removed as too similar to test) -> **570 train / 78 valid** (v1: 338 / 48) | `results/data_report/report.md` |
| Baselines B0, B1 (depend on train data) | done | `results/b0_majority/`, `results/b1_tfidf_lr/` |
| FT1-FT5 (1.5B: main run, learning rate, rank, data size, prompt masking) | running | `results/ft*/`, log: `results/experiments_log.txt` |
| Choose the model on the **validation** split, never on test | after FT1-FT5 | `src/select_best.py` |
| FT6 (3B with the chosen settings) | queued | `configs/train/lora_q3b.yaml` (generated) |
| Robustness, fuse, GGUF Q4_K_M, comparison + charts | queued | `results/comparison.md`, `results/charts/` |
| Error analysis | after the runs | `docs/error_analysis.md` |
| Publish model, GGUF, adapter, dataset to Hugging Face | after the runs | `make publish` |

Run it all yourself: `make data` then `make experiments` (several hours on a 16 GB M4; each run's time is in `results/<run>/train_summary.json`).

## v1 results (338 train examples; frozen 278-example test set)

Archived in [`results/archive_v1_338train/`](results/archive_v1_338train/) once v2 started. Same locked test set, different training data.

| Model | Intent macro-F1 | Slot F1 | Valid JSON | Handoff recall | p50 latency |
|---|---|---|---|---|---|
| Majority class | 0.013 | 0.000 | 100% | 0% | n/a |
| TF-IDF + logistic regression | 0.845 | 0.770 | 100% | 92.8% | ~0 ms |
| Qwen2.5-1.5B few-shot (no training) | 0.783 | 0.671 | 91.4% | 66.7% | 1980 ms |
| **Fine-tuned 1.5B, LoRA r=8 (adapter)** | **0.891** | 0.763 | 99.3% | 95.7% | 937 ms |
| Same, fused into one 4-bit model | 0.877 | 0.763 | 98.2% | 95.7% | 512 ms |
| Same, GGUF Q4_K_M (CPU, llama.cpp) | 0.876 | 0.739 | 99.3% | 95.7% | 770 ms |

v1 in short: LoRA fine-tuning lifted intent macro-F1 from 0.783 (few-shot) to 0.891 and handoff recall from 66.7% to 95.7%.
It did **not** beat TF-IDF on slot F1 (0.763 vs 0.770), and TF-IDF was far faster and close on intent (0.845 vs 0.891).
By language (adapter): English 0.95, Hinglish 0.91, Hindi 0.81. With typos/dropped words, macro-F1 fell 0.852 -> 0.770 (50 examples).
Serving (fused model, FastAPI, 500 requests, one at a time): p50 496 ms, p95 545 ms, ~2 req/s, 1.08 GB peak MLX memory; 10/500 (2%) hit the safe fallback.

## Setup

```bash
brew install uv llama.cpp  # uv for Python; llama.cpp only for the GGUF export
make setup                 # uv sync
cp .env.example .env       # HF_TOKEN for publishing; no paid API key is needed (TTS keys are optional)
make smoke                 # Phase 0: 4-bit model generates, prints tokens/sec + peak memory
make test                  # unit tests (no MLX / API needed)
```

Always run modules from the repo root: `uv run python -m src.<module>`. `make help` lists every target.

## Workflow (what to run, in order)

| Step | Command | Notes |
|---|---|---|
| Seed + test parts | edit `data/seed/seed.jsonl`, `data/test/handwritten.jsonl` | 200 seed, 278 locked test |
| Real-ish test data | `python -m src.import_realish friends.csv` | consent, no personal details, you label it |
| Build test set | `make freeze-test` then **`make lock-test`** when final | sha256-locked: any later change is detected |
| Generate | `python -m src.generate --dry-run`, then `make generate generate-hard` | local Qwen2.5-3B, free |
| Clean | `make clean-data` | schema, dedupe, drop seed copies |
| Label check | `make label-check` then `make label-apply` (you review the CSV) or `make label-apply-auto` (drop every disagreement) | v2 used auto |
| Dataset | `make data` | pool, leak check, split, FT4 subsets, report in `results/data_report/` |
| Baselines | `make baseline` (B0, B1) · `make baseline-llm` (B2; B3 needs a paid key) | |
| Train + evaluate everything | `make dry-run` then `make experiments` | FT1-FT6 scored on valid (selection) and test (reporting), robustness, fuse, GGUF, compare |
| One run by hand | `make train` · `make eval RUN=ft1_q15b_r8` · `make select` · `make compare` | |
| Fuse + serve | `make fuse` · `make eval-fused` · `make gguf` · `make serve PORT=8001` · `make loadtest PORT=8001` | port 8000 is often taken |
| Publish | `make publish ARGS="--user <you>"` (dry run) | `--yes` uploads publicly |

## Layout

See [docs/SOP.md](docs/SOP.md) (repository structure). Code: `src/` (generate, clean, label_check, freeze, format_mlx, data_report, predict, evaluate, select_best, compare, error_summary, train, serve, load_test, publish, baselines/). Configs: `configs/schema.py`, `configs/train/*.yaml` (+ `experiments.txt`), `configs/pricing.json`. Scripts: `scripts/experiments.sh`, `scripts/export_gguf.sh`.

## Honest status

- **Small data:** 570 train / 78 valid in v2 (SOP: ~3,000 / 400); payment_issue (20) and return_request (24) have far fewer than the SOP's 150 training examples. The test set has 278 examples (SOP: ~600). 234 test examples and the 200 seeds were written by an AI assistant, not real callers; there is no friends' data. One test example is about 0.4 points of accuracy, so differences of a few points are noise.
- **Label quality:** generated labels were checked by a second local model only (Qwen2.5-7B); 46% disagreed and were dropped automatically, no human review.
- **Not done:** the large-model (Claude) baseline B3 needs a paid API (the free 7B stand-in stalled on 16 GB), and the demo video.
- **v1 known weakness:** junk input such as `asdf qwerty 12345 !!!` was labelled `update_details`, not `out_of_scope`.
- Prices in `configs/pricing.json` are blank; local runs cost 0.
