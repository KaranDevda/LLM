# Samjho – rules for Claude

Project: fine-tune a 1–3B LLM with MLX LoRA on a 16 GB Mac for Hinglish
call-intent + slot extraction, and compare against baselines.
Full plan: docs/SOP.md.

## Who I am
Full-stack dev learning ML engineering; newer to Python. I must
explain every line and every number in interviews.

## Rules
- One phase at a time. Plan first, wait for my OK, then code.
- Never train or tune on data/test/. Never let test examples leak
  into train (check for near-duplicates).
- Never invent metrics. Numbers come only from results/ files.
- Every training run uses a config file in configs/train/ and
  writes to its own results/<run>/ folder.
- Keep memory in mind: 16 GB unified RAM. Default to 4-bit base
  models and max-seq-length 256.
- Explain what you built and how I can verify it, then quiz me.
- Log decisions in docs/decisions.md.

## Commands
- Always run modules from the repo root: `uv run python -m src.<module>`.
- `make help` lists every target.
