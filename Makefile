PY      ?= uv run python
BASE    ?= mlx-community/Qwen2.5-1.5B-Instruct-4bit
RUN     ?= ft1_q15b_r8
CFG     ?= configs/train/lora_q15b_r8.yaml
ADAPTER ?= q15b_r8
FUSED   ?= models/samjho-1.5b
TEST    ?= data/test/test.jsonl
PORT    ?= 8000
# train-set cap per intent (0 = no cap) and FT4 subset sizes: see docs/decisions.md
MAX_PER_INTENT ?= 0
SUBSETS ?= 150 300

.PHONY: help setup smoke test generate generate-hard clean-data label-check label-apply \
        freeze-test lock-test data data-report baseline baseline-llm dry-run train experiments \
        eval compare fuse eval-fused serve loadtest robustness publish label-apply-auto gguf select

help:
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup: ## install deps
	uv sync

smoke: ## Phase 0: 4-bit model generates + prints speed/memory
	$(PY) smoke_test.py

test: ## unit tests
	uv run pytest -q

# ---------- Phase 2: data ----------
generate: ## local Qwen2.5-3B (free): synthetic data per intent (see --dry-run)
	$(PY) -m src.generate --per-intent 300

generate-hard: ## local: near-miss + two-intent examples
	$(PY) -m src.generate --hard --hard-per-pair 40

clean-data: ## schema check, dedupe, near-dup, drop seed copies
	$(PY) -m src.clean dedupe

label-check: ## Qwen 7B (local) blind re-label -> data/review/disagreements.csv
	$(PY) -m src.label_check

label-apply: ## apply your reviewed decisions
	$(PY) -m src.label_check --apply

label-apply-auto: ## no human review: drop every disagreement and every example the checker could not label
	$(PY) -m src.label_check --apply --auto-drop

freeze-test: ## merge test parts into data/test/test.jsonl
	$(PY) -m src.freeze --merge

lock-test: ## write sha256 so any later change to the test set is detected
	$(PY) -m src.freeze --lock

data: ## merge pool + leak check vs test + split + MLX chat format + report
	$(PY) -m src.clean merge
	$(PY) -m src.format_mlx --max-per-intent $(MAX_PER_INTENT) --subsets $(SUBSETS)
	$(PY) -m src.data_report

data-report:
	$(PY) -m src.data_report

# ---------- Phase 3: baselines ----------
baseline: ## B0 + B1 (offline)
	$(PY) -m src.predict --type majority --run b0_majority --data $(TEST)
	$(PY) -m src.evaluate --run b0_majority
	$(PY) -m src.predict --type tfidf --run b1_tfidf_lr --data $(TEST)
	$(PY) -m src.evaluate --run b1_tfidf_lr

baseline-llm: ## B2 (small model few-shot) + B3 (Claude few-shot: needs a paid key, not run)
	$(PY) -m src.predict --type mlx --prompt fewshot --run b2_qwen15b_fewshot --model $(BASE) --data $(TEST)
	$(PY) -m src.evaluate --run b2_qwen15b_fewshot
	$(PY) -m src.predict --type api --run b3_haiku_fewshot --model claude-haiku-5-5 --data $(TEST)
	$(PY) -m src.evaluate --run b3_haiku_fewshot
	$(PY) -m src.predict --type api --run b3_sonnet_fewshot --model claude-sonnet-5-5 --data $(TEST)
	$(PY) -m src.evaluate --run b3_sonnet_fewshot

# ---------- Phase 4: training ----------
dry-run: ## 0.5B, 200 iters
	$(PY) -m src.train --config configs/train/dry_run_q05b.yaml --run dry_run_q05b

train: ## main run (FT1)
	$(PY) -m src.train --config $(CFG) --run $(RUN)

experiments: ## B0/B1 + FT1-FT6, each scored on valid (selection) and test (reporting), robustness, fuse, GGUF, compare (long)
	sh scripts/experiments.sh

select: ## print the best full-data 1.5B run on the VALIDATION split
	$(PY) -m src.select_best --print

# ---------- Phase 5: evaluation ----------
eval: ## FT run on the frozen test set (best-val checkpoint)
	$(PY) -m src.predict --type mlx --prompt plain --run $(RUN) --model $(BASE) --adapter-path adapters/$(ADAPTER)/best --data $(TEST)
	$(PY) -m src.evaluate --run $(RUN)

robustness: ## 50 utterances clean vs perturbed for RUN's model
	$(PY) -m src.predict --type mlx --prompt plain --run $(RUN)_clean50 --model $(BASE) --adapter-path adapters/$(ADAPTER)/best --data $(TEST) --limit 50
	$(PY) -m src.predict --type mlx --prompt plain --run $(RUN)_robust50 --model $(BASE) --adapter-path adapters/$(ADAPTER)/best --data $(TEST) --limit 50 --perturb
	$(PY) -m src.evaluate --run $(RUN)_clean50
	$(PY) -m src.evaluate --run $(RUN)_robust50

compare: ## comparison table + charts from results/*/summary.json
	$(PY) -m src.compare

# ---------- Phase 6: fuse + serve ----------
fuse: ## merge best adapter into base (stays 4-bit)
	uv run python -m mlx_lm.fuse --model $(BASE) --adapter-path adapters/$(ADAPTER)/best --save-path $(FUSED)

eval-fused: ## re-evaluate the fused model (no adapter)
	$(PY) -m src.predict --type mlx --prompt plain --run $(RUN)_fused --model $(FUSED) --data $(TEST)
	$(PY) -m src.evaluate --run $(RUN)_fused

gguf: ## fused model -> GGUF Q4_K_M (llama.cpp) for CPU hosting
	sh scripts/export_gguf.sh $(BASE) adapters/$(ADAPTER)/best models/samjho-1.5b-q4_k_m.gguf

serve: ## FastAPI on :$(PORT) (make serve PORT=8001 if 8000 is taken)
	SAMJHO_MODEL=$(FUSED) uv run uvicorn src.serve:app --host 127.0.0.1 --port $(PORT)

loadtest: ## 500 requests against a running server
	$(PY) -m src.load_test --n 500 --url http://127.0.0.1:$(PORT)

# ---------- Phase 7 ----------
publish: ## dry-run by default; add ARGS="--yes --user <hf-user>" to upload
	$(PY) -m src.publish $(ARGS)
