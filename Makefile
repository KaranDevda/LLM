PY      ?= uv run python
BASE    ?= mlx-community/Qwen2.5-1.5B-Instruct-4bit
RUN     ?= ft1_q15b_r8
CFG     ?= configs/train/lora_q15b_r8.yaml
ADAPTER ?= q15b_r8
FUSED   ?= models/samjho-1.5b
TEST    ?= data/test/test.jsonl

.PHONY: help setup smoke test generate generate-hard clean-data label-check label-apply \
        freeze-test lock-test data data-report baseline baseline-llm dry-run train experiments \
        eval compare fuse eval-fused serve loadtest robustness publish

help:
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

setup: ## install deps
	uv sync

smoke: ## Phase 0: 4-bit model generates + prints speed/memory
	$(PY) smoke_test.py

test: ## unit tests
	uv run pytest -q

# ---------- Phase 2: data ----------
generate: ## Claude API: synthetic data per intent (costs money; see --dry-run)
	$(PY) -m src.generate --per-intent 300

generate-hard: ## Claude API: near-miss + two-intent examples
	$(PY) -m src.generate --hard --hard-per-pair 40

clean-data: ## schema check, dedupe, near-dup, drop seed copies
	$(PY) -m src.clean dedupe

label-check: ## Haiku blind re-label -> data/review/disagreements.csv (YOU review it)
	$(PY) -m src.label_check

label-apply: ## apply your reviewed decisions
	$(PY) -m src.label_check --apply

freeze-test: ## merge test parts into data/test/test.jsonl
	$(PY) -m src.freeze --merge

lock-test: ## write sha256 so any later change to the test set is detected
	$(PY) -m src.freeze --lock

data: ## merge pool + leak check vs test + split + MLX chat format + report
	$(PY) -m src.clean merge
	$(PY) -m src.format_mlx --subsets 500 1500 3000
	$(PY) -m src.data_report

data-report:
	$(PY) -m src.data_report

# ---------- Phase 3: baselines ----------
baseline: ## B0 + B1 (offline)
	$(PY) -m src.predict --type majority --run b0_majority --data $(TEST)
	$(PY) -m src.evaluate --run b0_majority
	$(PY) -m src.predict --type tfidf --run b1_tfidf_lr --data $(TEST)
	$(PY) -m src.evaluate --run b1_tfidf_lr

baseline-llm: ## B2 (small model few-shot) + B3 (Claude Haiku/Sonnet few-shot)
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

experiments: ## FT2-FT6 (long; run what you have time for)
	$(PY) -m src.train --config configs/train/lora_q15b_r8_lr5e-5.yaml --run ft2_lr5e-5
	$(PY) -m src.train --config configs/train/lora_q15b_r8_lr2e-4.yaml --run ft2_lr2e-4
	$(PY) -m src.train --config configs/train/lora_q15b_r4.yaml --run ft3_r4
	$(PY) -m src.train --config configs/train/lora_q15b_r16.yaml --run ft3_r16
	$(PY) -m src.train --config configs/train/lora_q15b_r8_n500.yaml --run ft4_n500
	$(PY) -m src.train --config configs/train/lora_q15b_r8_n1500.yaml --run ft4_n1500
	$(PY) -m src.train --config configs/train/lora_q15b_r8_n3000.yaml --run ft4_n3000
	$(PY) -m src.train --config configs/train/lora_q15b_r8_nomask.yaml --run ft5_nomask
	$(PY) -m src.train --config configs/train/lora_q3b_r8.yaml --run ft6_q3b_r8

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

serve: ## FastAPI on :8000
	SAMJHO_MODEL=$(FUSED) uv run uvicorn src.serve:app --host 127.0.0.1 --port 8000

loadtest: ## 500 requests against a running server
	$(PY) -m src.load_test --n 500

# ---------- Phase 7 ----------
publish: ## dry-run by default; add ARGS="--yes --user <hf-user>" to upload
	$(PY) -m src.publish $(ARGS)
