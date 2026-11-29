#!/bin/sh
# Phases 2-5, free/local only, in one go. Run from the repo root:  sh scripts/run_rest.sh
# Waits for data generation to finish, then: clean -> label check (7B) -> split -> baselines -> train -> eval -> compare.
PY=.venv/bin/python
BASE=mlx-community/Qwen2.5-1.5B-Instruct-4bit
Q7=mlx-community/Qwen2.5-7B-Instruct-4bit
step() { echo; echo "=== $(date +%H:%M:%S) $1"; shift; "$@" || echo "!!! FAILED: $*"; }

while pgrep -f "src.generate" >/dev/null; do sleep 20; done
echo "generation finished: $(ls data/synthetic | wc -l) batch files"

# ---- Phase 2: data ----
step "clean (dedupe)"        $PY -m src.clean dedupe
step "label check (7B)"      $PY -m src.label_check
step "label apply (auto-drop disagreements)" $PY -m src.label_check --apply --auto-drop
step "merge + leak check"    $PY -m src.clean merge
step "split + format"        $PY -m src.format_mlx --max-per-intent 60
step "data report"           $PY -m src.data_report

# ---- Phase 3: baselines (all free) ----
step "B0/B1 predict+eval" sh -c "$PY -m src.predict --type majority --run b0_majority && $PY -m src.evaluate --run b0_majority && $PY -m src.predict --type tfidf --run b1_tfidf_lr && $PY -m src.evaluate --run b1_tfidf_lr"
step "B2 qwen1.5B few-shot" sh -c "$PY -m src.predict --type mlx --prompt fewshot --run b2_qwen15b_fewshot --model $BASE && $PY -m src.evaluate --run b2_qwen15b_fewshot"
step "B3 qwen7B few-shot (free stand-in for the Claude baselines)" sh -c "$PY -m src.predict --type mlx --prompt fewshot --run b3_qwen7b_fewshot --model $Q7 && $PY -m src.evaluate --run b3_qwen7b_fewshot"

# ---- Phase 4: training (iters scaled to ~2 epochs of the real train size) ----
N=$(wc -l < data/final/train.jsonl)
ITERS=$($PY -c "n=$N; print(max(200, round(2*n/4/50)*50))")
echo "train examples=$N -> iters=$ITERS"
for c in lora_q15b_r8; do
  sed -i '' -E "s/^iters: .*/iters: $ITERS/; s/^val_batches: .*/val_batches: 8/; s/^steps_per_eval: .*/steps_per_eval: 50/; s/^save_every: .*/save_every: 50/" configs/train/$c.yaml
done
step "dry run 0.5B"  sh -c "sed -i '' -E 's/^val_batches: .*/val_batches: 8/' configs/train/dry_run_q05b.yaml && $PY -m src.train --config configs/train/dry_run_q05b.yaml --run dry_run_q05b"
step "FT1 r8"        $PY -m src.train --config configs/train/lora_q15b_r8.yaml --run ft1_q15b_r8
step "eval FT1"      sh -c "$PY -m src.predict --type mlx --prompt plain --run ft1_q15b_r8 --model $BASE --adapter-path adapters/q15b_r8/best && $PY -m src.evaluate --run ft1_q15b_r8"

# ---- Phase 5: robustness + comparison ----
step "robustness FT1" sh -c "$PY -m src.predict --type mlx --prompt plain --run ft1_clean50 --model $BASE --adapter-path adapters/q15b_r8/best --limit 50 && $PY -m src.predict --type mlx --prompt plain --run ft1_robust50 --model $BASE --adapter-path adapters/q15b_r8/best --limit 50 --perturb && $PY -m src.evaluate --run ft1_clean50 && $PY -m src.evaluate --run ft1_robust50"
step "compare"        $PY -m src.compare
echo; echo "=== PIPELINE_DONE $(date +%H:%M:%S)"
