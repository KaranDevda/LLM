#!/bin/sh
# Phases 3-6 on the current data/final, free and local. Run from the repo root:  sh scripts/experiments.sh
#
# For every config: train -> score on the VALIDATION split (used to choose models) -> score on the locked TEST
# set (used only for reporting). Then: FT6 (3B) with the best 1.5B settings, robustness, fuse, GGUF, compare.
# Model choice never looks at test scores (see docs/decisions.md).
set -u
export HF_HUB_OFFLINE=1  # every base model is already in the local HF cache: no network calls (one hung the label check)
PY="uv run python"
Q15=mlx-community/Qwen2.5-1.5B-Instruct-4bit
Q3=mlx-community/Qwen2.5-3B-Instruct-4bit
VALID=data/final/valid_records.jsonl
FAILED=""

step() {  # step <label> <command...>: log, run, remember failures, keep going
  label=$1; shift
  echo; echo "=== $(date +%H:%M:%S) $label"
  if "$@"; then return 0; fi
  echo "!!! FAILED: $label"; FAILED="$FAILED | $label"; return 1
}

score() {  # score <run> <base model> <adapter dir>
  $PY -m src.predict --type mlx --prompt plain --run "$1_val" --model "$2" --adapter-path "$3" --data $VALID --warmup 1 &&
  $PY -m src.evaluate --run "$1_val" &&
  $PY -m src.predict --type mlx --prompt plain --run "$1" --model "$2" --adapter-path "$3" &&
  $PY -m src.evaluate --run "$1"
}

prune() {  # keep <adapter>/best (lowest val loss) and the final adapter; drop the numbered checkpoints (disk is tight)
  $PY -c "import pathlib, sys; [f.unlink() for f in pathlib.Path(sys.argv[1]).glob('0*_adapters.safetensors')]" "$1"
}

ft() {  # ft <run> <config name> <base model>
  adapter=$(sed -n 's/^adapter_path: *\([^ #]*\).*/\1/p' "configs/train/$2.yaml")
  step "train $1" $PY -m src.train --config "configs/train/$2.yaml" --run "$1" &&
  prune "$adapter" &&
  step "score $1" score "$1" "$3" "$adapter/best"
}

# ---- Phase 3: baselines that depend on the training data (B2 uses seed shots only, so it is unchanged) ----
step "B0 majority" sh -c "$PY -m src.predict --type majority --run b0_majority && $PY -m src.evaluate --run b0_majority"
step "B1 tfidf+LR" sh -c "$PY -m src.predict --type tfidf --run b1_tfidf_lr && $PY -m src.evaluate --run b1_tfidf_lr"

# ---- Phase 4: FT1-FT5 (1.5B) ----
for spec in $(cat configs/train/experiments.txt); do  # lines: run:config
  ft "${spec%%:*}" "${spec#*:}" $Q15
done

# ---- FT6: 3B with the best 1.5B settings, chosen on validation ----
step "write FT6 config from best 1.5B run" $PY -m src.select_best --write-ft6 configs/train/lora_q3b.yaml
ft ft6_q3b lora_q3b $Q3

# ---- Phase 5/6: the shipped model = best 1.5B run on validation (FT6 is reported, not shipped: see decisions) ----
BEST=$($PY -m src.select_best --print | tail -1)
BEST_ADAPTER=$(sed -n 's/^adapter_path: *\([^ #]*\).*/\1/p' "results/$BEST/config.yaml")
echo "best 1.5B run on validation: $BEST ($BEST_ADAPTER)"
step "robustness $BEST" sh -c "$PY -m src.predict --type mlx --prompt plain --run ${BEST}_clean50 --model $Q15 --adapter-path $BEST_ADAPTER/best --limit 50 &&
  $PY -m src.predict --type mlx --prompt plain --run ${BEST}_robust50 --model $Q15 --adapter-path $BEST_ADAPTER/best --limit 50 --perturb &&
  $PY -m src.evaluate --run ${BEST}_clean50 && $PY -m src.evaluate --run ${BEST}_robust50"
# fuse into a fresh folder, then swap it in (the previous model stays as models/samjho-1.5b-prev)
step "fuse $BEST" sh -c "uv run mlx_lm.fuse --model $Q15 --adapter-path $BEST_ADAPTER/best --save-path models/samjho-1.5b-new &&
  { [ ! -d models/samjho-1.5b ] || mv models/samjho-1.5b models/samjho-1.5b-prev-\$(date +%s); } && mv models/samjho-1.5b-new models/samjho-1.5b"
step "eval fused" sh -c "$PY -m src.predict --type mlx --prompt plain --run ${BEST}_fused --model models/samjho-1.5b && $PY -m src.evaluate --run ${BEST}_fused"
# disk: the previous fused model can be rebuilt from adapters/archive_v1 (and the old GGUF is on Hugging Face)
$PY -c "import shutil, glob; [shutil.rmtree(d) for d in glob.glob('models/samjho-1.5b-prev-*')]"
step "GGUF Q4_K_M" sh scripts/export_gguf.sh $Q15 "$BEST_ADAPTER/best" models/samjho-1.5b-q4_k_m.gguf
step "eval GGUF" sh -c "$PY -m src.predict --type gguf --prompt plain --run ${BEST}_gguf_q4km --model models/samjho-1.5b-q4_k_m.gguf && $PY -m src.evaluate --run ${BEST}_gguf_q4km"
step "compare" $PY -m src.compare

echo; echo "=== EXPERIMENTS_DONE $(date +%H:%M:%S) best=$BEST failed:${FAILED:- none}"
