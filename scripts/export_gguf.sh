#!/bin/sh
# LoRA adapter + 4-bit MLX base -> GGUF Q4_K_M for llama.cpp (CPU hosting, the Hugging Face Space).
#   sh scripts/export_gguf.sh <base model> <adapter dir> <out.gguf>
#
# Why these steps: mlx_lm's own --export-gguf only supports llama/mistral/mixtral, not Qwen2. So we
# 1) fuse the adapter into a DEQUANTIZED (fp16) copy of the 4-bit base with mlx_lm.fuse (~3.1 GB on disk),
# 2) convert it with llama.cpp's convert_hf_to_gguf.py, pinned to the commit of the installed `llama-quantize`
#    (Homebrew llama.cpp 1.1.0, build 12774, commit 171527522), in a throwaway uv env with its pinned requirements,
#    to Q8_0 (near-lossless, ~1.6 GB) instead of f16 (~3.1 GB): this Mac has ~6 GB free disk, and the f16 route
#    needs ~6.2 GB at its peak,
# 3) quantize Q8_0 -> Q4_K_M with llama-quantize (--allow-requantize is required when the input is already quantized).
# Always re-check accuracy afterwards (predict --type gguf): every quantization step can cost points.
set -eu
BASE=$1; ADAPTER=$2; OUT=$3
LC=171527522
SRC=.cache/llama.cpp-$LC
TMP=.cache/gguf_tmp
rmdir_py() { uv run python -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$1"; }

FREE_GB=$(df -g . | awk 'NR==2 {print $4}')
if [ "$FREE_GB" -lt 5 ]; then echo "need ~5 GB free disk for the export, have ${FREE_GB} GB"; exit 1; fi
if [ ! -f "$SRC/convert_hf_to_gguf.py" ]; then
  mkdir -p "$SRC"
  curl -sSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$LC" | tar -xz -C "$SRC" --strip-components=1
fi
rmdir_py "$TMP"
uv run mlx_lm.fuse --model "$BASE" --adapter-path "$ADAPTER" --save-path "$TMP/hf" --dequantize
uv run --no-project --python 3.12 --with 'torch==2.11.0' --with 'numpy~=2.2.6' --with 'transformers==4.57.6' \
  --with sentencepiece --with 'protobuf<5' --with pyyaml \
  python "$SRC/convert_hf_to_gguf.py" "$TMP/hf" --outfile "$TMP/q8_0.gguf" --outtype q8_0
rmdir_py "$TMP/hf"
llama-quantize --allow-requantize "$TMP/q8_0.gguf" "$OUT" Q4_K_M
rmdir_py "$TMP"
echo "wrote $OUT"
