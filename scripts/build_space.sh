#!/bin/sh
# Build deploy/space/: a self-contained Hugging Face Docker Space (CPU, llama.cpp). Run from the repo root.
set -e
D=deploy/space
rm -rf "$D" && mkdir -p "$D/src" "$D/configs" "$D/web"
for f in __init__ common prompts serve tts chat gguf_infer mlx_infer; do cp "src/$f.py" "$D/src/"; done
cp configs/schema.py "$D/configs/"; touch "$D/configs/__init__.py"
cp web/chat.html web/index.html web/favicon.png web/logo.png "$D/web/"
cp deploy/Dockerfile deploy/space_README.md "$D/" && mv "$D/space_README.md" "$D/README.md"
echo "built $D"; du -sh "$D"
