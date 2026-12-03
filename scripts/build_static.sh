#!/bin/sh
# Build deploy/static/: a free static Hugging Face Space that runs the model in the visitor's browser (wllama = llama.cpp WASM).
# Needs the wllama npm package unpacked at $WLLAMA (npm pack @wllama/wllama@4.0.0 && tar xzf). Run from the repo root.
set -e
D=deploy/static; W=${WLLAMA:?set WLLAMA to the unpacked package dir}
rm -rf "$D" && mkdir -p "$D/wllama" "$D/web"
cp "$W/esm/index.js" "$D/wllama/"
cp -r "$W/esm/wasm" "$D/wllama/wasm"
cp web/favicon.png web/logo.png "$D/web/"
python3 - <<'PY'
html = open("web/index.html", encoding="utf-8").read()
shim = open("deploy/browser_shim.html", encoding="utf-8").read()
i = html.index("<script>")
open("deploy/static/index.html", "w", encoding="utf-8").write(html[:i] + shim + html[i:])
PY
cp deploy/static_README.md "$D/README.md"
du -sh "$D"
