---
title: Samjho
emoji: 🗣️
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
license: apache-2.0
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---
# Samjho: Hinglish call-intent model, running in your browser

A fine-tuned Qwen2.5-1.5B (LoRA, 4-bit GGUF) that turns Hinglish / Hindi / English call text into
`{intent, slots, language}`. It runs entirely in your browser with llama.cpp (WebAssembly): no server, nothing is sent anywhere.
The first run downloads about 1 GB (cached afterwards). Model: [Karanbizfy/samjho-1.5b-gguf](https://huggingface.co/Karanbizfy/samjho-1.5b-gguf).
