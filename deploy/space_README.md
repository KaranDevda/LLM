---
title: Samjho
emoji: 🗣️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---
# Samjho: Hinglish call-intent model (CPU demo)

A fine-tuned Qwen2.5-1.5B (LoRA) that turns Hinglish / Hindi / English call text into `{intent, slots, language}`,
plus a small offline chat assistant. Open `/` for chat and `/intent` for the classifier demo.
This CPU build uses 4-bit GGUF (llama.cpp); answers take a few seconds on the free tier.
