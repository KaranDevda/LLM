# Resume bullets (numbers from results/ only, locked 278-example test set)

**Samjho - Fine-tuned Small LLM for Hinglish Call Intent** | Python, MLX, LoRA/QLoRA, Qwen2.5, scikit-learn, FastAPI, llama.cpp, Hugging Face

- Fine-tuned a 1.5B-parameter LLM with 4-bit LoRA (QLoRA) on a 16 GB Apple M4 (13 min, 4.5 GB peak memory) to extract call intent and slots from Hinglish, Hindi and English, reaching 0.89 intent macro-F1 across 12 intents on a sha256-locked 278-example test set, versus 0.78 for the same model with few-shot prompting and 0.87 for a TF-IDF baseline.
- Built the data pipeline with free local models only: 1,129 Qwen2.5-3B-generated utterances cleaned to 889, blind re-labelled by Qwen2.5-7B (46% disagreements dropped), leak-checked against the test set, giving 570 train / 78 validation examples; models chosen on validation only.
- Reported an honest negative result: 70% more (model-checked) synthetic data left intent F1 flat (0.891 -> 0.892) and lowered slot F1 (0.763 -> 0.712), so label quality, not quantity, is the bottleneck; error analysis of all 55 test errors traced a third to Devanagari Hindi.
- Served the fused 4-bit model through FastAPI with schema-validated JSON, retry and safe fallback (v1 load test: p50 496 ms, p95 545 ms over 500 requests), plus a GGUF (llama.cpp) build that runs on CPU and in the browser.

Caveat to state in interviews: small, mostly AI-written data; one test example is about 0.4 points, so differences of a few points are noise.
