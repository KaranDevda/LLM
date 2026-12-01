# Resume bullets (numbers from results/ only, 278-example test set)

**Samjho - Fine-tuned Small LLM for Hinglish Call Intent** | Python, MLX, LoRA/QLoRA, Qwen2.5, scikit-learn, FastAPI

- Fine-tuned a 1.5B-parameter LLM with 4-bit LoRA on a 16 GB MacBook to extract call intent and slots from Hinglish, Hindi and English, reaching 0.89 intent macro-F1 across 12 intents on a frozen 278-example test set (0.78 for the untrained model with few-shot prompting, 0.85 for a TF-IDF baseline).
- Raised handoff-to-human recall from 66.7% to 95.7% and valid-JSON rate from 91.4% to 99.3% versus the few-shot baseline; honestly reported that TF-IDF is close on slot F1 (0.770 vs 0.763).
- Built the dataset with free local models only (Qwen2.5-3B generation, Qwen2.5-7B blind label check dropping 42% disagreements) with near-duplicate removal and a sha256-locked, leak-checked test set.
- Served the fused 4-bit model through FastAPI with schema-validated JSON, retry and safe fallback: p50 496 ms, p95 545 ms and 1.1 GB peak memory over 500 requests.

Caveat to state in interviews: small, mostly AI-written data; scores are noisy (+/- a few points).
