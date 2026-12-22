---
license: apache-2.0
base_model: mlx-community/Qwen2.5-1.5B-Instruct-4bit
library_name: gguf
language: [hi, en]
tags: [mlx, lora, qlora, intent-classification, slot-filling, hinglish, hindi]
---
# Samjho - Hinglish call-intent model (GGUF Q4_K_M)

Fine-tuned (LoRA on a 4-bit base, i.e. QLoRA, with MLX on a 16 GB Mac) to read one speech-to-text utterance from an Indian
online-store support call (Hinglish, Hindi or English) and return JSON: `{"intent", "slots", "language"}`.
Handoff to a human is a code rule on the intent, not a model output.

- **Base model:** `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (Apache-2.0)
- **Intended use:** 12 fixed intents, one domain (an online store's support line). Not a general assistant.
- **Training data:** 570 train / 78 validation examples: AI-written seeds + examples generated locally with Qwen2.5-3B, label-checked by mlx-community/Qwen2.5-7B-Instruct-4bit (disagreements dropped). No real caller data. Dataset: [KaranDevda/samjho-intents](https://huggingface.co/datasets/KaranDevda/samjho-intents)
- **Limitations:** synthetic-heavy training data with labels checked by a second model (not by people), no real caller data,
  12 fixed intents, one domain. The test set is small (278), so differences of a few points are noise.
- **Code:** https://github.com/KaranDevda/LLM

## Run it (CPU, llama.cpp)
```python
from llama_cpp import Llama
llm = Llama.from_pretrained("KaranDevda/samjho-1.5b-gguf", "samjho-1.5b-q4_k_m.gguf", n_ctx=512, verbose=False)
msgs = [{"role": "system", "content": 'Extract intent and slots from the caller utterance. Reply with JSON only.'}, {"role": "user", "content": "mera refund abhi tak nahi aaya"}]
print(llm.create_chat_completion(msgs, temperature=0, max_tokens=120)["choices"][0]["message"]["content"])
```
Q4_K_M quantization of the fused model. Its own test score is the `*_gguf_q4km` row below.

## Results (locked 278-example test set)

All rows: the locked 278-example test set (`data/test/test.jsonl`, sha256-checked).

| Run | Model | Intent macro-F1 | Slot F1 | Valid JSON | Handoff recall | p50 (ms) | p95 (ms) | Size on disk | Cost / 1,000 calls |
|---|---|---|---|---|---|---|---|---|---|
| b0_majority | majority | 0.013 | 0.000 | 100.0% | 0.0% | 0 | 0 | n/a | ₹0 |
| b1_tfidf_lr | tfidf | 0.868 | 0.770 | 100.0% | 89.9% | 0 | 0 | n/a | ₹0 |
| b2_qwen15b_fewshot | mlx-community/Qwen2.5-1.5B-Instruct-4bit | 0.783 | 0.671 | 91.4% | 66.7% | 1980 | 2123 | n/a | ₹0 |
| ft1_q15b_r8 | mlx-community/Qwen2.5-1.5B-Instruct-4bit | 0.892 | 0.712 | 98.9% | 89.9% | 769 | 952 | n/a | ₹0 |
| ft1_q15b_r8_fused | models/samjho-1.5b | 0.893 | 0.730 | 96.8% | 89.9% | 706 | 1060 | 0.88 GB | ₹0 |

## Model selection on the validation split (the test set is not used here)

Chosen = highest validation intent macro-F1 among the full-data 1.5B runs (FT1, FT2, FT3, FT5; ties: lower validation loss). FT4 (less data on purpose) and FT6 (3B) are reported, not candidates. Val loss of `ft5_nomask` includes prompt tokens, so it is not comparable to the others; its F1 is.

| Run | valid macro-F1 | valid slot F1 | valid JSON | best val loss | train examples | iters | best-val iter | peak mem (GB) | train time (min) |
|---|---|---|---|---|---|---|---|---|---|
| ft1_q15b_r8 **(chosen)** | 0.903 | 0.791 | 98.7% | 0.031 | 570 | 300 | 300 | 4.47 | 13.1 |

## best fine-tuned (chosen on the validation split): ft1_q15b_r8

| Slice | n | macro-F1 | accuracy | slot F1 |
|---|---|---|---|---|
| language: english | 81 | 0.942 | 0.938 | 0.791 |
| language: hindi | 83 | 0.786 | 0.795 | 0.571 |
| language: hinglish | 114 | 0.921 | 0.921 | 0.721 |
| source: handwritten | 44 | 0.868 | 0.864 | 0.667 |
| source: synthetic_verified | 234 | 0.897 | 0.893 | 0.722 |

Most confused (gold → pred, count): [['out_of_scope', 'greeting_smalltalk', 3], ['return_request', 'callback_request', 2], ['order_status', 'update_details', 2], ['order_status', 'complaint', 2], ['complaint', 'greeting_smalltalk', 2]]

## baseline: same base model, few-shot (no fine-tuning): b2_qwen15b_fewshot

| Slice | n | macro-F1 | accuracy | slot F1 |
|---|---|---|---|---|
| language: english | 81 | 0.862 | 0.827 | 0.745 |
| language: hindi | 83 | 0.625 | 0.639 | 0.588 |
| language: hinglish | 114 | 0.806 | 0.789 | 0.657 |
| source: handwritten | 44 | 0.763 | 0.727 | 0.750 |
| source: synthetic_verified | 234 | 0.788 | 0.761 | 0.656 |

Most confused (gold → pred, count): [['payment_issue', '__invalid__', 13], ['return_request', 'product_query', 8], ['out_of_scope', '__invalid__', 6], ['talk_to_human', 'out_of_scope', 6], ['out_of_scope', 'product_query', 4]]


Charts: results/charts/per_language.png, results/charts/latency_vs_f1.png
