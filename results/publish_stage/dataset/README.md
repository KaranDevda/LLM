---
license: cc-by-4.0
language: [hi, en]
task_categories: [text-classification]
pretty_name: Samjho call-intent dataset
---
# Samjho call-intent dataset

Utterances for 12 customer-support intents of an Indian online store, mixed Hinglish (Roman script), Hindi (Devanagari)
and English, each labelled with `intent`, `slots` (order_id, amount, payment_method, time_reference) and `language`.

**Size:** 570 train / 78 validation. Sources (train): synthetic 398, seed 172. The locked test set is **not** included.

**How it was made**
1. 200 seed examples, written by an AI assistant and labelled against the project's label guide (`docs/label_guide.md`).
2. Synthetic examples generated locally with Qwen2.5-3B-Instruct (4-bit, MLX) using persona / mood / noise controls,
   schema-validated, slot values required to appear in the text. 1129 generated.
3. Cleaning: exact and near-duplicate removal (char-3-gram Jaccard > 0.9) and removal of copies of seed examples
   (889 kept).
4. Label check: a second, larger local model (mlx-community/Qwen2.5-7B-Instruct-4bit) re-labelled every synthetic example without seeing our label.
   387 of 839 (46%) disagreed and were dropped automatically; examples it could not label were dropped too. This is
   model-vs-model agreement, **not human review**.
5. Leak check: anything too similar to a test example (char-3-gram Jaccard >= 0.8) was removed (3 removed).
6. Stratified split into train / validation.

No real caller data. Per-intent counts are in `counts.json`.
