---
license: cc-by-4.0
language: [hi, en]
task_categories: [text-classification]
---
# Samjho call-intent dataset

Utterances for 12 customer-support intents, mixed Hinglish (Roman), Hindi (Devanagari) and English.
**How it was made:** ~200 hand-written seed examples (written by an AI assistant, labelled against `docs/label_guide.md`) plus examples
generated locally with Qwen2.5-3B-Instruct (4-bit, MLX) using persona/mood/noise controls, schema-validated, with slot values required to
appear in the text, exact + near-duplicate removal (char-3-gram Jaccard > 0.9), blind re-labelling by Qwen2.5-7B-Instruct where every
disagreement (42%) was dropped automatically (model-vs-model agreement, **not human review**), and a leak check against the frozen
test set (not included here). Small: 338 train / 48 validation. Five intents have seed examples only. No real caller data.
