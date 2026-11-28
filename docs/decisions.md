# Decisions

Each entry: what, why, and what would change it. Add your own as you go (the SOP wants ≥10).

1. **Base model: Qwen2.5-1.5B-Instruct (4-bit, mlx-community).** Small enough for 16 GB LoRA training, instruction-tuned, usable Hindi. 3B is an experiment (FT6), 0.5B is the dry-run model. *Revisit:* check for newer small models when you start and note the license (Qwen2.5-1.5B is Apache-2.0; Llama needs Meta's license).
2. **Handoff is a code rule, not a model output** (`configs/schema.py::HANDOFF_INTENTS`). Auditable, changeable without retraining, and keeps the label space about *meaning*, not business policy.
3. **Strict output schema (Pydantic, `extra=forbid`, amount must be a JSON number, order_id a string).** Strictness makes "valid JSON rate" meaningful; lax coercion would hide model mistakes.
4. **Invalid outputs count as wrong answers** in every metric (never skipped) so models that fail to produce JSON are not flattered.
5. **Macro-F1 is computed over intents present in the gold labels.** Weights rare intents equally; absent classes cannot silently zero the score on small slices (per-language / per-source).
6. **Slot F1 is micro F1 over (slot, value) pairs** with light normalisation (order_id: strip spaces + lowercase; amount: numeric compare; time_reference: lowercase/whitespace). Extra wrong slots hurt precision; missed ones hurt recall.
7. **Test set is built from parts and locked by sha256** (`src.freeze`). Any later change fails predict/clean/format. Test sources are tagged (`handwritten`, `realish`, `synthetic_verified`) to measure the synthetic-data gap.
8. **Leak threshold vs test = char-3-gram Jaccard ≥ 0.8; near-dup threshold within train = > 0.9.** Stricter for test because leakage inflates results. Short utterances are easily near-identical; expect some legitimate drops.
9. **Label check: Haiku re-labels blind in batches of 10; every disagreement goes to a CSV a human must resolve** (`--apply` refuses blank decisions).
10. **Checkpoint chosen by lowest validation loss, never test score** (`src.train`). Requires `save_every` to be a multiple of `steps_per_eval` (it is: 100/100) so each evaluated iteration has a checkpoint.
11. **Few-shot shots come from the seed set (1 per intent, fixed shuffle)**, never from test. Same shots for B2 and B3 so the comparison is about the model.
12. **Serving: own FastAPI wrapper (one generation at a time behind a lock).** The retry samples at temperature 0.3, because a greedy retry would repeat the same bad output. MLX on one GPU does not parallelise requests; "100 concurrent calls" needs multiple processes/machines or a batching server.
13. **Cost is computed only from `configs/pricing.json`**, which is deliberately left empty until you fill in current prices; the tool reports `null` rather than guessing.
14. **FT4 (data size) uses stratified subsets with iterations scaled to ~2 epochs** (250 / 750 / 1500) so the curve measures data, not training length.
15. **Real-ish friend data is never published** unless `--include-realish` is passed (consent), see `src/publish.py`.
