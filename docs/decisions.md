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
16. **Everything runs free and locally (no Anthropic key, no paid API).** Synthetic data comes from Qwen2.5-3B-Instruct (4-bit, MLX); labels are checked blind by Qwen2.5-7B-Instruct (4-bit). *Revisit:* with API budget, Claude would give cleaner Hinglish/Hindi and far fewer label disagreements.
17. **Label-check disagreements are auto-dropped (`--apply --auto-drop`)**, not hand-reviewed: 119 of 283 checked (42.0%) disagreed, 24 were unlabelled. Only examples where generator and checker agree are kept. This is model-vs-model agreement, not human verification.
18. **Test set = 164 examples (44 handwritten + 120 written by Claude and labelled against the label guide), locked by sha256.** Far below the SOP's ~600, no friends' real-ish data, so scores are noisy (one example ≈ 0.6 points). The 120 are tagged `synthetic_verified`, not human speech.
19. **Training data is small: 338 train / 48 valid** (204 seed examples + filtered synthetic; per-intent counts in results/data_report/merge_stats.json, all below the SOP's 150 minimum). Generation was stopped early for time, so update_details, product_query, callback_request, greeting_smalltalk and out_of_scope have only seed examples. No hard near-miss set was generated.
20. **B3 (large-model baseline) was NOT run.** The Claude baselines need a paid API; the free stand-in (Qwen2.5-7B few-shot) stalled on this 16 GB Mac (30 min, swapping) and was killed. Reported as skipped, not estimated.
21. **Only FT1 (rank 8, 200 iters ≈ 2 epochs of 338 examples) was trained** plus a 0.5B dry run. FT2-FT6 experiments (learning rate, rank, data size, mask, 3B) were not run.
22. **Bug fixed:** the installed mlx-lm prints a new log table, so `src.train.parse_log` found no val losses and the first evaluation used the final checkpoint. The parser now handles both formats; the best-val checkpoint (iter 150, val loss 0.025) was selected and FT1 was re-evaluated. Peak memory is not printed by this mlx-lm format and is left empty, not guessed.
23. **Phase 6:** fused 4-bit model scores macro-F1 0.886 vs 0.901 for the adapter (-1.5 pts; valid JSON 99.4%), so serving uses the fused model but the adapter stays the reference. Load test: 500 sequential requests, p50 496 ms, p95 545 ms, 2% fallback, 1.08 GB MLX peak. GGUF/Ollama and `mlx_lm.server` comparison skipped (optional in the SOP).
24. **Phase 7:** README, model/dataset cards and resume bullets carry only numbers from results/; the dataset card was rewritten because the template claimed Claude generation and human review that did not happen. Hugging Face upload NOT done (public and hard to undo; needs the user's account), demo video not recorded.

25. **Optional paid TTS (2026-11-30).** Overrides the free-only rule for the voice feature only; see details below.

## 2026-11-30 - Optional paid TTS (ElevenLabs/Cartesia)
User explicitly asked for realistic Hindi/English/Hinglish voice via ElevenLabs or Cartesia API keys. This overrides the earlier free-only rule for the voice feature ONLY; training, evaluation and the classifier stay free and local. Keys live in .env (git-ignored), used server-side by src/tts.py via POST /tts. With no key the chat falls back to the free browser voice.


26. **Chat history (2026-12-01).** `web/chat.html` now keeps every conversation in browser localStorage (50 chats max) with a History drawer. Browser-only, no server storage.
27. **FT2/FT3/FT5 run on the 338-example set (2026-12-01).** FT4 (n500/1500/3000) cannot run: only 338 train examples exist, so those subsets would not be bigger. FT6 (3B) not run: memory/time on 16 GB. Results: see results/comparison.md.
28. **Test set expanded 164 -> 278 (2026-12-01).** Added 114 examples (about 9-10 per intent, written by Claude against docs/label_guide.md, tagged `synthetic_verified`, not human speech). 6 candidates with char-3-gram Jaccard >= 0.8 against train/seed/test were dropped. Test set re-locked (new sha256), so older scores on 164 examples are NOT comparable with new scores on 278; FT1 must be re-evaluated. Still below the SOP's ~600.
29. **Everything re-scored on the 278-example test set (2026-12-01).** FT1 adapter 0.891 macro-F1 (was 0.901 on 164), fused 0.877, TF-IDF 0.845, few-shot 0.783, majority 0.013; handoff recall 95.7% (was 100%). The FT2-FT6 experiments and the extra-data pipeline were stopped (FT2 half-run folder deleted), so the model is still trained on 338 examples. `src.compare` now skips non-evaluation summaries (loadtest) that crashed it.
