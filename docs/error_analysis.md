# Error analysis: FT1 v2 (adapter) on the locked 278-example test set

Source files: `results/ft1_q15b_r8/error_review.csv` (every test row with a wrong intent, wrong slots or invalid output),
`results/ft1_q15b_r8/error_tags.csv` (the same rows with a hand-assigned `cause_tag`) and
`results/ft1_q15b_r8/error_tag_counts.json` (counts, made by `python -m src.error_summary --run ft1_q15b_r8`).
Every one of the 55 rows was read and tagged with one cause.

## Counts

| cause | count | share |
|---|---|---|
| model_mistake | 23 | 42% |
| hindi_weakness | 18 | 33% |
| slot_format | 11 | 20% |
| unclear_label | 2 | 4% |
| two_intents | 1 | 2% |

By kind: 28 wrong intent, 24 slots only, 3 invalid outputs (an intent outside the 12 allowed).
By language: Hindi 25, Hinglish 20, English 10 (the test set has 83 Hindi, 114 Hinglish and 81 English examples).

How the tags were used: `hindi_weakness` = a clear Devanagari utterance the model got wrong (intent or a slot it finds in Roman script);
`slot_format` = right slot, wrong span (e.g. gold `kal subah 10 baje`, predicted `10 baje`); `model_mistake` = a clear utterance in
Roman script, often a word trap; `unclear_label` = the gold label itself is debatable; `two_intents` = two requests in one utterance.

## What the errors say (and what I would do next)

1. **Hindi in Devanagari is the weakest slice** (25 of 55 error rows, Hindi macro-F1 0.79 vs 0.92 Hinglish). Complaints and product questions written in Devanagari were often sent to `greeting_smalltalk` or `callback_request`. Train has only 112 Hindi examples; the next data should be Devanagari, especially for complaint and product_query.
2. **Time spans are cut short** (all 11 `slot_format` rows are `time_reference`): the model keeps `10 baje` and drops `kal subah`. The label guide says "phrase as spoken", so this is a real error; more training examples with full multi-word time phrases would fix it.
3. **`payment_method` is often missed** (8 rows: card / upi / netbanking named but the slot left null). With the short time spans, this is the main slot error behind the slot-F1 drop from v1 (0.763) to v2 (0.712). A likely cause to check: generated payment utterances whose slot was left empty; the label check only re-checks intents, so it should also check slots.
4. **Word traps:** "income tax *return*" -> return_request, "no *update* since yesterday" -> update_details. Adding near-miss examples (`make generate-hard`) targets exactly this.
5. **out_of_scope vs greeting_smalltalk** is the top confusion (3 rows: "sing a song", "a poem", "translate good night"). Only 30 out_of_scope examples reached train, because the label check dropped most generated ones; requests unrelated to the store need more examples.
6. Three invalid outputs (an intent name outside the 12) would be caught in serving by the schema check and the retry/fallback; they still count as wrong here.
7. Only 3 rows (unclear label, two intents) look like problems with the test labels rather than the model, so the test set is mostly sound; the model, not the labels, is the bottleneck.
