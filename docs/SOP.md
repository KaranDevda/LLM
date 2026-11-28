# SOP: Fine-tuning a Small LLM for Hinglish Call Intent (MLX LoRA on Mac)

Nov 22, 2026 · @Karan Devda

## Project overview

Fine-tune a small open-source LLM (1 to 3 billion parameters) on your Mac to read what a caller says in Hinglish, Hindi or English and return their intent and key details as JSON. Then prove, with measured numbers, how it compares with a large API model on accuracy, speed and cost. Working name: **Samjho** ("understand").

### In simple words

A big LLM like Claude knows everything but is slow and costs money on every call. A small model is fast and free to run but isn't good at your specific task out of the box. Fine-tuning is like coaching: you show the small model a few thousand examples ("mera refund abhi tak nahi aaya" → `refund_status`) until it becomes an expert at that one job.

LoRA makes this possible on a laptop. Instead of changing all 1.5 billion numbers in the model, you train small add-on layers with a few million numbers, so it fits in your Mac's memory. MLX is Apple's machine-learning library that runs this training efficiently on Apple Silicon.

### Example

Input (what a speech-to-text system heard): `bhaiya mera payment kat gaya par order confirm nahi hua order number 45821`

Output:

```json
{"intent": "payment_issue", "slots": {"order_id": "45821"}, "language": "hinglish"}
```

Your code then applies a simple rule: `payment_issue` means hand the call to a human.

### Why this project, for you

- **It tells one story with your Bizfy work.** In interviews you can say: "In production, the LLM round-trip was a latency bottleneck for intent-based handoff, so I tested whether a small fine-tuned model could do it faster." Use only your own synthetic and hand-written data, never Bizfy data or code.
- **It covers the full ML lifecycle:** task design, dataset building, baselines, training, evaluation, compression and deployment. Few freshers can show all of these.
- **It produces a public artefact:** a model and dataset on Hugging Face that anyone can try.

### Success metrics

These are starting targets. Report your real numbers even if they come out lower.

| Metric | What it measures | Target |
|---|---|---|
| Intent macro-F1 | Accuracy across all intents, weighting rare ones equally | 0.90 or more, and within 3 points of the large API model |
| Handoff recall | Share of calls that need a human which the model catches | 95% or more |
| Slot F1 | Correct extraction of order IDs, amounts and dates | 0.85 or more |
| Valid JSON rate | Outputs that parse and match the schema | 99% or more |
| Latency p50 on your Mac | Time to classify one utterance | Under 300 ms |
| Cost per 1,000 calls | Compared with the API model | Near zero when run locally |

## How it works

A straight pipeline: define the task, build data, measure baselines, train, measure again, then shrink and serve the model. The comparison in step 6 is what makes it a strong project rather than a tutorial.

1. **Define the task.** Fix the list of intents, the details (slots) to extract, and the exact JSON output format.
2. **Build the dataset.** Write about 300 realistic examples yourself, use Claude to generate a few thousand varied ones, then clean and check them. Keep a hand-verified test set the model never trains on.
3. **Measure baselines.** Score a simple classic-ML classifier, the small model with no training, and a large API model on the test set. Fine-tuning has to beat these numbers to be worth anything.
4. **Fine-tune with LoRA.** MLX loads the small model in 4-bit precision (to save memory), freezes it, and trains small LoRA adapter layers on your examples. Watch training and validation loss to see it learning without memorising.
5. **Evaluate.** Run the fine-tuned model on the same test set and compute accuracy, F1, JSON validity, handoff recall and latency.
6. **Compare and experiment.** Put every model side by side in one table, and try variations: more or less data, a 3B model, different LoRA settings.
7. **Fuse, quantize and serve.** Merge the adapter into the model, compress it to 4-bit, and serve it behind a small API that validates the JSON.
8. **Publish.** Upload the model, adapter and dataset to Hugging Face with clear cards, and write the README, demo and resume bullets.

### What LoRA actually does

A model layer multiplies its input by a big weight matrix W. LoRA keeps W frozen and learns two thin matrices A and B whose product is a small correction:

```
W' = W + (alpha / r) * B A
```

Here r (the rank, often 8 or 16) controls how many numbers the adapter has. For a 1.5B model, the adapter is usually well under 1% of the model's size, so it trains fast, uses little memory, and is saved as a file of tens of MB.

## Hardware fit and tech stack

A 16 GB Apple Silicon Mac comfortably fine-tunes a 1.5B model in 4-bit with LoRA, and can handle a 3B model with care. Start with 1.5B; move to 3B only as an experiment. All figures below are approximate. MLX prints the real peak memory during training, so record it.

### What your Mac can handle

| Model size | Training RAM (4-bit + LoRA, short inputs) | Disk | Training time for ~1,000 steps | Verdict |
|---|---|---|---|---|
| 0.5B | ~2–4 GB | ~1 GB | Minutes | Very fast; good for a first dry run |
| 1.5B | ~4–7 GB | ~2–4 GB | Roughly 15–60 min | **Main model** |
| 3B | ~7–11 GB | ~4–7 GB | Roughly 1–2 hours | Experiment; close other apps |
| 7–8B | ~12–15 GB | ~10–16 GB | Several hours | Too tight; skip |

**Rules for 16 GB:** close Chrome and other heavy apps while training, keep inputs short (`--max-seq-length 256` fits utterances easily), and use `--grad-checkpoint` if memory runs out. Keep at least 30 GB of disk free, delete old checkpoints you don't need, and remember the Hugging Face cache (`~/.cache/huggingface`) grows with every model you download.

### Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12 with uv | Standard for ML; reproducible environment |
| Training | `mlx-lm` (Apple MLX) | Built for Apple Silicon; LoRA and QLoRA from the command line |
| Base models | Qwen2.5-1.5B-Instruct (main), Llama-3.2-3B-Instruct or Qwen2.5-3B-Instruct (experiment) | Small, instruction-tuned, reasonable Hindi; 4-bit versions on the `mlx-community` Hugging Face page |
| Data generation | Claude API (Sonnet for generating, Haiku for checking) | Varied, realistic Hinglish at low cost |
| Classic baseline | scikit-learn (TF-IDF + logistic regression) | Shows you know when an LLM isn't needed |
| Validation | Pydantic | Strict JSON schema checking |
| Evaluation | pandas, scikit-learn metrics, matplotlib | F1, confusion matrices, charts |
| Serving | `mlx_lm.server` or a FastAPI wrapper; optionally GGUF + Ollama | Local API; GGUF runs on non-Mac machines too |
| Publishing | Hugging Face Hub | Public model, adapter and dataset |

Check for newer small models when you start, since they come out often. Pick one, note why in `decisions.md`, and check its license (Llama models require accepting Meta's license on Hugging Face).

## Repository and working with Claude

Use the same loop as the BankSaathi SOP: one phase at a time, plan before code, run everything yourself, then have Claude teach and quiz you. Keep every number traceable to a file in `results/`.

### Repository structure

```
samjho/
├── CLAUDE.md
├── README.md
├── Makefile              # make data, make baseline, make train, make eval, make serve
├── docs/
│   ├── SOP.md            # this document
│   ├── decisions.md
│   └── label_guide.md    # what each intent means, with edge cases
├── configs/
│   ├── schema.py         # Pydantic models: intents, slots, output
│   └── train/            # lora_q15b_r8.yaml, lora_q3b_r8.yaml, ...
├── data/
│   ├── seed/             # your hand-written examples
│   ├── synthetic/        # raw generated batches
│   ├── final/            # train.jsonl, valid.jsonl (MLX format)
│   └── test/             # test.jsonl, hand-verified, never trained on
├── src/
│   ├── generate.py       # synthetic data with Claude
│   ├── clean.py          # dedupe, validate, label check
│   ├── format_mlx.py     # convert to MLX chat format
│   ├── baselines/        # tfidf_lr.py, zero_shot.py, api_llm.py
│   ├── predict.py        # run any model on a dataset
│   ├── evaluate.py       # metrics, confusion matrix, per-language
│   └── serve.py          # FastAPI wrapper with JSON validation
├── adapters/             # gitignored; LoRA outputs
├── models/               # gitignored; fused and quantized models
└── results/              # one folder per run (committed)
```

### CLAUDE.md

```markdown
# Samjho – rules for Claude

Project: fine-tune a 1–3B LLM with MLX LoRA on a 16 GB Mac for Hinglish
call-intent + slot extraction, and compare against baselines.
Full plan: docs/SOP.md.

## Who I am
Full-stack dev learning ML engineering; newer to Python. I must
explain every line and every number in interviews.

## Rules
- One phase at a time. Plan first, wait for my OK, then code.
- Never train or tune on data/test/. Never let test examples leak
  into train (check for near-duplicates).
- Never invent metrics. Numbers come only from results/ files.
- Every training run uses a config file in configs/train/ and
  writes to its own results/<run>/ folder.
- Keep memory in mind: 16 GB unified RAM. Default to 4-bit base
  models and max-seq-length 256.
- Explain what you built and how I can verify it, then quiz me.
- Log decisions in docs/decisions.md.
```

### Phase prompt template

```
We're starting Phase <N>: <name> from docs/SOP.md. Read it and CLAUDE.md.
1. Give me a plan (files, functions, decisions with your recommendation).
2. Wait for my OK.
3. Build it with tests, run them, and show me how to check "Done when".
4. Teach me the core idea simply, then quiz me on the
   "Understand before moving on" questions one at a time.
```

---

## Phase 0: Environment setup

By the end of this phase, a 4-bit small model runs on your Mac and answers a prompt, which proves MLX works before you invest in data. Expect half a day.

### Steps

1. Confirm you have Apple Silicon: Apple menu → About This Mac should show M1, M2, M3 or M4. MLX does not run on Intel Macs.
2. Install Xcode command-line tools (`xcode-select --install`), Homebrew, uv and Git.
3. Create the repo, then `uv init` and `uv add mlx-lm scikit-learn pandas pydantic anthropic matplotlib fastapi uvicorn huggingface_hub`.
4. Create a Hugging Face account and run `huggingface-cli login`. Create an Anthropic API key with a monthly spend limit, stored in `.env`.
5. Smoke test with a 4-bit model from the `mlx-community` page:

```bash
uv run mlx_lm.generate \
  --model mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --prompt "Classify the intent: mera refund kab aayega?" \
  --max-tokens 50
```

6. Note the tokens-per-second and peak memory it prints. That is your first data point for the README.

### Prompt for Claude

```
Set up Phase 0 for an MLX project with uv. Create the folder
structure from the SOP, a Makefile, .gitignore (adapters/, models/,
.env, HF cache), .env.example and a smoke_test.py that loads the 4-bit
Qwen2.5-1.5B-Instruct model with mlx_lm, generates once, and prints
latency and memory. Explain what "4-bit" and "unified memory" mean
on a Mac.
```

### Done when

- [ ] The smoke test generates text and prints speed and memory
- [ ] Hugging Face login and Anthropic key both work
- [ ] First commit pushed

### Understand before moving on

- What does 4-bit quantization trade away, and why does it make training fit in 16 GB?
- What is unified memory on Apple Silicon, and why does it help ML on a laptop?
- What is the difference between a base model and an "Instruct" model?

---

## Phase 1: Define the task

By the end of this phase, you have a fixed list of 12 intents, 4 slots, a strict output schema and a written label guide. Clear definitions are what make the labels consistent, and consistent labels matter more than model choice. Expect 1 to 2 days.

### Domain

Customer-support calls for a generic Indian online store with UPI and card payments. Inputs look like speech-to-text output: lowercase, little punctuation, mixed Hindi and English, occasional transcription errors.

### Intents

| Intent | Example | Hand off to human? |
|---|---|---|
| `order_status` | order kab tak aayega | No |
| `cancel_order` | mujhe ye order cancel karna hai | No |
| `refund_status` | refund abhi tak nahi aaya | No |
| `return_request` | product kharab hai wapas karna hai | No |
| `payment_issue` | paisa kat gaya order nahi hua | Yes |
| `complaint` | delivery boy ne bahut badtameezi ki | Yes |
| `talk_to_human` | kisi insaan se baat karao | Yes |
| `update_details` | address change karna hai | No |
| `product_query` | ye phone 5G hai kya | No |
| `callback_request` | baad mein call karna 6 baje | No |
| `greeting_smalltalk` | hello haan ji bolo | No |
| `out_of_scope` | aaj mausam kaisa hai | No |

### Slots

- **order_id:** digits or alphanumeric, as heard ("45821", "OD 7731").
- **amount:** a number in rupees, normalised ("paanch sau" becomes 500).
- **payment_method:** one of `upi`, `card`, `netbanking`, `cod`, `wallet`.
- **time_reference:** the phrase as spoken ("kal shaam", "6 baje"); don't convert it to a date.

### Output schema

```json
{"intent": "payment_issue",
 "slots": {"order_id": "45821", "amount": 500, "payment_method": "upi", "time_reference": null},
 "language": "hinglish"}
```

The handoff decision is **not** predicted by the model. Your code maps intents to handoff using the table above. This keeps the business rule auditable and changeable without retraining, which is a good design point to mention in interviews.

### Steps

1. Write `configs/schema.py` with Pydantic models and enums for intents, slots and language.
2. Write `docs/label_guide.md`: a definition per intent, 3 examples, and edge-case rules. For example: "refund nahi aaya, bahut bura service" counts as `complaint` if anger is the main point, otherwise `refund_status`. If an utterance has two intents, label the one the caller needs solved first.
3. Write 20 tricky examples by hand and label them using only the guide. Wherever you hesitate, update the guide.

### Done when

- [ ] The schema validates good examples and rejects bad ones (with tests)
- [ ] The label guide covers every intent and at least 10 edge cases
- [ ] 20 tricky examples are labelled without contradicting the guide

### Understand before moving on

- Why keep handoff as a code rule instead of a model output?
- Why include `out_of_scope` and `greeting_smalltalk`?
- What happens to model quality if two people label the same sentence differently?

---

## Phase 2: Build the dataset

By the end of this phase, you have about 3,000 training, 400 validation and 600 test examples in MLX chat format, with a test set that is hand-verified and closer to real speech than the training data. This is the longest phase and the one that decides your final quality. Expect 5 to 7 days.

### Target size and mix

| Split | Size | Source | Rule |
|---|---|---|---|
| Train | ~3,000 | Seed + synthetic, cleaned | Balanced: at least 150 per intent |
| Validation | ~400 | Same mix as train | Used to watch overfitting during training |
| Test | ~600 | Hand-written, collected from friends with consent, and hand-verified synthetic | Never trained or tuned on; near-duplicates of train removed |

Across all splits, aim for about 50% Hinglish (Roman script), 25% Hindi (Devanagari) and 25% English.

### Steps

1. **Seed set (about 300).** Write examples yourself, about 25 per intent, the way people actually talk on calls: filler words ("haan", "matlab", "bhaiya"), no punctuation, spelling variants ("nahi", "nhi", "nai"), and some transcription errors.
2. **Real-ish test data (about 200).** Ask 10 to 15 friends or family to say or type how they'd describe each problem. Get their consent, strip personal details, and label it yourself. This is the most valuable data you'll have.
3. **Synthetic generation.** Have Claude generate batches per intent with explicit variety: personas (student, shopkeeper, elderly caller), mood (calm, angry, confused), code-mixing level, length, slot presence, and noise. Always include 5 seed examples in the prompt as style anchors, and request JSON output.
4. **Hard examples.** Generate near-miss pairs on purpose (refund_status vs complaint, cancel_order vs return_request) and utterances with two intents, labelled with the guide's rule.
5. **Clean.** Validate every record against the schema, drop exact duplicates and near-duplicates (for example, character 3-gram similarity above 0.9), and drop examples that just copy the seed.
6. **Label check.** Have a second model (Haiku) re-label every synthetic example without seeing the original label. Review every disagreement yourself, fix it or drop it, and record the disagreement rate.
7. **Split and leak-check.** Build the test set first and freeze it, then remove anything in train or validation too similar to a test example.
8. **Format for MLX.** Write `train.jsonl` and `valid.jsonl` in chat format. Use the same short system prompt in training and at inference:

```json
{"messages": [
  {"role": "system", "content": "Extract intent and slots from the caller utterance. Reply with JSON only."},
  {"role": "user", "content": "bhaiya mera payment kat gaya par order confirm nahi hua order number 45821"},
  {"role": "assistant", "content": "{\"intent\": \"payment_issue\", \"slots\": {\"order_id\": \"45821\", \"amount\": null, \"payment_method\": null, \"time_reference\": null}, \"language\": \"hinglish\"}"}
]}
```

9. **Dataset report.** Show counts per intent, language and split; the label-check disagreement rate; and 10 random examples per split.

**Terms note:** read Anthropic's usage policies and terms on using model outputs as training data before you start, and mention in your dataset card how the data was made. A small, task-specific classifier for a portfolio project is very different from building a general competing model, but check rather than assume.

### Prompt for Claude

```
Build Phase 2. Write generate.py that calls the Claude API per intent
with variety controls (persona, mood, code-mix level, noise, slots),
5 seed examples as style anchors, and JSON output validated by
configs/schema.py. Write clean.py (schema check, dedupe, near-dup
removal, leak check against data/test) and a label-check step that
re-labels with Haiku and writes disagreements to a CSV for me to
review. Write format_mlx.py and a dataset report. Don't touch
data/test except to read it for the leak check.
```

### Done when

- [ ] The test set is frozen, hand-verified and includes the real-ish examples
- [ ] Every intent has at least 150 training examples
- [ ] Label-check disagreements have all been reviewed
- [ ] The leak check finds no near-duplicates between train and test
- [ ] The dataset report is committed in `results/data_report/`

### Understand before moving on

- Why should the test set be more "real" than the training data?
- What is data leakage, and how would it inflate your results?
- Why does balancing intents matter, and what does macro-F1 do about imbalance?
- What is the risk of training only on one model's synthetic data?

---

## Phase 3: Baselines to beat

By the end of this phase, you know exactly what fine-tuning has to beat: four baselines scored on the frozen test set with one shared evaluation script. Without baselines, a fine-tuned score of "92%" means nothing. Expect 2 to 3 days.

### The baselines

| Id | Baseline | What it tells you |
|---|---|---|
| B0 | Always predict the most common intent | The floor; any real model must beat this easily |
| B1 | TF-IDF (character n-grams) + logistic regression | Classic ML; often surprisingly strong. If it nearly matches the LLM, say so honestly |
| B2 | Small model (Qwen2.5-1.5B, 4-bit), no fine-tuning, few-shot prompt | How much fine-tuning actually adds |
| B3 | Large API model (Claude Haiku and Sonnet), few-shot prompt | The quality bar, plus its latency and cost per call |

B1 predicts intent only; give it a regex-based slot extractor so slot scores are comparable, or report it as intent-only. Character n-grams handle Hinglish spelling variants ("nahi", "nhi") better than word features.

### Steps

1. **Shared evaluation script.** Write `predict.py`, which takes any model and writes predictions to `results/<run>/predictions.jsonl`, and `evaluate.py`, which computes every metric from that file. Every model goes through the same script.
2. **Robust parsing.** For LLM outputs, extract the first JSON object, validate it with Pydantic, and count failures as wrong answers (and in the valid-JSON rate). Never silently skip failures.
3. **Run B0 to B3,** recording latency per call and, for B3, the token counts to compute cost.
4. **Error look.** Read 30 B2 and B3 errors. They often reveal unclear labels you should fix in the guide before training (fix the guide, never the test set to match a model).

### Prompt for Claude

```
Build Phase 3. Write predict.py (model-agnostic, writes predictions
jsonl with latency per example), evaluate.py (intent accuracy, macro-F1,
per-intent F1, confusion matrix PNG, slot F1, valid-JSON rate, handoff
recall via the intent->handoff map, per-language breakdown, latency
p50/p95, cost), and baselines B0-B3. Use char n-gram TF-IDF for B1.
Explain macro-F1 vs accuracy with a small worked example.
```

### Done when

- [ ] B0 to B3 each have a `results/` folder with predictions and a summary
- [ ] Confusion matrices saved, and you can name the two most-confused intents
- [ ] B3's cost per 1,000 calls and latency recorded

### Understand before moving on

- Why can accuracy look good while macro-F1 looks bad?
- Why is handoff recall more important here than handoff precision?
- If TF-IDF scores 0.88 and the fine-tuned LLM scores 0.91, is fine-tuning worth it? What else would you weigh?

---

## Phase 4: LoRA fine-tuning with MLX

By the end of this phase, you have a trained LoRA adapter for the 1.5B model, chosen by validation loss, with its training curve and peak memory recorded. Do a 0.5B dry run first so mistakes cost minutes, not hours. Expect 3 to 4 days, including experiments.

### Training config

Save it as `configs/train/lora_q15b_r8.yaml`. Flag and key names change between mlx-lm versions, so check `mlx_lm.lora --help` and the repo's example config before running.

```yaml
model: mlx-community/Qwen2.5-1.5B-Instruct-4bit   # 4-bit base = QLoRA
train: true
data: data/final                # contains train.jsonl and valid.jsonl
fine_tune_type: lora
num_layers: 16                  # how many top layers get LoRA adapters
batch_size: 4
iters: 1500                     # ~2 epochs over 3,000 examples
learning_rate: 1e-4
max_seq_length: 256
mask_prompt: true               # learn only from the assistant's JSON
grad_checkpoint: false          # set true if you run out of memory
steps_per_report: 25
steps_per_eval: 100
val_batches: 25
save_every: 100
adapter_path: adapters/q15b_r8
seed: 42
lora_parameters:
  rank: 8
  scale: 20.0
  dropout: 0.05
```

Run it with `uv run mlx_lm.lora -c configs/train/lora_q15b_r8.yaml`.

### Steps

1. **Dry run** on a 0.5B 4-bit model with 200 iterations to check data format, memory and the full pipeline end to end.
2. **Main run** with the config above. Save the console log (training loss, validation loss, tokens per second, peak memory) to `results/<run>/train_log.txt`, and plot both losses.
3. **Read the curves.** Training loss falling while validation loss rises means overfitting: use the checkpoint with the lowest validation loss, or train fewer iterations. Both losses staying high means the model isn't learning: check the data format or raise the learning rate.
4. **Quick check.** Run `mlx_lm.generate` with `--adapter-path` on 10 test-style sentences and confirm the output is clean JSON.
5. **Experiments,** one config file each, keeping the best checkpoint by validation loss (never by test score):

| Run | Change | Question it answers |
|---|---|---|
| FT1 | The config above | Main result |
| FT2 | Learning rate 5e-5 and 2e-4 | How sensitive is training? |
| FT3 | Rank 4 and 16 | Does adapter size matter for this task? |
| FT4 | 500, 1,500 and 3,000 training examples | How much data do you really need? (Makes a great chart) |
| FT5 | `mask_prompt` off | Does training on the prompt tokens hurt? |
| FT6 | 3B model, best settings | Is the bigger model worth the memory and latency? |

### Prompt for Claude

```
Build Phase 4. Create the training config from the SOP (check the
current mlx_lm.lora flags first), a script that runs a config, saves
the log and plots train/val loss, and a checkpoint picker that selects
the adapter with the lowest validation loss. Start with the 0.5B dry
run. Before training, explain LoRA rank, scale, num_layers and
mask_prompt in simple terms, and what overfitting looks like on the
loss plot.
```

### Done when

- [ ] Dry run and main run both complete within your Mac's memory
- [ ] Loss plot saved; the chosen checkpoint is justified by validation loss
- [ ] 10 quick-check outputs are valid JSON
- [ ] At least FT1 to FT4 completed, each with its config and log

### Understand before moving on

- What exactly gets trained in LoRA, and what stays frozen?
- What does `mask_prompt` change about the loss?
- Why choose checkpoints by validation loss and not test score?
- What did your data-size experiment show, and what does that mean for collecting more data?

---

## Phase 5: Evaluation and comparison

By the end of this phase, one table compares every model on quality, speed, size and cost, and a short written error analysis explains what the numbers mean. This table is the headline of your README and your interview story. Expect 3 days.

### The comparison table

Fill it only from `results/` files, never by hand.

| Model | Intent macro-F1 | Slot F1 | Valid JSON | Handoff recall | p50 latency | p95 latency | Size on disk | Cost / 1,000 calls |
|---|---|---|---|---|---|---|---|---|
| B1 TF-IDF + LR | | | n/a | | | | | ₹0 |
| B2 Qwen 1.5B, few-shot | | | | | | | | ₹0 |
| B3 Claude Haiku, few-shot | | | | | | | n/a | |
| B3 Claude Sonnet, few-shot | | | | | | | n/a | |
| FT1 Qwen 1.5B + LoRA | | | | | | | | ₹0 |
| FT6 3B + LoRA | | | | | | | | ₹0 |

Measure local latency on your Mac with other apps closed, after a few warm-up calls, over at least 200 test utterances. API latency includes the network, so note your connection when reporting it.

### Also report

- **Per-language breakdown** (Hinglish, Hindi, English) for the best fine-tuned model and the best API model.
- **Real-ish vs synthetic test subsets.** If the model does much better on synthetic test data, that reveals a synthetic-data gap. It's an honest and impressive finding.
- **Confusion matrix** for the fine-tuned model, plus the three most-confused intent pairs with examples.
- **Data-size curve** from FT4: macro-F1 against the number of training examples.
- **Robustness check:** take 50 test utterances, add typos or drop words, and measure how much F1 falls for each model.

### Error analysis

Read every wrong prediction from the best fine-tuned model and tag the cause: unclear label, two intents in one utterance, slot formatting, a Hindi or Devanagari weakness, transcription noise, or a true model mistake. Count the tags and write 5 to 10 sentences on what you'd do next.

### Prompt for Claude

```
Build Phase 5. Write compare.py that reads every results/<run>/summary.json
and produces the comparison table as markdown, plus charts: data-size
curve, per-language F1 grouped bars, and latency vs F1 scatter.
Add the robustness check and the real-ish vs synthetic split. Create an
error_review.csv of wrong predictions for me to tag by hand.
```

### Done when

- [ ] Comparison table generated from results, and every number traceable
- [ ] Charts saved in `results/charts/`
- [ ] Error analysis written in `docs/error_analysis.md`

### Understand before moving on

- In one sentence, when should a company use your fine-tuned model instead of the API model?
- What is your model's single biggest weakness, and what would fix it?
- Why is latency measured at p95 as well as p50?

---

## Phase 6: Fuse, quantize and serve

By the end of this phase, your fine-tuned model runs as a small local API that always returns schema-valid JSON plus the handoff decision, and you have a portable version for non-Mac machines. Expect 2 to 3 days.

### Steps

1. **Fuse.** Merge the adapter into the base model with `mlx_lm.fuse --model <base> --adapter-path adapters/<best> --save-path models/samjho-1.5b`. A fused model is a single model you can load without the adapter.
2. **Re-evaluate after fusing and quantizing.** Run the test set again on the fused 4-bit model and confirm the scores match the adapter version (small differences are fine; record them). Quantization can quietly cost accuracy, so always measure.
3. **API wrapper.** Write a FastAPI `POST /classify` that runs the model, extracts and validates the JSON with Pydantic, retries once on invalid output, and falls back to `{"intent": "out_of_scope"}` if it fails again. The response adds `handoff: true/false` from the code rule and `latency_ms`. Load the model once at startup.
4. **Alternative server.** Try `mlx_lm.server`, which offers an OpenAI-compatible endpoint, and note the trade-offs against your wrapper.
5. **Portable version (optional).** Convert the fused model to GGUF with llama.cpp's conversion script and run it with Ollama or llama.cpp, so it also runs on Linux or Windows. Re-check accuracy after conversion.
6. **Load test.** Send 500 requests and record p50 and p95 latency and memory use.

### Prompt for Claude

```
Build Phase 6. Fuse the best adapter, re-run the evaluation on the
fused model, and build serve.py (FastAPI) with JSON extraction,
Pydantic validation, one retry, a safe fallback, the intent->handoff
rule and latency in the response. Add a load-test script. Then walk me
through optional GGUF conversion for Ollama and how to verify accuracy
after conversion.
```

### Done when

- [ ] Fused model scores within about 1 point of the adapter version
- [ ] `/classify` returns valid JSON for every test utterance, including junk input
- [ ] Load-test latency and memory recorded

### Understand before moving on

- What is the difference between an adapter and a fused model, and when would you keep them separate? (Hint: several adapters, one base model.)
- Why validate output in code even after fine-tuning?
- How would this model plug into a real-time voice pipeline like the one at Bizfy?

---

## Phase 7: Publish, README, demo and resume

By the end of this phase, anyone can download your model from Hugging Face, read exactly how it was built and how well it works, and watch a two-minute demo. Expect 2 days.

### Hugging Face

- **Model repo** with the fused MLX model, the LoRA adapter, and the GGUF file if you made one. Upload with `huggingface_hub`.
- **Model card:** intended use, base model and its license, training data summary, the comparison table, per-language results, limitations (synthetic-heavy data, 12 fixed intents, one domain), and how to run it in three lines.
- **Dataset repo** with train and validation splits plus a dataset card explaining how it was generated, checked and cleaned. Leave out any real-ish examples from friends unless they agreed to publication.

### README outline

1. One-line pitch, with links to the model and demo video
2. The problem: why a small fine-tuned model for call intent
3. Headline result: e.g. "within X F1 of Claude Sonnet at Y× lower latency, running on a laptop"
4. The comparison table and charts (data-size curve, latency vs F1)
5. How the data was built and checked
6. Training setup: model, LoRA settings, hardware, peak memory, training time
7. Error analysis and limitations
8. Reproduce it: setup, data, train, eval, serve

### Demo video (2 minutes)

Show `/classify` on a few live Hinglish, Hindi and English inputs (including one tricky one), the latency next to an API call, the comparison table, and the data-size chart. Narrate what you measured and what surprised you.

### Resume bullets (fill X, Y, Z only from your results)

**Samjho – Fine-tuned Small LLM for Hinglish Call Intent** | Python, MLX, LoRA/QLoRA, Qwen2.5, scikit-learn, FastAPI, Hugging Face

- Fine-tuned a 1.5B-parameter LLM with 4-bit LoRA on a 16 GB MacBook to extract call intent and slots from Hinglish, Hindi and English, reaching X macro-F1 across 12 intents.
- Built a 4,000-example dataset from hand-written, crowd-collected and LLM-generated utterances, with model-assisted label checks and leak-free train/test splits.
- Benchmarked against TF-IDF, zero-shot and Claude API baselines: matched the API model within X F1 points at Y× lower latency (Z ms p50) and near-zero cost per call.
- Published the model, adapter and dataset on Hugging Face and served it via FastAPI with schema-validated JSON output.

### Skills to add once it's built

Fine-tuning, LoRA/QLoRA, MLX, Hugging Face (Transformers, Hub), synthetic data generation, scikit-learn, model evaluation (F1, confusion matrices), quantization.

---

## Interview prep

If you can answer these without notes, using your own numbers and examples, you can defend this project against a senior ML interviewer. Practise out loud and ask Claude to play a tough interviewer who keeps asking "why?".

### Your two-minute story

The problem (slow, costly LLM calls for a simple, frequent decision in voice calls), your approach (fine-tune a small model with LoRA on a laptop), how you built trustworthy data, the comparison result with numbers, the biggest weakness you found, and what you'd do next.

### Questions to master

**Fine-tuning and LoRA**

- Why fine-tune instead of just prompting a small model, or using RAG?
- Explain LoRA: what are A, B, rank and scale? Why does it use so little memory?
- What is QLoRA, and what does the 4-bit base model cost you?
- How did you pick learning rate, rank and iterations? What did your experiments show?
- How did you detect and avoid overfitting?

**Data**

- How did you build the dataset, and how do you know the labels are right?
- What are the risks of synthetic data, and how did you measure them?
- How did you prevent train/test leakage?

**Evaluation**

- Why macro-F1? Why is handoff recall your most important metric?
- Your TF-IDF baseline scored X. Why is the LLM worth it, or is it?
- What were the most-confused intents, and why?

**Production**

- Why is the handoff rule in code instead of the model?
- How do you guarantee valid JSON?
- How would you serve this to 100 concurrent calls? CPU, GPU, or Mac?
- How would you add a new intent next month?
- How would this plug into your voice pipeline, and what latency would it save?

---

## Timeline and final checklist

At about 12 to 15 hours a week alongside your job, plan on 5 weeks. If time runs short, cut the 3B experiment and GGUF export, never the hand-verified test set or the baselines.

1. **Week 1:** Phase 0 and Phase 1 (setup, intents, schema, label guide), and start writing seed examples
2. **Week 2:** Phase 2 (seed, real-ish test data from friends, synthetic generation, cleaning, label check)
3. **Week 3:** Phase 3 and Phase 4 (baselines, dry run, main training run, first experiments)
4. **Week 4:** Finish the Phase 4 experiments, then Phase 5 (comparison table, charts, error analysis)
5. **Week 5:** Phase 6 and Phase 7 (fuse, serve, Hugging Face, README, demo, resume)

### Final checklist

- [ ] Model, adapter and dataset are public on Hugging Face with complete cards
- [ ] README shows the comparison table, charts and how to reproduce everything
- [ ] Every number on your resume matches a file in `results/`
- [ ] Test set was never used for training or checkpoint selection
- [ ] `docs/decisions.md` has at least 10 decisions with reasons
- [ ] Two-minute demo video posted on LinkedIn
- [ ] You can answer every interview question above without notes
