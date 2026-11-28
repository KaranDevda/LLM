import json

from src.baselines.tfidf_lr import extract_slots
from src.format_mlx import stratified_split, stratified_subset, to_chat
from src.common import INTENTS, load_records, ROOT
from src.serve import classify_text
from src.train import best_val, parse_log, pick_checkpoint


class FakeClf:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.temps = []

    def generate(self, text, temp=0.0, max_tokens=120):
        self.temps.append(temp)
        return self.outputs.pop(0)


GOOD = '{"intent": "complaint", "slots": {"order_id": null, "amount": null, "payment_method": null, "time_reference": null}, "language": "english"}'


def test_serve_ok_retry_and_fallback():
    r = classify_text(FakeClf([GOOD]), "this is bad")
    assert r["intent"] == "complaint" and r["handoff"] is True and not r["fallback"] and r["attempts"] == 1
    c = FakeClf(["garbage", GOOD])
    r = classify_text(c, "x")
    assert r["attempts"] == 2 and c.temps == [0.0, 0.3] and not r["fallback"]
    r = classify_text(FakeClf(["garbage", "more garbage"]), "x")
    assert r["fallback"] and r["intent"] == "out_of_scope" and r["handoff"] is False
    r = classify_text(FakeClf([]), "   ")  # junk/empty input never reaches the model
    assert r["fallback"] and r["attempts"] == 0


def test_regex_slots():
    s = extract_slots("upi se 2000 rupees kat gaye order 45821 kal shaam")
    assert (s["amount"], s["order_id"], s["payment_method"], s["time_reference"]) == (2000, "45821", "upi", "kal shaam")


def test_split_is_stratified_and_subset_keeps_intents():
    pool = []
    for k, i in enumerate(INTENTS):
        pool += [{"id": f"{k}-{j}", "text": f"{i} {j}", "intent": i, "slots": {}, "language": "english", "source": "seed"} for j in range(20)]
    train, valid = stratified_split(pool, 0.1, 0)
    assert len(train) + len(valid) == len(pool) and {r["intent"] for r in valid} == set(INTENTS)
    assert not {r["id"] for r in train} & {r["id"] for r in valid}
    sub = stratified_subset(train, 60, 0)
    assert len(sub) == 60 and {r["intent"] for r in sub} == set(INTENTS)


def test_seed_and_test_files_valid_and_disjoint():
    seed = load_records(ROOT / "data/seed/seed.jsonl", "seed")
    test = load_records(ROOT / "data/test/handwritten.jsonl", "handwritten")
    assert {r["intent"] for r in seed} == set(INTENTS) == {r["intent"] for r in test}
    assert not {r["text"] for r in seed} & {r["text"] for r in test}
    chat = to_chat(seed[:1])[0]["messages"]
    assert [m["role"] for m in chat] == ["system", "user", "assistant"] and json.loads(chat[2]["content"])["intent"]


LOG = """Iter 1: Val loss 2.500, Val took 1.0s
Iter 25: Train loss 1.900, Learning Rate 1.000e-04, It/sec 2.0, Tokens/sec 400.5, Trained Tokens 800, Peak mem 4.50 GB
Iter 100: Val loss 0.600, Val took 1.0s
Iter 200: Val loss 0.450, Val took 1.0s
Iter 300: Val loss 0.520, Val took 1.0s
Iter 300: Train loss 0.200, Learning Rate 1.000e-04, It/sec 2.1, Tokens/sec 410.0, Trained Tokens 2400, Peak mem 4.80 GB
"""


def test_train_log_parse_and_best_checkpoint(tmp_path):
    p = parse_log(LOG)
    assert best_val(p["val"]) == (200, 0.45) and p["peak_mem_gb"] == 4.8
    (tmp_path / "0000200_adapters.safetensors").write_bytes(b"best")
    (tmp_path / "adapters.safetensors").write_bytes(b"final")
    best_dir, _ = pick_checkpoint(tmp_path, 200, 300)
    assert (best_dir / "adapters.safetensors").read_bytes() == b"best"
