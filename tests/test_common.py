import json

from src.common import extract_first_json, jaccard, normalize_record, parse_output, shingles
from src.perturb import perturb_text
import random

GOOD = '{"intent": "refund_status", "slots": {"order_id": null, "amount": 500, "payment_method": null, "time_reference": null}, "language": "hinglish"}'


def test_extract_first_json_handles_noise_and_nesting():
    assert json.loads(extract_first_json("sure! ```json\n" + GOOD + "\n``` hope it helps")) ["intent"] == "refund_status"
    assert extract_first_json('{"a": "}"} trailing') == '{"a": "}"}'  # brace inside a string
    assert extract_first_json("no json here") is None
    assert extract_first_json('{"unbalanced": ') is None


def test_parse_output_valid_and_failures():
    out, err = parse_output(GOOD)
    assert err is None and out["slots"]["amount"] == 500
    assert parse_output("hello")[1] == "no_json"
    assert parse_output("{bad json}")[1] == "bad_json"
    out, err = parse_output('{"intent": "made_up", "language": "english"}')
    assert out is None and err.startswith("schema:")


def test_normalize_record_fills_all_slot_keys_and_id():
    r = normalize_record({"text": "  mera   refund kab aayega ", "intent": "refund_status", "language": "hinglish"}, "seed")
    assert r["text"] == "mera refund kab aayega" and set(r["slots"]) == {"order_id", "amount", "payment_method", "time_reference"} and r["id"]


def test_similarity_devanagari_not_destroyed():
    a, b = shingles("मेरा रिफंड अभी तक नहीं आया"), shingles("मेरा रिफंड अभी तक नहीं आया।")
    assert jaccard(a, b) == 1.0  # danda/punctuation ignored
    assert jaccard(shingles("order cancel karo"), shingles("refund kab aayega")) < 0.3


def test_perturb_is_seeded_and_changes_text():
    t = "mera payment kat gaya par order confirm nahi hua"
    assert perturb_text(t, random.Random(1)) == perturb_text(t, random.Random(1))
    assert any(perturb_text(t, random.Random(s)) != t for s in range(5))
