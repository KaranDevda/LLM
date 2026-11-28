import json

from src.evaluate import evaluate_run, norm_slot, slot_scores


def row(i, gold_intent, pred_intent, gold_slots=None, pred_slots=None, valid=True, lang="hinglish"):
    full = lambda s: {"order_id": None, "amount": None, "payment_method": None, "time_reference": None, **(s or {})}  # noqa: E731
    return {
        "id": str(i), "text": f"t{i}", "source": "handwritten",
        "gold": {"intent": gold_intent, "slots": full(gold_slots), "language": lang},
        "pred": {"intent": pred_intent, "slots": full(pred_slots), "language": lang} if valid else None,
        "valid": valid, "latency_ms": 10.0 + i, "input_tokens": None, "output_tokens": None, "error": None if valid else "no_json", "raw": "",
    }


def test_slot_normalisation():
    assert norm_slot("order_id", "OD 7731") == "od7731"
    assert norm_slot("amount", 500) == norm_slot("amount", 500.0)
    assert norm_slot("time_reference", " Kal  Shaam ") == "kal shaam"


def test_slot_f1_counts_missing_and_wrong():
    rows = [
        row(1, "order_status", "order_status", {"order_id": "1"}, {"order_id": "1"}),  # tp
        row(2, "order_status", "order_status", {"order_id": "2"}, {"order_id": "9"}),  # fp + fn
        row(3, "order_status", "order_status", {"amount": 5}, None),  # fn
    ]
    s = slot_scores(rows)
    assert (round(s["precision"], 3), round(s["recall"], 3)) == (0.5, 0.333)


def test_evaluate_run_end_to_end(tmp_path):
    rows = [
        row(1, "payment_issue", "payment_issue"),
        row(2, "payment_issue", "refund_status"),  # missed handoff
        row(3, "complaint", "complaint", valid=False) | {"pred": None},  # invalid => wrong + missed handoff
        row(4, "order_status", "order_status"),
        row(5, "order_status", "order_status"),
        row(6, "refund_status", "refund_status"),
    ]
    (tmp_path / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "meta.json").write_text(json.dumps({"type": "mlx", "model": "x"}))
    s = evaluate_run(tmp_path, pricing={})
    assert s["intent_accuracy"] == 4 / 6
    assert s["valid_json_rate"] == 5 / 6
    assert s["handoff_recall"] == 1 / 3  # only row 1 of the 3 gold-handoff calls
    assert s["cost_per_1000_calls_inr"] == 0.0
    assert (tmp_path / "confusion_matrix.png").exists() and (tmp_path / "error_review.csv").exists()
    assert s["top_confusions"][0][2] == 1
