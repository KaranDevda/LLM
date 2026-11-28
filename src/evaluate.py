"""Compute every metric from results/<run>/predictions.jsonl.

Definitions (so every number is explainable):
- Invalid output (unparseable / schema-invalid / API failure) counts as a WRONG answer everywhere.
- intent macro-F1: mean of per-intent F1 over intents present in the gold labels.
- slot F1: micro F1 over (slot, value) pairs. Gold non-null slots are positives; wrong or extra predicted
  slots are false positives; missed gold slots are false negatives.
- handoff recall: of gold calls whose intent maps to handoff (code rule), share whose predicted intent also does.
- cost: API runs use token counts x configs/pricing.json (null until you fill prices); local runs = 0.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402

from src.common import INTENTS, INVALID, ROOT, SLOT_KEYS, needs_handoff, read_jsonl  # noqa: E402


def norm_slot(key: str, v: Any) -> Any:
    if v is None:
        return None
    if key == "amount":
        return round(float(v), 2)
    if key == "order_id":
        return re.sub(r"\s+", "", str(v)).lower()
    return " ".join(str(v).lower().split())


def slot_items(slots: dict[str, Any] | None) -> set[tuple[str, Any]]:
    return {(k, norm_slot(k, v)) for k, v in (slots or {}).items() if v is not None}


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    if tp + fp + fn == 0:
        return 1.0, 1.0, 1.0  # nothing to find, nothing predicted
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def slot_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot = Counter()
    per = {k: Counter() for k in SLOT_KEYS}
    for r in rows:
        gold = slot_items(r["gold"]["slots"])
        pred = slot_items(r["pred"]["slots"]) if r["pred"] else set()
        for k in SLOT_KEYS:
            g = {x for x in gold if x[0] == k}
            p = {x for x in pred if x[0] == k}
            per[k]["tp"] += len(g & p)
            per[k]["fp"] += len(p - g)
            per[k]["fn"] += len(g - p)
        tot["tp"] += len(gold & pred)
        tot["fp"] += len(pred - gold)
        tot["fn"] += len(gold - pred)
    p, r, f = prf(tot["tp"], tot["fp"], tot["fn"])
    return {"precision": p, "recall": r, "f1": f, "by_slot": {k: prf(c["tp"], c["fp"], c["fn"])[2] for k, c in per.items()}}


def intent_arrays(rows: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    y_true = [r["gold"]["intent"] for r in rows]
    y_pred = [r["pred"]["intent"] if r["pred"] else INVALID for r in rows]
    return y_true, y_pred


def subset_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    y_true, y_pred = intent_arrays(rows)
    labels = sorted(set(y_true))
    return {
        "n": len(rows),
        "accuracy": float(np.mean([a == b for a, b in zip(y_true, y_pred)])),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "slot_f1": slot_scores(rows)["f1"],
    }


def load_pricing() -> dict[str, Any]:
    p = ROOT / "configs/pricing.json"
    return json.loads(p.read_text()) if p.exists() else {}


def cost_per_1000_inr(meta: dict[str, Any], rows: list[dict[str, Any]], pricing: dict[str, Any]) -> float | None:
    if meta.get("type") != "api":
        return 0.0
    price = (pricing.get("models") or {}).get(meta.get("model"), {})
    fx = pricing.get("usd_to_inr")
    ins = [r["input_tokens"] for r in rows if r.get("input_tokens") is not None]
    outs = [r["output_tokens"] for r in rows if r.get("output_tokens") is not None]
    if None in (price.get("input_per_mtok_usd"), price.get("output_per_mtok_usd"), fx) or not ins:
        return None
    usd = (np.mean(ins) * price["input_per_mtok_usd"] + np.mean(outs) * price["output_per_mtok_usd"]) / 1e6 * 1000
    return float(usd * fx)


def confusion_png(y_true: list[str], y_pred: list[str], path: Path, title: str) -> None:
    cols = INTENTS + [INVALID]
    cm = confusion_matrix(y_true, y_pred, labels=cols)[: len(INTENTS)]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(INTENTS)), INTENTS, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_run(run_dir: Path, pricing: dict[str, Any] | None = None) -> dict[str, Any]:
    rows = read_jsonl(run_dir / "predictions.jsonl")
    meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
    pricing = load_pricing() if pricing is None else pricing
    y_true, y_pred = intent_arrays(rows)
    labels = sorted(set(y_true))

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_intent = {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, l in enumerate(labels)}

    gold_handoff = [needs_handoff(t) for t in y_true]
    pred_handoff = [(p_ != INVALID and needs_handoff(p_)) for p_ in y_pred]
    tp = sum(g and p_ for g, p_ in zip(gold_handoff, pred_handoff))
    handoff_recall = tp / sum(gold_handoff) if sum(gold_handoff) else None
    handoff_precision = tp / sum(pred_handoff) if sum(pred_handoff) else None

    lat = np.array([x["latency_ms"] for x in rows])
    slots = slot_scores(rows)
    conf = Counter((t, p_) for t, p_ in zip(y_true, y_pred) if t != p_)
    langs = sorted({x["gold"]["language"] for x in rows})
    sources = sorted({x.get("source") or "unknown" for x in rows})
    lang_ok = [x["pred"]["language"] == x["gold"]["language"] if x["pred"] else False for x in rows]

    summary = {
        "run": run_dir.name, "type": meta.get("type"), "model": meta.get("model"), "adapter_path": meta.get("adapter_path"),
        "n": len(rows),
        "intent_accuracy": float(np.mean([a == b for a, b in zip(y_true, y_pred)])),
        "intent_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_intent": per_intent,
        "slot_f1": slots["f1"], "slot_precision": slots["precision"], "slot_recall": slots["recall"], "slot_f1_by_slot": slots["by_slot"],
        "valid_json_rate": float(np.mean([x["valid"] for x in rows])),
        "handoff_recall": handoff_recall, "handoff_precision": handoff_precision,
        "language_accuracy": float(np.mean(lang_ok)),
        "by_language": {l: subset_metrics([x for x in rows if x["gold"]["language"] == l]) for l in langs},
        "by_source": {s_: subset_metrics([x for x in rows if (x.get("source") or "unknown") == s_]) for s_ in sources},
        "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "mean": float(lat.mean())},
        "avg_input_tokens": float(np.mean([x["input_tokens"] for x in rows if x.get("input_tokens") is not None])) if any(x.get("input_tokens") is not None for x in rows) else None,
        "avg_output_tokens": float(np.mean([x["output_tokens"] for x in rows if x.get("output_tokens") is not None])) if any(x.get("output_tokens") is not None for x in rows) else None,
        "cost_per_1000_calls_inr": cost_per_1000_inr(meta, rows, pricing),
        "size_mb": meta.get("size_mb"),
        "top_confusions": [[t, p_, n] for (t, p_), n in conf.most_common(5)],
        "locked_test": meta.get("locked_test"), "perturbed": meta.get("perturbed"),
    }

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(per_intent).T.rename_axis("intent").to_csv(run_dir / "per_intent.csv")
    confusion_png(y_true, y_pred, run_dir / "confusion_matrix.png", f"{run_dir.name} (n={len(rows)})")

    errors = []
    for x, t, p_ in zip(rows, y_true, y_pred):
        slots_wrong = slot_items(x["gold"]["slots"]) != (slot_items(x["pred"]["slots"]) if x["pred"] else set())
        if t != p_ or slots_wrong or not x["valid"]:
            errors.append({
                "id": x["id"], "text": x["text"], "gold_intent": t, "pred_intent": p_, "gold_slots": json.dumps(x["gold"]["slots"], ensure_ascii=False),
                "pred_slots": json.dumps(x["pred"]["slots"], ensure_ascii=False) if x["pred"] else "", "error": x.get("error") or "", "source": x.get("source"),
                "language": x["gold"]["language"],
                "cause_tag": "",  # tag by hand: unclear_label | two_intents | slot_format | hindi_weakness | transcription_noise | model_mistake
            })
    pd.DataFrame(errors, columns=["id", "text", "gold_intent", "pred_intent", "gold_slots", "pred_slots", "error", "source", "language", "cause_tag"]).to_csv(
        run_dir / "error_review.csv", index=False
    )
    return summary


def print_summary(s: dict[str, Any]) -> None:
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    print(f"{s['run']}: n={s['n']} macroF1={fmt(s['intent_macro_f1'])} acc={fmt(s['intent_accuracy'])} slotF1={fmt(s['slot_f1'])} "
          f"validJSON={fmt(s['valid_json_rate'])} handoffRecall={fmt(s['handoff_recall'])} "
          f"p50={s['latency_ms']['p50']:.0f}ms p95={s['latency_ms']['p95']:.0f}ms cost/1k={s['cost_per_1000_calls_inr']}")
    if s["top_confusions"]:
        print("  most confused (gold -> pred, count):", s["top_confusions"][:3])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    runs = [p.parent for p in sorted((ROOT / "results").glob("*/predictions.jsonl"))] if args.all else [ROOT / "results" / args.run]
    if not args.all and not args.run:
        raise SystemExit("give --run NAME or --all")
    for rd in runs:
        print_summary(evaluate_run(rd))


if __name__ == "__main__":
    main()
