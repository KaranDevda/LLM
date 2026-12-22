"""Build the comparison table + charts ONLY from results/*/summary.json (never by hand).

Writes results/comparison.md and results/charts/{datasize,per_language,latency_vs_f1}.png

Model selection never looks at the test set: each fine-tuned run is also scored on the VALIDATION split
(results/<run>_val/), and "best fine-tuned" is the run with the highest validation macro-F1.
Runs ending in _val / _clean50 / _robust50 are side evaluations and stay out of the main (test) table.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.common import ROOT  # noqa: E402

RES = ROOT / "results"
CHARTS = RES / "charts"
SIDE = ("_val", "_clean50", "_robust50")  # side evaluations, not rows of the test table


def load_summaries() -> dict[str, dict[str, Any]]:
    out = {}
    for p in sorted(RES.glob("*/summary.json")):
        s = json.loads(p.read_text())
        if "intent_macro_f1" in s and "latency_ms" in s:  # skip non-evaluation summaries (e.g. loadtest)
            out[p.parent.name] = s
    return out


def f(v: float | None, nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def cost(v: float | None, run: dict[str, Any]) -> str:
    if v is None:
        return "n/a (fill configs/pricing.json)"
    return "₹0" if v == 0 else f"₹{v:.2f}"


def table(summaries: dict[str, dict[str, Any]]) -> str:
    head = "| Run | Model | Intent macro-F1 | Slot F1 | Valid JSON | Handoff recall | p50 (ms) | p95 (ms) | Size on disk | Cost / 1,000 calls |\n|---|---|---|---|---|---|---|---|---|---|\n"
    rows = []
    for name, s in summaries.items():
        if s.get("perturbed") or name.endswith(SIDE):
            continue
        size = "n/a" if s.get("size_mb") is None else f"{s['size_mb'] / 1000:.2f} GB"
        rows.append(
            f"| {name} | {s.get('model') or s.get('type')} | {f(s['intent_macro_f1'])} | {f(s['slot_f1'])} | {pct(s['valid_json_rate'])} | "
            f"{pct(s['handoff_recall'])} | {s['latency_ms']['p50']:.0f} | {s['latency_ms']['p95']:.0f} | {size} | {cost(s['cost_per_1000_calls_inr'], s)} |"
        )
    return head + "\n".join(rows)


def best_of(summaries: dict[str, dict[str, Any]], prefix: str) -> str | None:
    """Highest TEST macro-F1 among runs with this prefix. Only for reporting baselines, never to choose our model."""
    cands = {k: v for k, v in summaries.items() if k.startswith(prefix) and not k.endswith((*SIDE, "_fused", "_gguf_q4km"))}
    return max(cands, key=lambda k: cands[k]["intent_macro_f1"]) if cands else None


def train_summary(run: str) -> dict[str, Any]:
    p = RES / run / "train_summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def best_by_validation(summaries: dict[str, dict[str, Any]]) -> str | None:
    """The shipped run: same rule as src.select_best (full-data 1.5B runs, highest VALIDATION macro-F1). No test scores used."""
    from src.select_best import candidates, best_run

    return best_run() if any(run in summaries for run, _, _ in candidates()) else None


def validation_section(summaries: dict[str, dict[str, Any]], chosen: str | None) -> list[str]:
    rows = []
    for k in sorted(summaries):
        if not (k.startswith("ft") and k.endswith("_val")):
            continue
        run, v = k[: -len("_val")], summaries[k]
        ts = train_summary(run)
        mark = " **(chosen)**" if run == chosen else ""
        rows.append(
            f"| {run}{mark} | {f(v['intent_macro_f1'])} | {f(v['slot_f1'])} | {pct(v['valid_json_rate'])} | {f(ts.get('best_val_loss'))} | "
            f"{ts.get('train_examples', 'n/a')} | {ts.get('iters', 'n/a')} | {ts.get('best_val_iter', 'n/a')} | "
            f"{'n/a' if ts.get('peak_mem_gb') is None else ts['peak_mem_gb']} | {'n/a' if ts.get('train_time_s') is None else round(ts['train_time_s'] / 60, 1)} |"
        )
    if not rows:
        return []
    return [
        "## Model selection on the validation split (the test set is not used here)", "",
        "Chosen = highest validation intent macro-F1 among the full-data 1.5B runs (FT1, FT2, FT3, FT5; ties: lower validation loss). "
        "FT4 (less data on purpose) and FT6 (3B) are reported, not candidates. "
        "Val loss of `ft5_nomask` includes prompt tokens, so it is not comparable to the others; its F1 is.", "",
        "| Run | valid macro-F1 | valid slot F1 | valid JSON | best val loss | train examples | iters | best-val iter | peak mem (GB) | train time (min) |",
        "|---|---|---|---|---|---|---|---|---|---|", *rows, "",
    ]


def datasize_points(summaries: dict[str, dict[str, Any]], full_run: str = "ft1_q15b_r8") -> list[tuple[int, float, str]]:
    """(train examples, test macro-F1, run) for the FT4 subsets plus FT1, which is the same config on the full train set."""
    pts = [(int(m.group(1)), s["intent_macro_f1"], k) for k, s in summaries.items() if (m := re.fullmatch(r"ft4_n(\d+)", k))]
    n_full = train_summary(full_run).get("train_examples")
    if pts and full_run in summaries and n_full:
        pts.append((n_full, summaries[full_run]["intent_macro_f1"], full_run))
    return sorted(pts)


def chart_datasize(summaries: dict[str, dict[str, Any]]) -> bool:
    pts = [(n, f1) for n, f1, _ in datasize_points(summaries)]
    if len(pts) < 2:
        return False
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(*zip(*pts), marker="o")
    ax.set_xlabel("training examples")
    ax.set_ylabel("intent macro-F1 (test)")
    ax.set_title("How much data do you need?")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "datasize.png", dpi=130)
    plt.close(fig)
    return True


def chart_per_language(summaries: dict[str, dict[str, Any]], names: list[str]) -> bool:
    names = [n for n in names if n]
    if not names:
        return False
    langs = sorted({l for n in names for l in summaries[n]["by_language"]})
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, n in enumerate(names):
        ax.bar([j + i * w for j in range(len(langs))], [summaries[n]["by_language"].get(l, {}).get("macro_f1", 0) for l in langs], w, label=n)
    ax.set_xticks([j + w * (len(names) - 1) / 2 for j in range(len(langs))], langs)
    ax.set_ylabel("intent macro-F1")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Per-language F1")
    fig.tight_layout()
    fig.savefig(CHARTS / "per_language.png", dpi=130)
    plt.close(fig)
    return True


def chart_latency(summaries: dict[str, dict[str, Any]]) -> bool:
    pts = [(k, s["latency_ms"]["p50"], s["intent_macro_f1"]) for k, s in summaries.items() if not k.endswith(SIDE)]
    if not pts:
        return False
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, x, y in pts:
        ax.scatter(x, y)
        ax.annotate(k, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("p50 latency (ms, log)")
    ax.set_ylabel("intent macro-F1")
    ax.set_title("Latency vs quality")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "latency_vs_f1.png", dpi=130)
    plt.close(fig)
    return True


def robustness_section(summaries: dict[str, dict[str, Any]]) -> list[str]:
    lines = []
    for k in sorted(summaries):
        if k.endswith("_clean50") and (k[:-8] + "_robust50") in summaries:
            a, b = summaries[k], summaries[k[:-8] + "_robust50"]
            lines.append(f"| {k[:-8]} | {f(a['intent_macro_f1'])} | {f(b['intent_macro_f1'])} | {f(a['intent_macro_f1'] - b['intent_macro_f1'])} |")
    if not lines:
        return []
    return ["", "## Robustness (50 test utterances, typos + dropped words)", "", "| Model | clean macro-F1 | perturbed macro-F1 | drop |", "|---|---|---|---|", *lines]


def main() -> None:
    summaries = load_summaries()
    if not summaries:
        raise SystemExit("no results/*/summary.json yet (run predict + evaluate first)")
    CHARTS.mkdir(parents=True, exist_ok=True)
    best_ft = best_by_validation(summaries)
    ft_note = "chosen on the validation split"
    if best_ft is None:  # no validation runs yet
        best_ft, ft_note = best_of(summaries, "ft"), "highest TEST F1 (no validation runs found; do not use this to choose a model)"
    best_api = best_of(summaries, "b3")
    other = best_api or ("b2_qwen15b_fewshot" if "b2_qwen15b_fewshot" in summaries else None)  # no API runs: same base model, few-shot
    made = {
        "datasize": chart_datasize(summaries),
        "per_language": chart_per_language(summaries, [best_ft, other]),
        "latency_vs_f1": chart_latency(summaries),
    }
    md = ["# Comparison (generated by src/compare.py from results/*/summary.json)", "",
          "All rows: the locked 278-example test set (`data/test/test.jsonl`, sha256-checked).", "", table(summaries), ""]
    md += validation_section(summaries, best_ft if ft_note.startswith("chosen") else None)
    pts = datasize_points(summaries)
    if len(pts) >= 2:
        md += ["## Data size (FT4 subsets + FT1 on the full train set; iterations scaled to ~2 epochs)", "",
               "| Run | train examples | test macro-F1 |", "|---|---|---|", *[f"| {k} | {n} | {f(v)} |" for n, v, k in pts], ""]
    for label, name in ((f"best fine-tuned ({ft_note})", best_ft), ("best API" if best_api else "baseline: same base model, few-shot (no fine-tuning)", other)):
        if name:
            s = summaries[name]
            md += [f"## {label}: {name}", "", "| Slice | n | macro-F1 | accuracy | slot F1 |", "|---|---|---|---|---|"]
            for kind in ("by_language", "by_source"):
                for key, m in s[kind].items():
                    md.append(f"| {kind[3:]}: {key} | {m['n']} | {f(m['macro_f1'])} | {f(m['accuracy'])} | {f(m['slot_f1'])} |")
            md += ["", f"Most confused (gold → pred, count): {s['top_confusions']}", ""]
    md += robustness_section(summaries)
    md += ["", "Charts: " + ", ".join(f"results/charts/{k}.png" for k, ok in made.items() if ok)]
    (RES / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
