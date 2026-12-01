"""Build the comparison table + charts ONLY from results/*/summary.json (never by hand).

Writes results/comparison.md and results/charts/{datasize,per_language,latency_vs_f1}.png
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
        if s.get("perturbed") or name.endswith(("_clean50", "_robust50")):
            continue
        size = "n/a" if s.get("size_mb") is None else f"{s['size_mb'] / 1000:.2f} GB"
        rows.append(
            f"| {name} | {s.get('model') or s.get('type')} | {f(s['intent_macro_f1'])} | {f(s['slot_f1'])} | {pct(s['valid_json_rate'])} | "
            f"{pct(s['handoff_recall'])} | {s['latency_ms']['p50']:.0f} | {s['latency_ms']['p95']:.0f} | {size} | {cost(s['cost_per_1000_calls_inr'], s)} |"
        )
    return head + "\n".join(rows)


def best_of(summaries: dict[str, dict[str, Any]], prefix: str) -> str | None:
    cands = {k: v for k, v in summaries.items() if k.startswith(prefix) and not k.endswith(("_clean50", "_robust50", "_fused"))}
    return max(cands, key=lambda k: cands[k]["intent_macro_f1"]) if cands else None


def chart_datasize(summaries: dict[str, dict[str, Any]]) -> bool:
    pts = sorted((int(m.group(1)), s["intent_macro_f1"]) for k, s in summaries.items() if (m := re.fullmatch(r"ft4_n(\d+)", k)))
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
    pts = [(k, s["latency_ms"]["p50"], s["intent_macro_f1"]) for k, s in summaries.items() if not k.endswith(("_clean50", "_robust50"))]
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
    best_ft, best_api = best_of(summaries, "ft"), best_of(summaries, "b3")
    made = {
        "datasize": chart_datasize(summaries),
        "per_language": chart_per_language(summaries, [best_ft, best_api]),
        "latency_vs_f1": chart_latency(summaries),
    }
    md = ["# Comparison (generated by src/compare.py from results/*/summary.json)", "", table(summaries), ""]
    for label, name in (("best fine-tuned", best_ft), ("best API", best_api)):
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
