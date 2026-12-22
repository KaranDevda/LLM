"""Choose the best fine-tuned run on the VALIDATION split (never the test set).

    python -m src.select_best --print                          # prints the run name (last line)
    python -m src.select_best --write-ft6 configs/train/lora_q3b.yaml   # FT6 = 3B base + the best 1.5B settings

Candidates: the 1.5B runs trained on the FULL train set (FT1, FT2, FT3, FT5). FT4 runs use less data on purpose
(they answer "how much data do you need?") and FT6 is a different base model, so neither is a candidate.
Rule: highest validation intent macro-F1 from results/<run>_val/summary.json; ties go to the lower best validation loss.
"""
from __future__ import annotations

import argparse
import json
import re
from typing import Any

import yaml

from src.common import ROOT

RES = ROOT / "results"
CANDIDATE = re.compile(r"ft[1235]_.*")


def _json(path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def candidates() -> list[tuple[str, float, float]]:
    """[(run, valid macro-F1, best val loss)] for finished full-data 1.5B runs."""
    out = []
    for d in sorted(RES.glob("ft*_val")):
        run = d.name[: -len("_val")]
        if not CANDIDATE.fullmatch(run):
            continue
        v, t = _json(d / "summary.json"), _json(RES / run / "train_summary.json")
        if "intent_macro_f1" in v and t:
            out.append((run, v["intent_macro_f1"], t.get("best_val_loss") or 9e9))
    return out


def best_run() -> str:
    cands = candidates()
    if not cands:
        raise SystemExit("no validation results yet (results/ft*_val/summary.json)")
    return max(cands, key=lambda c: (c[1], -c[2]))[0]


def write_ft6(path: str) -> None:
    run = best_run()
    src = yaml.safe_load((RES / run / "config.yaml").read_text())
    n_train = _json(RES / run / "train_summary.json").get("train_examples")
    cfg = {
        **src,
        "model": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "grad_checkpoint": True,  # 3B on 16 GB: trade speed for memory
        "adapter_path": "adapters/q3b",
    }
    header = (
        f"# FT6: 3B base, every other setting copied from the best 1.5B run on VALIDATION: {run}\n"
        f"# (written by `python -m src.select_best --write-ft6`; same data and iterations: ~2 epochs over {n_train} examples)\n"
    )
    (ROOT / path).write_text(header + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"wrote {path} from {run}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--write-ft6")
    args = ap.parse_args()
    if args.write_ft6:
        write_ft6(args.write_ft6)
    if args.print or not args.write_ft6:
        for run, f1, loss in sorted(candidates(), key=lambda c: (-c[1], c[2])):
            print(f"{run:24s} valid macro-F1 {f1:.3f}  best val loss {loss:.3f}")
        print(best_run())


if __name__ == "__main__":
    main()
