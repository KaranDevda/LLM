"""Run one LoRA config, keep the log, plot losses, and pick the checkpoint with the LOWEST VALIDATION LOSS.

    python -m src.train --config configs/train/lora_q15b_r8.yaml --run ft1_q15b_r8
    python -m src.train --config ... --run ... --post-only     # re-parse an existing log, no training

Writes results/<run>/{config.yaml, train_log.txt, loss_curve.png, train_summary.json} and
adapters/<name>/best/{adapters.safetensors, adapter_config.json}. Checkpoints are chosen by validation
loss, never by test score.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

from src.common import ROOT  # noqa: E402

TRAIN_RE = re.compile(r"Iter (\d+): Train loss ([\d.]+)")
VAL_RE = re.compile(r"Iter (\d+): Val loss ([\d.]+)")
PEAK_RE = re.compile(r"Peak mem ([\d.]+) GB")
TOKS_RE = re.compile(r"Tokens/sec ([\d.]+)")
ITS_RE = re.compile(r"It/sec ([\d.]+)")
FOOTPRINT_RE = re.compile(r"^\s*(\d+)\s+peak memory footprint", re.M)  # macOS `/usr/bin/time -l`, bytes


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
NEW_VAL_RE = re.compile(r"^\s*(\d+)\s+val\s+([\d.]+)", re.M)  # newer mlx-lm table: "  100    val 0.045    6.94s"
NEW_TRAIN_RE = re.compile(r"^\s*(\d+)\s+([\d.]+)\s*[^\d\s]*\s+([\d.]+)\s+[\d.]+k", re.M)  # "  100    0.048 ▼   115   17.7k"


def parse_log(text: str) -> dict[str, Any]:
    text = ANSI_RE.sub("", text)
    if not TRAIN_RE.search(text) and NEW_VAL_RE.search(text):  # newer mlx-lm log format
        train = [(int(i), float(v)) for i, v, _ in NEW_TRAIN_RE.findall(text)]
        val = [(int(i), float(v)) for i, v in NEW_VAL_RE.findall(text)]
        toks = [float(t) for _, _, t in NEW_TRAIN_RE.findall(text)]
        # this format prints no peak memory; on macOS train.py wraps the run in `/usr/bin/time -l`, whose
        # "peak memory footprint" (bytes, includes Metal/GPU allocations) is the measured number. Otherwise None, never guessed.
        fp = [int(x) for x in FOOTPRINT_RE.findall(text)]
        return {"train": train, "val": val, "peak_mem_gb": round(max(fp) / 1e9, 2) if fp else None,
                "avg_tokens_per_sec": sum(toks) / len(toks) if toks else None}
    train = [(int(i), float(v)) for i, v in TRAIN_RE.findall(text)]
    val = [(int(i), float(v)) for i, v in VAL_RE.findall(text)]
    peaks = [float(x) for x in PEAK_RE.findall(text)]
    toks = [float(x) for x in TOKS_RE.findall(text)]
    return {
        "train": train, "val": val,
        "peak_mem_gb": max(peaks) if peaks else None,
        "avg_tokens_per_sec": sum(toks) / len(toks) if toks else None,
    }


def best_val(val: list[tuple[int, float]]) -> tuple[int, float] | None:
    """Iteration with the lowest validation loss (earliest on ties). Iteration 1 baseline val is included."""
    return min(val, key=lambda x: (x[1], x[0])) if val else None


def plot(parsed: dict[str, Any], best: tuple[int, float] | None, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    if parsed["train"]:
        ax.plot(*zip(*parsed["train"]), label="train loss", alpha=0.8)
    if parsed["val"]:
        ax.plot(*zip(*parsed["val"]), marker="o", label="val loss")
    if best:
        ax.axvline(best[0], ls="--", color="gray", label=f"best val @ {best[0]}")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pick_checkpoint(adapter_dir: Path, best_iter: int | None, last_iter: int | None) -> tuple[Path | None, str]:
    """Copy the best-val checkpoint to adapter_dir/best. Falls back to the final adapter if the file is missing."""
    final = adapter_dir / "adapters.safetensors"
    ckpt = adapter_dir / f"{best_iter:07d}_adapters.safetensors" if best_iter else None
    if ckpt and ckpt.exists():
        src, note = ckpt, f"checkpoint at iteration {best_iter}"
    elif final.exists():
        src = final
        note = "final adapter (best-iteration checkpoint file not found; check save_every vs steps_per_eval)" if best_iter != last_iter else "final adapter (it is the best by val loss)"
    else:
        return None, "no adapter files found"
    best_dir = adapter_dir / "best"
    best_dir.mkdir(exist_ok=True)
    shutil.copy(src, best_dir / "adapters.safetensors")
    if (adapter_dir / "adapter_config.json").exists():
        shutil.copy(adapter_dir / "adapter_config.json", best_dir / "adapter_config.json")
    return best_dir, note


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--post-only", action="store_true")
    args = ap.parse_args()

    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text())
    if "data/test" in str(cfg.get("data", "")):
        raise SystemExit("Refusing to train on data/test.")
    adapter_dir = ROOT / cfg["adapter_path"]
    run_dir = ROOT / "results" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg_path, run_dir / "config.yaml")
    log_path = run_dir / "train_log.txt"

    elapsed = None
    if not args.post_only:
        if not (ROOT / cfg["data"] / "train.jsonl").exists():
            raise SystemExit(f"{cfg['data']}/train.jsonl not found. Run `make data` first.")
        cmd = [sys.executable, "-m", "mlx_lm.lora", "-c", str(cfg_path)]
        if sys.platform == "darwin" and Path("/usr/bin/time").exists():
            cmd = ["/usr/bin/time", "-l", *cmd]  # adds "peak memory footprint" to the log (macOS)
        print("running:", " ".join(cmd))
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            code = proc.wait()
        elapsed = time.time() - t0
        if code != 0:
            raise SystemExit(f"mlx_lm.lora exited with code {code}; see {log_path}")

    parsed = parse_log(log_path.read_text(encoding="utf-8"))
    best = best_val(parsed["val"])
    last_iter = parsed["train"][-1][0] if parsed["train"] else None
    plot(parsed, best, run_dir / "loss_curve.png", args.run)
    best_dir, note = pick_checkpoint(adapter_dir, best[0] if best else None, last_iter)
    def n_lines(path: Path) -> int | None:
        return sum(1 for line in path.open(encoding="utf-8") if line.strip()) if path.exists() else None

    summary = {
        "run": args.run, "config": args.config, "base_model": cfg["model"], "iters": cfg["iters"],
        "train_examples": n_lines(ROOT / cfg["data"] / "train.jsonl"), "valid_examples": n_lines(ROOT / cfg["data"] / "valid.jsonl"),
        "best_val_iter": best[0] if best else None, "best_val_loss": best[1] if best else None,
        "final_train_loss": parsed["train"][-1][1] if parsed["train"] else None,
        "final_val_loss": parsed["val"][-1][1] if parsed["val"] else None,
        "peak_mem_gb": parsed["peak_mem_gb"], "avg_tokens_per_sec": parsed["avg_tokens_per_sec"],
        "train_time_s": round(elapsed, 1) if elapsed else None,
        "best_adapter_dir": str(best_dir.relative_to(ROOT)) if best_dir else None, "checkpoint_note": note,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if best and parsed["val"] and parsed["val"][-1][1] > best[1] * 1.05:
        print("NOTE: final val loss is >5% above the best: likely overfitting; the best-val checkpoint was selected.")


if __name__ == "__main__":
    main()
