"""Run ANY model on a dataset and write results/<run>/predictions.jsonl (+ meta.json).

Every model (B0..B3, fine-tuned) goes through this one script, then through src.evaluate.

    python -m src.predict --type majority --run b0_majority
    python -m src.predict --type tfidf    --run b1_tfidf_lr
    python -m src.predict --type mlx --prompt fewshot --run b2_qwen15b_fewshot --model mlx-community/Qwen2.5-1.5B-Instruct-4bit
    python -m src.predict --type api --run b3_haiku_fewshot --model claude-haiku-5-5
    python -m src.predict --type mlx --prompt plain --run ft1 --model <base> --adapter-path adapters/q15b_r8/best
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Callable

from src.common import ROOT, TEST_PATH, gold_output, parse_output, read_jsonl, verify_test_frozen
from src.perturb import perturb_text

Backend = Callable[[str], tuple[str, int | None, int | None]]  # text -> (raw, input_tokens, output_tokens)


def dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())  # stat() follows HF-cache symlinks
    return round(total / 1e6, 1)


def model_size_mb(model: str, adapter: str | None) -> float | None:
    try:
        p = Path(model)
        if not p.exists():
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(model, local_files_only=True))
        size = dir_size_mb(p)
        if adapter and Path(adapter).exists():
            size += dir_size_mb(Path(adapter))
        return size
    except Exception:
        return None


def build_backend(args: argparse.Namespace) -> Backend:
    if args.type == "majority":
        from src.baselines.majority import MajorityBaseline

        b = MajorityBaseline(args.train)
        return lambda t: (b.predict_json(t), None, None)
    if args.type == "tfidf":
        from src.baselines.tfidf_lr import TfidfBaseline

        b = TfidfBaseline(args.train)
        return lambda t: (b.predict_json(t), None, None)
    if args.type == "mlx":
        if args.prompt == "fewshot":
            from src.baselines.zero_shot import build

            clf = build(args.model, args.shots_per_intent)
        else:
            from src.mlx_infer import MLXClassifier

            clf = MLXClassifier(args.model, adapter_path=args.adapter_path, prompt="plain")
        return lambda t: (clf.generate(t), None, None)
    if args.type == "gguf":
        from src.gguf_infer import GGUFClassifier

        clf = GGUFClassifier(args.model, prompt="plain")
        return lambda t: (clf.generate(t), None, None)
    if args.type == "api":
        from src.baselines.api_llm import APIClassifier

        return APIClassifier(args.model, args.shots_per_intent).classify
    raise SystemExit(f"unknown type {args.type}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True, choices=["majority", "tfidf", "mlx", "gguf", "api"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default=str(TEST_PATH))
    ap.add_argument("--train", default=str(ROOT / "data/final/train.jsonl"), help="training data for majority/tfidf baselines")
    ap.add_argument("--model")
    ap.add_argument("--adapter-path")
    ap.add_argument("--prompt", choices=["plain", "fewshot"], default="plain")
    ap.add_argument("--shots-per-intent", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--perturb", action="store_true", help="add typos / drop words (robustness check)")
    ap.add_argument("--warmup", type=int, default=3, help="untimed warm-up calls (local models)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.type in {"mlx", "gguf", "api"} and not args.model:
        raise SystemExit("--model is required for mlx/api")

    if Path(args.data).resolve() == TEST_PATH.resolve():
        verify_test_frozen()
    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    rng = random.Random(args.seed)
    backend = build_backend(args)

    for r in rows[: args.warmup if args.type in {"mlx", "gguf"} else 0]:
        backend(r["text"])

    out_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(rows, 1):
        text = perturb_text(rec["text"], rng) if args.perturb else rec["text"]
        err = None
        t0 = time.perf_counter()
        try:
            raw, in_tok, out_tok = backend(text)
        except Exception as e:  # API/network failure counts as a wrong answer, never skipped
            raw, in_tok, out_tok, err = "", None, None, f"call_failed:{type(e).__name__}"
        latency_ms = (time.perf_counter() - t0) * 1000
        pred, parse_err = parse_output(raw) if err is None else (None, err)
        out_rows.append(
            {
                "id": rec["id"], "text": text, "orig_text": rec["text"], "source": rec.get("source"),
                "gold": gold_output(rec), "raw": raw, "pred": pred, "valid": pred is not None,
                "error": parse_err, "latency_ms": round(latency_ms, 2), "input_tokens": in_tok, "output_tokens": out_tok,
            }
        )
        if i % 25 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}  last latency {latency_ms:.0f} ms")

    run_dir = ROOT / "results" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "run": args.run, "type": args.type, "model": args.model, "adapter_path": args.adapter_path, "prompt": args.prompt,
        "shots_per_intent": args.shots_per_intent if args.prompt == "fewshot" or args.type == "api" else 0,
        "data": args.data, "n": len(out_rows), "perturbed": args.perturb, "locked_test": TEST_PATH.exists() and (ROOT / "data/test/test.sha256").exists(),
        "size_mb": model_size_mb(args.model, args.adapter_path) if args.type == "mlx" else None,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {run_dir.relative_to(ROOT)}/predictions.jsonl ({len(out_rows)} rows). Next: python -m src.evaluate --run {args.run}")


if __name__ == "__main__":
    main()
