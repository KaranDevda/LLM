"""Send N requests to a running /classify server; record p50/p95 latency, throughput, server memory, invalid outputs.

    make serve            # terminal 1
    make loadtest         # terminal 2  -> results/loadtest/summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from src.common import ROOT, TEST_PATH, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--data", default=str(TEST_PATH))
    ap.add_argument("--concurrency", type=int, default=1)
    args = ap.parse_args()

    texts = [r["text"] for r in read_jsonl(args.data)]
    junk = ["", "   ", "asdfgh qwerty 123 !!!", "😀😀😀", "a" * 1500]  # junk must still return valid JSON
    payloads = [(junk[i % len(junk)] if i % 50 == 0 else texts[i % len(texts)]) for i in range(args.n)]

    client = httpx.Client(base_url=args.url, timeout=60)

    def one(text: str) -> tuple[float, dict]:
        t0 = time.perf_counter()
        r = client.post("/classify", json={"text": text})
        r.raise_for_status()
        return (time.perf_counter() - t0) * 1000, r.json()

    for t in texts[:3]:
        one(t)  # warm-up
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(ex.map(one, payloads))
    wall = time.perf_counter() - t_start
    lat = np.array([x[0] for x in results])
    fallbacks = sum(1 for _, j in results if j["fallback"])
    health = client.get("/health").json()
    summary = {
        "n": args.n, "concurrency": args.concurrency, "client_latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "mean": float(lat.mean())},
        "server_latency_ms_p50": float(np.percentile([j["latency_ms"] for _, j in results], 50)),
        "throughput_rps": args.n / wall, "fallbacks": fallbacks, "server": health,
    }
    out = ROOT / "results/loadtest"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
