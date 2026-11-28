"""Phase 0 smoke test: load the 4-bit Qwen2.5-1.5B-Instruct model with mlx_lm, generate once, print latency + memory.

    uv run python smoke_test.py
"""
import time

from mlx_lm import generate, load

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
PROMPT = "Classify the intent: mera refund kab aayega?"


def main() -> None:
    t0 = time.perf_counter()
    model, tokenizer = load(MODEL)
    print(f"load time: {time.perf_counter() - t0:.1f}s")

    messages = [{"role": "user", "content": PROMPT}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    generate(model, tokenizer, prompt=prompt, max_tokens=5)  # warm-up
    t0 = time.perf_counter()
    text = generate(model, tokenizer, prompt=prompt, max_tokens=50, verbose=False)
    dt = time.perf_counter() - t0
    n_tokens = len(tokenizer.encode(text))
    print(f"output: {text!r}")
    print(f"latency: {dt * 1000:.0f} ms for {n_tokens} tokens = {n_tokens / dt:.1f} tokens/sec")

    import mlx.core as mx

    peak = (getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory)()
    print(f"peak memory: {peak / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
