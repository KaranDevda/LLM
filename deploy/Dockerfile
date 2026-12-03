FROM python:3.12-slim
RUN useradd -m -u 1000 user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app
RUN pip install --no-cache-dir llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
 && pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic httpx python-dotenv huggingface_hub
USER user
# bake both GGUF models into the image so cold starts do not download anything
RUN python -c "from huggingface_hub import hf_hub_download as d; \
d('KaranDevda/samjho-1.5b-gguf','samjho-1.5b-q4_k_m.gguf',local_dir='models'); \
d('Qwen/Qwen2.5-1.5B-Instruct-GGUF','qwen2.5-1.5b-instruct-q4_k_m.gguf',local_dir='models')"
COPY --chown=user . .
ENV SAMJHO_BACKEND=gguf SAMJHO_MODEL=models/samjho-1.5b-q4_k_m.gguf SAMJHO_CHAT_MODEL=models/qwen2.5-1.5b-instruct-q4_k_m.gguf
EXPOSE 7860
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "7860"]
