---
license: apache-2.0
base_model: mlx-community/Qwen2.5-1.5B-Instruct-4bit
library_name: mlx
tags: [mlx, lora, peft]
---
# Samjho LoRA adapter

LoRA adapter (rank 8, 16 layers, checkpoint with the lowest validation loss) for `mlx-community/Qwen2.5-1.5B-Instruct-4bit`.
Fused version: [KaranDevda/samjho-1.5b](https://huggingface.co/KaranDevda/samjho-1.5b). Code: https://github.com/KaranDevda/LLM

```python
from mlx_lm import load
model, tok = load("mlx-community/Qwen2.5-1.5B-Instruct-4bit", adapter_path="<this repo, downloaded>")
```
