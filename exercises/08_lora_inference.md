# Optional — LoRA inference

Supply an authorized, compatible LoRA adapter and run `LORA_PATH=/shared/path/to/adapter ./submit.sh vllm 4gpu offline`. Inspect base vs adapter output and aggregate tokens/s. Consider warmup order, adapter rank and memory. Repeat in reversed order if evaluating performance rigorously. Adapter support across PP and the actual vLLM version must be validated; no checkpoint is bundled.
