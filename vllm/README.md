# vLLM inference

The supplied original two-node Slurm workflow starts one Ray runtime per node, with four GPUs per node, TP=4 and PP=2. The adapted course launcher retains that topology and introduces single-node multiprocessing and online serving. The new code is a candidate for cluster validation, not a claim of tested vLLM serving on Olivia.

## Commands

From the repository root, after configuration:

```bash
./submit.sh vllm 1gpu offline
./submit.sh vllm 1gpu serve
./submit.sh vllm 4gpu serve
./submit.sh vllm 8gpu serve
./submit.sh vllm 8gpu offline
# Optional: global tensor parallelism, verify support and placement:
./submit.sh vllm 8gpu serve 8 1
```

Submit sequentially. Each serving job consumes its allocation until `scancel JOBID`. For offline jobs check `out/` for generated outputs and token throughput. The replacement `recipes/vllm_distributed_ray.py` supports a JSON list of strings or objects with a `prompt` key. The original Python recipe was not supplied; if needed, substitute it and adapt the CLI.

| Shape | Nodes | GPUs | Slurm tasks/node | CPUs/task | Backend | Default TP/PP |
|---|---:|---:|---:|---:|---|---|
| 1gpu | 1 | 1 | 1 | 72 | mp | 1/1 |
| 4gpu | 1 | 4 | 1 | 288 | mp | 4/1 |
| 8gpu | 2 | 8 | 1 | 288 | ray | 4/2 |

The head node waits for exactly the requested number of live Ray nodes and GPU resources before starting the driver/server. Ray resource discovery does not prove GPU computation. Inspect NCCL logs, worker placement and GPU utilization while sending requests.

## Optional offline adapter or quantization

```bash
LORA_PATH=/shared/path/to/adapter ./submit.sh vllm 4gpu offline
# A supported quantized checkpoint must match its quantization method:
MODEL_PATH=/shared/path/to/quantized-checkpoint QUANTIZATION=awq ./submit.sh vllm 4gpu offline
```

LoRA rank, base model compatibility, quantized checkpoint support and PP compatibility must be verified on the actual image. The core comparison uses an unquantized base model, not an adapter. See [serving](serving/README.md).

## Implementation

- `run.slurm`: resources, site modules, shared paths and Ray head coordination.
- `launch_container.sh`: preserves step-specific variables across `--cleanenv` and binds host communication libraries.
- `inside_container.sh`: validates OFI dependencies; launches local multiprocessing or job-scoped Ray head/workers.
- `recipes/vllm_distributed_ray.py`: offline example.

The new shared library binding approach is based on the validated TensorRT-LLM path. It changes the original vLLM script's full host-library binding and Cray libfabric path; verify ABI and OFI transport before use. MPS is not explicitly configured for vLLM. If CUDA exclusive-process restrictions cause a failure, diagnose process placement; do not indiscriminately start a second MPS service.
