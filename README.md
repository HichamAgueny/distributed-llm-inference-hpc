# Distributed LLM Inference on HPC Systems

A full-day, hands-on course for researchers and engineers on running, validating and benchmarking distributed large language model (LLM) inference with **vLLM** and **NVIDIA TensorRT-LLM** on Slurm-managed GPU clusters.

The reference environment is **Olivia**, the Norwegian HPC system with NVIDIA GH200 Grace Hopper Superchips (four GPUs/node, 72 Grace CPU cores/GPU) and HPE Slingshot. The concepts transfer to other systems; the supplied launchers use Olivia's specific modules, network provider and CPU/GPU layout. Adapt and validate these before running elsewhere.

## Learning objectives

By the end of the course, participants should be able to:

- Explain prefill, decoding, KV cache, batching, tensor parallelism (TP) and pipeline parallelism (PP).
- Allocate GPU resources with Slurm and execute inference within Apptainer containers.
- Run inference on a single GPU, four GPUs on one node and eight GPUs on two nodes.
- Distinguish Ray-based execution from MPI/PMIx and understand why NCCL is needed in both workflows.
- Validate GPU participation and inter-node communication, including AWS OFI/libfabric/CXI on Olivia.
- Measure TTFT, TPOT, end-to-end latency and aggregate throughput, and interpret the effect of concurrency and parallelism.

## Full-day agenda (6 hours, excluding breaks)

| Time | Session | Practical activity |
|---|---|---|
| 09:00–09:30 | Inference fundamentals | Prefill, decode, KV cache, batching |
| 09:30–10:00 | Distributed inference on HPC | TP, PP, topology, Slurm, NCCL |
| 10:00–10:15 | Break | |
| 10:15–10:45 | vLLM | Multiprocessing and Ray architecture |
| 10:45–12:00 | vLLM hands-on | 1 GPU, 4 GPUs, 2 nodes; monitor execution |
| 12:00–13:00 | Lunch | |
| 13:00–13:30 | TensorRT-LLM | MPI, PMIx, CUDA MPS |
| 13:30–14:45 | TensorRT-LLM hands-on | MPI/NCCL preflight, 1/4/8 GPU serving |
| 14:45–15:00 | Break | |
| 15:00–15:20 | Performance metrics | TTFT, TPOT, ITL, E2E, throughput |
| 15:20–16:05 | Benchmarking lab | Common online client and GPU monitoring |
| 16:05–16:30 | Interpretation | Compare TP/PP, discuss bottlenecks and limitations |

The agenda assumes images and model weights are staged, accounts/reservations are ready and the instructors have validated the cluster-specific launchers. Use teams of two or three for eight-GPU jobs if resources are limited. The optional LoRA, quantization, longer benchmarks and advanced profiling exercises are for follow-up study, not mandatory in the six-hour schedule.

## Course map

```mermaid
flowchart TD
    A[Slurm, Apptainer, GPU topology] --> B[Prefill, decode, TP and PP]
    B --> V[vLLM: multiprocessing and Ray]
    B --> T[TensorRT-LLM: MPI and MPS]
    V --> C[Single GPU, single node, multiple nodes]
    T --> C
    C --> D[Common HTTP benchmark and GPU monitoring]
    D --> E[Scalability and performance analysis]
```

## Repository guide

| Path | Contents |
|---|---|
| [`docs/`](docs/) | Theory, performance metrics, troubleshooting and instructor checklist |
| [`slides/`](slides/) | Instructor-ready Markdown lecture outlines |
| [`configs/`](configs/) | Local configuration template |
| [`apptainer/`](apptainer/) | Image acquisition and build helpers |
| [`systems/olivia/`](systems/olivia/) | Site-specific modules, NCCL environment and library paths |
| [`vllm/`](vllm/) | Offline inference and online serving using multiprocessing or Ray |
| [`trtllm/`](trtllm/) | MPI/MPS serving and communication validation |
| [`tests/`](tests/) | GPU environment, MPI and NCCL checks |
| [`benchmarking/`](benchmarking/) | CPU-only online benchmark, plots and comparison |
| [`utils/`](utils/) | Chat, connection, model download, topology and monitoring |
| [`exercises/`](exercises/) | Guided course tasks and optional extensions |
| [`results/`](results/) | Local outputs (ignored by Git) |

One parameterized Slurm script per framework is used rather than copying nearly identical scripts into each hardware configuration directory. Each configuration directory contains the corresponding instructions. The `submit.sh` wrapper sets resource counts and TP/PP.

## 1. Prepare the environment

Prerequisites: Linux/Bash, basic Python and LLM knowledge, Slurm account, shared filesystem, Apptainer, access to GPUs, cluster-approved SSH to allocated nodes, `curl` and `jq`. Optional: `tmux` and nvitop. Use a site-approved internet-enabled host to stage images and weights. Do not build containers during the scheduled class.

From the repository root:

```bash
cp configs/cluster.env.example configs/cluster.env
# Edit SLURM_ACCOUNT, optional SLURM_RESERVATION and image/model paths.
source setup_env.sh
```

Images:

- TensorRT-LLM **1.2.0rc4**, NVIDIA release SIF. Pull with `bash apptainer/tensorrt_llm/pull_container.sh` if you do not have the image.
- vLLM **0.12.0**, preferably the instructor's custom `vllm0.12_cu131_py3.12_arm_custom.sif`. Set `VLLM_IMAGE` in the local configuration. The custom definition and image were not supplied with this course package; use the original tested image or definition from your instructor. An official aarch64 image pull helper is included as an **unvalidated alternative**, not an equivalent replacement.

The default model is `meta-llama/Llama-3.2-1B-Instruct`. Accept its access terms and authenticate with Hugging Face on an approved host. If `hf` is installed:

```bash
hf auth login
bash utils/download_model.sh
```

For a class, set `MODEL_PATH` to a shared, read-only, predownloaded model. Do not distribute model weights or access tokens in Git. See [container setup](apptainer/README.md) and [instructor checklist](docs/instructor_checklist.md).

## 2. vLLM: single GPU to two nodes

Start with a quick offline sanity check, then use online serving for the common benchmark. Each job uses the local configuration and prints its server node. A serving job remains active until cancelled or the wall time expires. Run jobs sequentially for a fair comparison and to avoid conflicts.

```bash
./submit.sh vllm 1gpu offline
./submit.sh vllm 1gpu serve
# After recording results and cancelling the previous server:
./submit.sh vllm 4gpu serve
# Then:
./submit.sh vllm 8gpu serve       # default TP=4, PP=2
```

Multi-node offline inference is also available: `./submit.sh vllm 8gpu offline`. See [vLLM instructions](vllm/README.md).

## 3. TensorRT-LLM: validate, then serve

Validate the MPI world and NCCL all-reduce before the multi-node inference exercise:

```bash
./submit.sh trtllm 8gpu nccl-test
```

The expected sum is 36 for eight ranks (1+2+...+8). Inspect the resulting `out/` log for all eight ranks and the CXI transport. Then run serving experiments sequentially:

```bash
./submit.sh trtllm 1gpu serve
./submit.sh trtllm 4gpu serve
./submit.sh trtllm 8gpu serve       # default TP=8, PP=1
# Optional alternative configuration:
./submit.sh trtllm 8gpu serve 4 2
```

See [TensorRT-LLM instructions](trtllm/README.md). MPI/PMIx and MPS are used in this specific launch design; MPS is not a general TensorRT-LLM requirement.

## 4. Connect, monitor and benchmark either server

Replace `JOBID` with the numeric Slurm job ID and wait for the API startup message. All scripts are run from the repository root. The tools use the first allocated node; the launchers are designed to serve there and print `API server node:` for verification.

```bash
squeue -u "$USER"
# Check the corresponding out/<job-name>-<job-id>.out log.
./utils/connect_server.sh JOBID
```

In another terminal:

```bash
./utils/monitor_gpu.sh JOBID
# Optional, after installing nvitop:
./utils/nvitop_multinode.sh JOBID
```

A quick benchmark (choose the framework of the running job):

```bash
./benchmarking/benchmark_serving.sh JOBID vllm --isl 128 --osl 32 --requests 8 --concurrency 1 4 8
# Or for TensorRT-LLM:
./benchmarking/benchmark_serving.sh JOBID trtllm --isl 128 --osl 32 --requests 8 --concurrency 1 4 8
```

A longer benchmark: `--isl 512 --osl 128 --requests 64 --concurrency 1 2 4 8 16 32`. The benchmark is CPU-only and generates random token IDs with a reproducible seed. Warmup is excluded. Actual token counts are read from API usage; the benchmark stops if requests fail or lengths differ. Results are saved under `results/benchmark_results/`.

```bash
# On an environment with matplotlib installed:
python3 benchmarking/plot_benchmark.py results/benchmark_results/<run1> results/benchmark_results/<run2>
# Release the allocation when finished:
scancel JOBID
```

Use the same workload, model revision, precision, parallelism, scheduling limits and hardware when comparing engines. The two default multi-node configurations are **different**: TP=4/PP=2 versus TP=8/PP=1. Use matched configurations for cross-engine comparisons; verify actual placement and support. The GPU-memory-utilization and KV-cache-fraction flags have different meanings across engines, so record rather than equate them.

## 5. Experiments and interpretation

| Experiment | Nodes | GPUs | TP | PP | Priority |
|---|---:|---:|---:|---:|---|
| Baseline | 1 | 1 | 1 | 1 | Core |
| Intra-node TP | 1 | 4 | 4 | 1 | Core |
| Inter-node TP | 2 | 8 | 8 | 1 | Core (TRT default) |
| Hybrid TP/PP | 2 | 8 | 4 | 2 | Core (vLLM default) |
| Matched cross-engine configurations | 2 | 8 | 4 or 8 | 2 or 1 | Extension, validate first |

A 1B model fits on one GH200; distributing it is a teaching experiment, not a performance recommendation. More GPUs may increase latency due to communication and synchronization. See the [exercises](exercises/README.md) and [performance guide](docs/performance_metrics.md).

## Validation status and safety

The original TensorRT-LLM two-node MPI/NCCL/MPS workflow and CPU-only serving benchmark were exercised successfully on Olivia by the course author. This package adapts those scripts and the supplied vLLM Ray offline launcher to a common repository layout. **The refactored launchers, generalized single-node TensorRT-LLM path, new vLLM online server, replacement offline recipe and optional adapter/quantization features must be tested on Olivia before teaching.** Local syntax and mock HTTP tests are not GPU validation. See [validation and provenance](docs/validation.md).

Only use allocated GPUs and trusted compute nodes. Loopback HTTP is not authentication on a shared host; select a free port, confirm the API belongs to your job, and do not submit confidential prompts. Ray control-plane traffic must stay on trusted allocated nodes; do not expose it publicly. See [site notes](systems/olivia/README.md).

## References

- [vLLM 0.12.0: Parallelism and scaling](https://docs.vllm.ai/en/v0.12.0/serving/parallelism_scaling/)
- [vLLM 0.12.0: Docker](https://docs.vllm.ai/en/v0.12.0/deployment/docker/)
- [TensorRT-LLM 1.2.0rc4: Quick start](https://nvidia.github.io/TensorRT-LLM/1.2.0rc4/quick-start-guide.html)
- [Sigma2 Olivia](https://documentation.sigma2.no/hpc_machines/olivia.html) and [NCCL](https://documentation.sigma2.no/hpc_machines/olivia/nccl.html)
- [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/), [CUDA MPS](https://docs.nvidia.com/deploy/mps/), [Slurm MPI](https://slurm.schedmd.com/mpi_guide.html), [Apptainer GPU support](https://apptainer.org/docs/user/latest/gpu.html)

## License

The repository owner should select and add an appropriate license before public distribution. Third-party frameworks, container images and model weights retain their own licenses. See [LICENSE.md](LICENSE.md).
