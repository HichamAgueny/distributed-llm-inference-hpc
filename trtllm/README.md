# TensorRT-LLM inference

Reference image: NVIDIA TensorRT-LLM 1.2.0rc4. The course uses the PyTorch backend and `trtllm-llmapi-launch trtllm-serve`. The adapted launcher derives rank counts from the allocation, preserves the original PMIx forwarding, validates MPI placement and starts one private MPS service per node.

## Step-by-step

1. Set image/model paths and your Slurm account in `configs/cluster.env`.
2. Run a single-GPU serving job: `./submit.sh trtllm 1gpu serve`.
3. Check the API startup in `out/`; connect with `./utils/connect_server.sh JOBID`. Run the quick benchmark and monitor GPU activity.
4. Cancel the server and repeat with `./submit.sh trtllm 4gpu serve`.
5. Validate multi-node MPI/NCCL using `./submit.sh trtllm 8gpu nccl-test`.
6. Inspect output for `MPI PREFLIGHT PASSED`, `ALL 8 NCCL RANKS PASSED`, `Selected provider is cxi` and network selection. An all-reduce of eight rank values (1 through 8) must equal 36 on each rank.
7. Submit `./submit.sh trtllm 8gpu serve`. Check `TP=8`, `PP=1` in the log and the eight-rank communicator in the serving logs.
8. Benchmark and monitor both nodes. Optional: `./submit.sh trtllm 8gpu serve 4 2`.

| Shape | Nodes | GPUs/node | Slurm tasks/node | CPUs/task | Default TP/PP |
|---|---:|---:|---:|---:|---|
| 1gpu | 1 | 1 | 1 | 72 | 1/1 |
| 4gpu | 1 | 4 | 4 | 72 | 4/1 |
| 8gpu | 2 | 4 | 4 | 72 | 8/1 |

The 2-node source workflow was validated on Olivia; the generalized launcher and the single-node variants in this layout require retesting. MPS remaps devices: the launcher removes CUDA_VISIBLE_DEVICES for clients after starting the daemon with the Slurm-provided visible set, and checks the resulting device count. **This assumes correctly enforced Slurm GPU device cgroups and that the daemon sees exactly the allocated GPUs.** Instructors must confirm device UUID mapping, particularly on partially allocated nodes. Do not use this path on a site without that isolation.

MPS pipe/log directories are private and job-specific. The script does not stop global MPS services. Its diagnostics remain in `~/.trtllm-jobs/`. After jobs end and diagnostics are collected, remove only the corresponding job directory. Do not delete an active job directory.

`NCCL_DEBUG=INFO` verifies communicator/network initialization. Trace collectives or use Nsight Systems in a separate diagnostic run for execution-level evidence, not during timed benchmarking.
