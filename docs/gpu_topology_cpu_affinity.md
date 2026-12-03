# GPU topology and CPU affinity

Olivia has four GH200s per node. Each Grace CPU has 72 cores and is closely connected to its Hopper GPU via NVLink-C2C. A process's CPU affinity controls where its threads may run; GPU affinity/visibility controls device access or mapping. NUMA locality can affect host memory latency, bandwidth and GPU access. Do not assume all CPU cores are equally close to all GPUs.

Inside an allocation, run `utils/check_gpu_topology.sh` (use the repository path). Inspect `nvidia-smi topo -m`, `lscpu`, GPU UUIDs and compute mode. The course uses one Slurm task per node with 288 CPUs for four-GPU vLLM, and four MPI tasks with 72 CPUs each for four-GPU TensorRT-LLM. `--cpu-bind=cores` is not itself proof of optimal CPU-to-GPU locality; verify actual binding and local rank to device mapping. `--mem-per-gpu` requests scheduler-managed host memory, not GPU HBM.
