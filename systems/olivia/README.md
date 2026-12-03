# Olivia profile

- Four GH200 GPUs and 288 Grace CPU cores per node. The course allocates 72 CPUs per GPU and 96G host-memory request per GPU. Slurm memory flags describe scheduler-managed memory, not a guarantee of GPU HBM capacity.
- `modules.sh`: NRIS/GPU and NCCL 2.30.4 with CUDA 13.0 host module; `paths.sh`: matching AWS OFI NCCL 1.19.1, NRIS libfabric 2.3.1, selected host CXI dependencies. `nccl_env.sh`: site-specific provider settings from the original tested TRT workflow.
- TensorRT-LLM uses PMIx (`srun --mpi=list`), MPI process coordination, NCCL collectives and private node-local MPS. vLLM uses single-node multiprocessing or one Ray launcher per node; `--network=disable_rdzv_get` is Olivia-specific.
- The `libcxi`, `libjson-c`, `libxpmem` and `libnl` SONAME files are bound individually instead of exposing all host `/usr/lib64` in the container loader path. Validate the actual `ldd` and runtime library resolution. The TRT test expects runtime NCCL version code 23004; torch may report its build-time version separately.
- GPU isolation matters for partial-node jobs. Confirm Slurm cgroup and MPS visibility/UUID mapping with the site before releasing these examples. If another user can access a loopback server on a shared compute node, do not send sensitive data. Ray jobs require trusted private networking and exclusive allocations; if the site cannot provide isolation, do not run the Ray exercise.
- Do not hardcode personal accounts, credentials or proxy addresses. Set optional reservation/account in local configuration. Use the approved proxy only where required, not for loopback traffic.

Reference: [Sigma2 Olivia NCCL](https://documentation.sigma2.no/hpc_machines/olivia/nccl.html).
