# Environment and communication validation

From the root, `bash tests/check_communication_env.sh` checks host modules and paths (some fabric checks may require a compute allocation). Inside an existing GPU allocation, `bash utils/check_gpu_topology.sh` and `apptainer exec --nv "$TRTLLM_IMAGE" python3 "$COURSE_ROOT/tests/check_gpu_env.py"` show GPU visibility. Do not initialize CUDA concurrently on a GPU already occupied by another exclusive-process workload.

`./tests/run_nccl_test.sh 8gpu` submits the MPI preflight followed by NCCL all-reduce using the same runtime environment as serving. All eight ranks must report sum 36. On four ranks expect 10; on one rank expect 1. The preflight checks Slurm/MPI rank identity and host placement. A passing communication test is not proof that the model uses all GPUs. During actual serving inspect communicator size, GPU utilization and transport logs.
