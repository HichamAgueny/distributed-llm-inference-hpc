# Exercise 1 — Environment validation

**Goal:** identify resources and verify the environment. Configure account, model and image paths. Run `bash tests/check_communication_env.sh`. Inspect module versions and the Slurm MPI plugins. On an allocated node inspect GPU topology with `utils/check_gpu_topology.sh`. Record GPU count, UUIDs, compute mode and CPU layout. Explain what a Slurm allocation proves and what it does not prove. Confirm both SIFs and the shared model path exist before proceeding.
