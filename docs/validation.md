# Validation and provenance

The archive is a course repository scaffold with executable implementations, not a claim that every configuration has passed on the cluster.

| Component | Provenance / status |
|---|---|
| TensorRT-LLM two-node MPI/MPS launch | Adapted from the course author's supplied `run_trtllm_serve_mps_2nodes_deps.slurm`; original 8-GPU all-reduce and serving succeeded on Olivia in prior experiments. The refactor adds configuration, dynamic GPU/rank counts and separate tests. |
| TensorRT-LLM single-node launch | Generalized from the two-node launcher; original single-node scripts were not supplied in this archive. Revalidate partial GPU allocation and MPS remapping. |
| vLLM Ray multi-node path | Based on the supplied Slurm script: one task per node, TP=4/PP=2, shared readiness/done markers. The package changes environment isolation, library bindings and Ray lifecycle; retest. |
| vLLM single-node and serving | Newly added multiprocessing/HTTP workflows; not cluster-tested. |
| vLLM offline recipe | Newly implemented because the original Python script and prompt dataset were not provided. Includes synthetic prompts and optional adapters/quantization. |
| Benchmark | Adapted from the successful CPU-only benchmark; common interface, same inputs, failure detection; local mock test included. Real API support still needs verification on both engines. |
| Containers | No images or model weights bundled. Actual custom vLLM definition missing; helper takes the original definition, or use a separately validated upstream image. |
| Documentation | New full-day course materials, no invented performance results; instructor lecture outlines in Markdown, not finished PDF slides. |

Local checks: Bash syntax (including generated wrappers), Python compilation, mock streaming HTTP benchmark, fake sbatch submission parameter checks, and archive integrity. See `tests/LOCAL_VALIDATION.md` for actual local results. These cannot test the availability of site modules, PMIx/CXI ABI, CUDA device mappings, GPU performance or Ray placement. Complete the instructor checklist on Olivia before publication or teaching.
