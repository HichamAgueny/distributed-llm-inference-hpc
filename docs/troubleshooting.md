# Troubleshooting

| Symptom | Checks |
|---|---|
| Missing node or empty hostlist | `squeue -j JOBID`; ensure job is running and owned by you; `sacct -j JOBID --format=JobID,State,ExitCode,NodeList`. |
| API unreachable | Check `API server node` and startup logs; connect to that node; use `curl --noproxy '*' http://127.0.0.1:8000/v1/models`; check port collision and job lifetime. |
| MPI/PMIx error | `srun --mpi=list`, confirm compatible container MPI, Slurm PMIx env forwarding and rank distribution. Do not remove PMIx variables indiscriminately. |
| Exec format error | Shell wrapper must have valid first-line shebang and Unix line endings; launch with explicit `bash` if needed. |
| OFI/libfabric load failure | `ldd` the exact plugin inside the container, inspect selected RPATH and missing SONAMEs; match module versions rather than binding the entire host library path. |
| No CUDA devices or FlashInfer sm75 error in client | Use the CPU-only HTTP benchmark, which does not import torch/TensorRT-LLM; do not expose GPUs just to satisfy an HTTP client. |
| CUDA context initialization error | Verify Slurm device visibility, GPU compute mode, MPS startup/pipe path and exclusive-process restrictions. Do not change compute mode. |
| Ray timeout | Check head/worker IP resolution, ports and network permissions, resource totals, worker logs and matching container paths. `--network=disable_rdzv_get` is site-specific. |
| Benchmark failures/length mismatches | Check HTTP errors, token ID support, `ignore_eos`, usage event and context limit; do not compare failed runs. |
| `grep: binary file matches` | Use `grep -a` to inspect the serving log. |
| nvitop missing | Use `utils/monitor_gpu.sh` or install in the shared venv prior to class. |

Useful log commands (replace the placeholder with the actual path):

```bash
LOG=out/trtllm-8gpu-serve-12345.out
# Replace with the actual log filename
grep -aEi 'error|exception|traceback|failed' "$LOG" | tail -50
grep -aoE 'rank [0-9]+ nranks [0-9]+' "$LOG" | sort -u
grep -aE 'Selected provider|Using network AWS|GDRDMA' "$LOG" | head -50
```

The above assignment is illustrative; use e.g. `LOG=out/trtllm-8gpu-serve-12345.out` in Bash. Always inspect the actual serving log rather than a prior NCCL test log when verifying inference. Optional warnings (e.g. deprecated pynvml or missing gocryptfs) may be benign; diagnose the actual terminal error.
