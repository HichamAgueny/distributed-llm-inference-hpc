# Instructor checklist

Before the workshop:

- Obtain account/reservation and enough simultaneous GPU allocations. Use two/three participants per eight-GPU allocation if needed. Check SSH policy and trusted networking for Ray; confirm GPU cgroup isolation and MPS device mapping. Prefer dedicated nodes for serving where possible.
- Stage the exact custom vLLM SIF, TensorRT-LLM SIF, model revision and optional adapter on shared storage. Verify hashes/versions and site driver compatibility. No builds or downloads during class.
- Configure `configs/cluster.env`, create benchmark CPU dependencies and nvitop environment. Verify port availability; set a non-conflicting local serving port per group if nodes are shared.
- Run every core configuration, including both frameworks' online API smoke tests, the two-node NCCL test, monitor scripts, and the exact quick benchmark. Retain logs and real reference results in an instructor-only folder; publish only approved sanitized examples.
- Verify that the scripts work when participants launch from a different working directory via `submit.sh`. Confirm a `scancel` stops only the associated serving/MPS/Ray processes. Inspect leftover diagnostics after jobs exit.
- Prepare fallback logs/plots from actual runs for groups waiting on resources. If time is limited, assign different configurations to groups and combine results for analysis. Keep optional LoRA, quantization and advanced profiling out of the core six-hour agenda.

Do not publish personal paths, internal proxy addresses, credentials, unapproved logs or model files. Confirm licensing and institutional permissions. See [validation](validation.md).
