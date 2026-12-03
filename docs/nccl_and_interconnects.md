# NCCL and interconnects

NCCL provides GPU collectives and point-to-point communication. MPI/PMIx initializes and coordinates ranks in the TensorRT-LLM workflow; Ray manages resources and distributed workers in vLLM. Neither replaces NCCL GPU communication in these examples. Intra-node communication may use peer-to-peer/NVLink; off-node NCCL on Olivia uses AWS OFI NCCL over libfabric and CXI on Slingshot.

Before running a model, validate eight ranks with `./submit.sh trtllm 8gpu nccl-test`. Expected: MPI rank identity and 4 ranks on each node, sum 36 for all-reduce, `ALL 8 NCCL RANKS PASSED`. Inspect `ldd`, `Selected provider is cxi`, `Using network AWS Libfabric` and `GDRDMA` if present. A channel initialized with GDRDMA indicates the configured path, not measured bandwidth or proof of traffic during inference.

During serving, check the actual serving log for communicator sizes, ranks and OFI/CXI initialization. `nvitop` activity on both nodes strengthens the evidence. For more definitive communication analysis use Nsight Systems or a short separate run with `NCCL_DEBUG=TRACE` and `NCCL_DEBUG_SUBSYS=COLL,CALL` (the site script must allow these overrides). CUDA graph replay may not emit one host collective API trace per replay. Do not benchmark with tracing enabled. Use site-provided fabric counters or NCCL tests for quantitative bandwidth.
