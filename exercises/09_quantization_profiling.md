# Optional — Quantization and profiling

Use an available, compatible quantized checkpoint and a supported method, e.g. `MODEL_PATH=/shared/path/to/quantized-checkpoint QUANTIZATION=awq ./submit.sh vllm 4gpu offline`. Compare to an equivalent unquantized offline workload. Record quantization format, precision and output quality. Do not assume a method is supported for every model or device.

For deeper diagnostics, use Nsight Systems in a separate short run using site-approved profiling commands. Inspect compute kernels, collective kernels, communication and idle gaps. Do not mix traced and untraced measurements in a throughput comparison.
