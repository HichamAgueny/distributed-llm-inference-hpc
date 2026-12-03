# Exercise 5 — Benchmark and monitor

**Goal:** measure the latency-throughput tradeoff. Use one running server per group; run `./benchmarking/benchmark_serving.sh JOBID FRAMEWORK --isl 128 --osl 32 --requests 8 --concurrency 1 4 8`. If time permits, use ISL=512, OSL=128, 64 prompts and concurrency 1/4/8/16/32. Observe `nvitop` or the nvidia-smi monitor. Inspect CSV and plot results. Explain TTFT, TPOT, E2E and why client concurrency differs from batch size. Mark failed/length-mismatched runs as invalid. Do not infer robust P99 from eight samples.
