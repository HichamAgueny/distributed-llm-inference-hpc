# Exercise 3 — Single-node tensor parallelism

**Goal:** compare one GPU and four GPUs. Submit `./submit.sh vllm 4gpu serve` and, later, `./submit.sh trtllm 4gpu serve`. Inspect TP/PP, CPU/task counts and worker mapping. Monitor while sending the same quick benchmark used for the baseline. Record aggregate throughput and TTFT; cancel each job after measurement. Explain any slowdown and the difference between GPU memory allocation and GPU activity.
