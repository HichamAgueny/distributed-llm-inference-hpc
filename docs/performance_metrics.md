# Serving performance metrics

| Metric | Definition | Unit |
|---|---|---|
| TTFT | Time from sending a request to its first generation event | ms |
| TPOT | (End-to-end latency − TTFT)/(generated tokens − 1), for outputs longer than one token | ms/token |
| ITL | Interval between successive streamed generation events; may represent multiple tokens | ms |
| E2E | Time from sending to complete stream | ms |
| Request throughput | Successful requests / measured wall time | requests/s |
| Output throughput | Sum of generated tokens / measured wall time | tokens/s |
| Total throughput | Sum of input and output tokens / measured wall time | tokens/s |

Client-observed timings include HTTP and scheduler overhead. TPOT includes final-response overhead in this client. P50 is median; P99 is a tail estimate, not worst-case latency. A short 8–64 request exercise is useful for smoke testing, not a reliable P99 claim. For robust statistics use repeated long runs, e.g. 1000 or more requests. Client concurrency is not GPU batch size. With a maximum batch size of eight, concurrency above eight may increase queue time.

For each run record model revision, dtype, TP/PP, hardware, cache/scheduler settings, input/output token lengths, concurrency, warmup and success count. Same inputs across runs are essential; prefix-cache effects can alter prefill. Use a controlled cache policy and verify actual lengths. Do not interpret GPU utilization as FLOP efficiency or throughput divided by GPU count as a device-level measurement.

Suggested workload matrix: short (128/32), balanced (512/128), prefill-heavy (1024/128), decode-heavy (128/512). All fit the default sequence length of 2048. Compare the same workload before changing parameters.
