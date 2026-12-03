# LLM inference fundamentals

Inference executes a trained model without updating its weights. Prefill processes input tokens and builds the KV cache; autoregressive decoding repeatedly produces the next token using the cached keys and values. Prefill often has higher arithmetic intensity than decoding, which can be limited by weight/KV-cache memory traffic. These are tendencies, not universal bottlenecks: batch size, precision, context, hardware and kernels matter.

A serving scheduler combines requests (continuous batching) to improve utilization; queued requests can raise TTFT. KV cache stores attention keys and values for previous tokens, and memory grows with live sequences and context. Paged KV cache management reduces allocation fragmentation. Tensor parallelism splits individual layers, pipeline parallelism splits layers across stages; data parallel replicas process independent requests. See [parallelism](tensor_pipeline_parallelism.md).

**Offline vs online:** offline generation consumes a prompt list and ends; online serving receives requests over an API and stays active. Offline tokens/s and online tokens/s are not automatically comparable. Use the same online benchmark for both engines.
