# Tensor and pipeline parallelism

TP partitions weights and computation within layers. Partial results are exchanged using collectives (e.g. all-reduce or all-gather, depending on implementation). PP partitions layers into stages; intermediate activations travel between stages. Pipeline bubbles and stage imbalance can increase latency; multiple in-flight requests can improve throughput. TP across nodes may be communication-intensive; PP across nodes can reduce the frequency of cross-node collective traffic, but is not universally faster.

For this course with data parallelism disabled: GPUs = TP × PP. Model head counts, hidden dimensions, layer distribution and supported kernels constrain the valid configurations. Verify the runtime placement; Ray resource totals do not guarantee stage placement.

```text
TP=8, PP=1: [Node 0: ranks 0..3] <--- TP collectives ---> [Node 1: ranks 4..7]
TP=4, PP=2: [Node 0: TP group/stage 0] ---> activations ---> [Node 1: TP group/stage 1]
```

The diagrams represent the intended placement, not a measured topology. Compare identical 1/4/8 GPU workloads, then TP=8/PP=1 versus TP=4/PP=2 at the same total GPU count. The 1B model is deliberately small; a single GPU can outperform distributed configurations. For larger models, distribution may be necessary to fit weights and cache in aggregate GPU memory.
