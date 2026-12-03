# Optional — Pipeline parallelism

Run matched TP=4/PP=2 and TP=8/PP=1 configurations using `./submit.sh FRAMEWORK 8gpu serve 4 2` and `./submit.sh FRAMEWORK 8gpu serve 8 1` sequentially. Verify support and actual stage/rank placement first. Compare the same workload and concurrency. Discuss collective communication, activation transfers and pipeline bubbles.
