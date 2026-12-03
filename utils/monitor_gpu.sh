#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
[[ $# == 1 ]] || { echo 'Usage: monitor_gpu.sh JOBID'; exit 2; }
nodes=$(bash "$root/job_nodes.sh" "$1")
while true; do
    printf '\033[H\033[J'; date
    for node in $nodes; do
        echo "=== $node ==="
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$node" 'nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv' || echo "Monitoring failed on $node" >&2
    done
    sleep 2
done
