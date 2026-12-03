#!/bin/bash
set -euo pipefail
umask 077
export LD_LIBRARY_PATH="/opt/nccl/lib:/opt/aws-ofi-nccl/lib:/opt/libfabric/lib:$RUN_DIR/cxi-libs:${LD_LIBRARY_PATH:-}"
export NCCL_NET_PLUGIN=/opt/aws-ofi-nccl/lib/libnccl-net.so
if [[ ! -f "$NCCL_NET_PLUGIN" ]]; then export NCCL_NET_PLUGIN=/opt/aws-ofi-nccl/lib/libnccl-net-ofi.so; fi
[[ -r "$NCCL_NET_PLUGIN" && -r "$VLLM_NCCL_SO_PATH" ]] || exit 1
if [[ -d /opt/libfabric/lib/libfabric ]]; then export FI_PROVIDER_PATH=/opt/libfabric/lib/libfabric; fi
ldd "$NCCL_NET_PLUGIN" | tee "$RUN_DIR/ldd-${SLURM_NODEID}.txt"
if grep -q 'not found' "$RUN_DIR/ldd-${SLURM_NODEID}.txt"; then exit 1; fi
export VLLM_HOST_IP=$(getent ahostsv4 "$SLURMD_NODENAME" | awk 'NR==1 {print $1}')
[[ -n "$VLLM_HOST_IP" ]] || exit 1
export OMP_NUM_THREADS=1 NUMEXPR_MAX_THREADS=72
# Keep job-private Ray temporary files and avoid killing unrelated Ray jobs.
RAY_TMP=$(mktemp -d "/tmp/vllm-ray.${SLURM_JOB_ID}.XXXXXX")
RAY_PID=''
cleanup() {
    if [[ "$SLURMD_NODENAME" == "$HEAD_NODE" ]]; then touch "$RUN_DIR/done"; fi
    if [[ -n "$RAY_PID" ]]; then kill "$RAY_PID" 2>/dev/null || true; wait "$RAY_PID" 2>/dev/null || true; fi
    # Slurm terminates all remaining processes in the step cgroup on exit.
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
run_inference() {
    if [[ "$RUN_MODE" == serve ]]; then
        # Core comparison uses a base model only. Optional LoRA/quantization is offline.
        [[ -z "$LORA_PATH" && "$QUANTIZATION" == None ]] || { echo 'Use offline mode for the optional adapter/quantization exercise'; return 2; }
        vllm serve "$MODEL_PATH" --host 127.0.0.1 --port "$SERVER_PORT" \
            --tensor-parallel-size "$TP_SIZE" --pipeline-parallel-size "$PP_SIZE" \
            --distributed-executor-backend "$VLLM_DISTRIBUTED_BACKEND" \
            --max-model-len "$MAX_SEQ_LEN" --max-num-seqs "$MAX_BATCH_SIZE" \
            --gpu-memory-utilization 0.8 --dtype bfloat16
    else
        python "$COURSE_ROOT/vllm/recipes/vllm_distributed_ray.py" \
            --model "$MODEL_PATH" --prompt-file "$PROMPT_FILE" --lora-path "$LORA_PATH" \
            --quantization "$QUANTIZATION" --max-lora-rank "$MAX_LORA_RANK" \
            --tensor-parallel-size "$TP_SIZE" --pipeline-parallel-size "$PP_SIZE" \
            --backend "$VLLM_DISTRIBUTED_BACKEND" --max-model-len "$MAX_SEQ_LEN"
    fi
}
if [[ "$VLLM_DISTRIBUTED_BACKEND" == mp ]]; then
    unset RAY_ADDRESS
    run_inference
elif [[ "$SLURMD_NODENAME" == "$HEAD_NODE" ]]; then
    # Ray control plane uses the allocated private network. Do not expose to untrusted peers.
    ray start --head --node-ip-address="$HEAD_IP" --port="$RAY_PORT" --num-cpus="$SLURM_CPUS_PER_TASK" --num-gpus="$GPUS_PER_NODE" --include-dashboard=false --disable-usage-stats --temp-dir="$RAY_TMP" --block &
    RAY_PID=$!
    # Wait for the head service before allowing other nodes to join.
    timeout 120s bash -c 'until ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; do sleep 2; done'
    touch "$RUN_DIR/head_ready"
    timeout 120s python - <<'PYTHON'
import os, time, ray
ray.init(address=os.environ['RAY_ADDRESS'])
n = int(os.environ['SLURM_JOB_NUM_NODES'])
g = n * int(os.environ['GPUS_PER_NODE'])
while True:
    actual_n = sum(x['Alive'] for x in ray.nodes())
    actual_g = ray.cluster_resources().get('GPU', 0)
    print(f'Ray resources: {actual_n}/{n} nodes; {actual_g}/{g} GPUs', flush=True)
    if actual_n == n and actual_g == g: break
    if actual_n > n or actual_g > g: raise RuntimeError('Unexpected Ray resources')
    time.sleep(2)
ray.shutdown()
PYTHON
    ray status --address="$RAY_ADDRESS"
    run_inference
else
    start=$SECONDS
    until [[ -f "$RUN_DIR/head_ready" ]]; do
        [[ ! -f "$RUN_DIR/done" ]] && (( SECONDS - start < 120 )) || exit 1
        sleep 2
    done
    ray start --address="$RAY_ADDRESS" --node-ip-address="$VLLM_HOST_IP" --num-cpus="$SLURM_CPUS_PER_TASK" --num-gpus="$GPUS_PER_NODE" --block &
    RAY_PID=$!
    until [[ -f "$RUN_DIR/done" ]]; do
        kill -0 "$RAY_PID" 2>/dev/null || { echo 'Ray worker exited'; exit 1; }
        sleep 2
    done
fi
