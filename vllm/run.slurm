#!/bin/bash
#SBATCH --job-name=vllm
#SBATCH --partition=accel
#SBATCH --time=00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --mem-per-gpu=96G
#SBATCH --output=out/%x-%j.out
set -euo pipefail
umask 077
source "${SLURM_SUBMIT_DIR}/setup_env.sh"
source "$COURSE_ROOT/systems/olivia/modules.sh"
source "$COURSE_ROOT/systems/olivia/paths.sh"
source "$COURSE_ROOT/systems/olivia/nccl_env.sh"
export GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:?}
export TP_SIZE=${TP_SIZE:-$GPUS_PER_NODE} PP_SIZE=${PP_SIZE:-$SLURM_JOB_NUM_NODES}
export RUN_MODE=${RUN_MODE:-serve}
(( TP_SIZE * PP_SIZE == GPUS_PER_NODE * SLURM_JOB_NUM_NODES )) || { echo 'TP x PP mismatch'; exit 1; }
[[ "$RUN_MODE" == serve || "$RUN_MODE" == offline ]] || exit 2
[[ -f "$VLLM_IMAGE" && -d "$MODEL_PATH" ]] || { echo 'Missing image/model'; exit 1; }
export PROMPT_FILE=${PROMPT_FILE:-$COURSE_ROOT/shared/prompts/prompt_QA.json}
export LORA_PATH=${LORA_PATH:-} QUANTIZATION=${QUANTIZATION:-None} MAX_LORA_RANK=${MAX_LORA_RANK:-64}
export HF_HOME=${HF_HOME:-$COURSE_ROOT/hf_cache} VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$COURSE_ROOT/.cache/vllm}
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$HOME/.inference-jobs"
chmod 700 "$HOME/.inference-jobs"
export RUN_DIR=$(mktemp -d "$HOME/.inference-jobs/vllm-${SLURM_JOB_ID}.XXXXXX")
mkdir -m 700 "$RUN_DIR/cxi-libs"
for soname in libcxi.so.1 libjson-c.so.5 libxpmem.so.0 libnl-3.so.200; do
    [[ -r "$HOST_CXI_LIB_PATH/$soname" ]] || { echo "Missing $soname"; exit 1; }
    : > "$RUN_DIR/cxi-libs/$soname"
done
export HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
export HEAD_IP=$(getent ahostsv4 "$HEAD_NODE" | awk 'NR==1 {print $1}')
[[ -n "$HEAD_IP" ]] || exit 1
export RAY_PORT=${RAY_PORT:-6379}
export RAY_ADDRESS="$HEAD_IP:$RAY_PORT"
export VLLM_DISTRIBUTED_BACKEND=mp
if (( SLURM_JOB_NUM_NODES > 1 )); then export VLLM_DISTRIBUTED_BACKEND=ray; fi
# The original Ray script starts one runtime per allocated node in one Slurm step.
echo "API server node: $HEAD_NODE"
echo "API address: 127.0.0.1:$SERVER_PORT"
echo "TP=$TP_SIZE PP=$PP_SIZE backend=$VLLM_DISTRIBUTED_BACKEND mode=$RUN_MODE"
echo "Diagnostic directory: $RUN_DIR"
args=(--nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --gpus-per-node="$GPUS_PER_NODE" --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores --gpu-bind=none --mpi=none --kill-on-bad-exit=1 --label)
if (( SLURM_JOB_NUM_NODES > 1 )); then args+=(--network=disable_rdzv_get); fi
srun "${args[@]}" bash "$COURSE_ROOT/vllm/launch_container.sh"
