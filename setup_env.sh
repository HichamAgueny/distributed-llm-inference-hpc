#!/bin/bash
# Source this file (also sourced by the launchers).
export COURSE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$COURSE_ROOT/configs/cluster.env" ]]; then
    source "$COURSE_ROOT/configs/cluster.env"
fi
export MODEL_PATH="${MODEL_PATH:-$COURSE_ROOT/shared/models/Llama-3.2-1B-Instruct}"
export TRTLLM_IMAGE="${TRTLLM_IMAGE:-$COURSE_ROOT/apptainer/tensorrt_llm/tensorrt-llm-1.2.0rc4-release.sif}"
export VLLM_IMAGE="${VLLM_IMAGE:-$COURSE_ROOT/apptainer/vllm/vllm0.12_cu131_py3.12_arm_custom.sif}"
export SLURM_PARTITION="${SLURM_PARTITION:-accel}"
export SERVER_PORT="${SERVER_PORT:-8000}"
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
export PYTHONNOUSERSITE=1
