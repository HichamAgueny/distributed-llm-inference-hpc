#!/bin/bash
set -euo pipefail
# Keep scheduler/network state in a clean container environment.
while IFS= read -r var; do
    case "$var" in
        SLURM_*|SLINGSHOT_*|FI_*|CXI_*|NCCL_*|HSA_*|CRAY_*|CUDA_VISIBLE_DEVICES)
            export "APPTAINERENV_${var}=${!var}";;
    esac
done < <(compgen -e)
for var in COURSE_ROOT MODEL_PATH TP_SIZE PP_SIZE GPUS_PER_NODE RUN_MODE RUN_DIR HEAD_NODE HEAD_IP RAY_PORT RAY_ADDRESS VLLM_DISTRIBUTED_BACKEND SERVER_PORT MAX_SEQ_LEN MAX_BATCH_SIZE PROMPT_FILE LORA_PATH QUANTIZATION MAX_LORA_RANK HF_HOME VLLM_CACHE_ROOT; do
    export "APPTAINERENV_${var}=${!var}"
done
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONUNBUFFERED=1
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1
export APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn APPTAINERENV_VLLM_USE_AOT_COMPILE=0
export APPTAINERENV_VLLM_NCCL_SO_PATH=/opt/nccl/lib/libnccl.so.2 APPTAINERENV_RAY_DEDUP_LOGS=0
export APPTAINERENV_NO_PROXY='*' APPTAINERENV_no_proxy='*'
binds=(--bind "$COURSE_ROOT:$COURSE_ROOT" --bind "$MODEL_PATH:$MODEL_PATH:ro" --bind "$RUN_DIR:$RUN_DIR" --bind "$HF_HOME:$HF_HOME" --bind "$VLLM_CACHE_ROOT:$VLLM_CACHE_ROOT" --bind /cluster/software:/cluster/software:ro --bind "$HOST_NCCL_PATH:/opt/nccl:ro" --bind "$HOST_AWS_OFI_NCCL_PATH:/opt/aws-ofi-nccl/lib:ro" --bind "$HOST_LIBFABRIC_LIB_PATH:/opt/libfabric/lib:ro" --bind "$HOST_LIBFABRIC_LIB_PATH:$HOST_LIBFABRIC_LIB_PATH:ro" --bind "$HOST_LIBFABRIC_INCLUDE_PATH:/opt/libfabric/include:ro")
for soname in libcxi.so.1 libjson-c.so.5 libxpmem.so.0 libnl-3.so.200; do
    src=$(readlink -f "$HOST_CXI_LIB_PATH/$soname")
    [[ -r "$src" ]] || exit 1
    binds+=(--bind "$src:$RUN_DIR/cxi-libs/$soname:ro")
done
if [[ -n "$LORA_PATH" ]]; then binds+=(--bind "$LORA_PATH:$LORA_PATH:ro"); fi
if [[ "$RUN_MODE" == offline ]]; then binds+=(--bind "$PROMPT_FILE:$PROMPT_FILE:ro"); fi
exec apptainer exec --cleanenv --nv "${binds[@]}" "$VLLM_IMAGE" bash "$COURSE_ROOT/vllm/inside_container.sh"
