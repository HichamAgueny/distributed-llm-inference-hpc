#!/bin/bash
set -euo pipefail
umask 077
source "$(dirname "$(readlink -f "$0")")/../setup_env.sh"
if [[ ${1:-} != --local ]]; then
    [[ $# -ge 2 ]] || { echo 'Usage: benchmark_serving.sh JOBID {vllm|trtllm} [Python benchmark options]'; exit 2; }
    job=$1; framework=$2; shift 2
    nodes=$(bash "$COURSE_ROOT/utils/job_nodes.sh" "$job"); node=${nodes%%$'\n'*}
    printf -v cmd '%q ' env "MODEL_PATH=$MODEL_PATH" "TRTLLM_IMAGE=$TRTLLM_IMAGE" "VLLM_IMAGE=$VLLM_IMAGE" "SERVER_PORT=$SERVER_PORT" bash "$COURSE_ROOT/benchmarking/benchmark_serving.sh" --local "$job" "$framework" "$@"
    exec ssh -o ConnectTimeout=10 "$node" "$cmd"
fi
job=$2; framework=$3; shift 3
case "$framework" in vllm) image=$VLLM_IMAGE;; trtllm) image=$TRTLLM_IMAGE;; *) exit 2;; esac
[[ -f "$image" && -f "$MODEL_PATH/tokenizer.json" ]] || { echo 'Missing image/tokenizer'; exit 1; }
mkdir -p "$COURSE_ROOT/results/benchmark_results"
result=$(mktemp -d "$COURSE_ROOT/results/benchmark_results/${framework}-${job}.XXXXXX")
export APPTAINERENV_CUDA_VISIBLE_DEVICES='' APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONUNBUFFERED=1
export APPTAINERENV_NO_PROXY='*' APPTAINERENV_no_proxy='*'
export APPTAINERENV_OMP_NUM_THREADS=1
# HTTP-only: no --nv, torch or tensorrt_llm import.
echo "Results: $result"
apptainer exec --cleanenv --bind "$COURSE_ROOT:$COURSE_ROOT" --bind "$MODEL_PATH:$MODEL_PATH:ro" "$image" python3 "$COURSE_ROOT/benchmarking/benchmark_serving.py" --base-url "http://127.0.0.1:$SERVER_PORT" --tokenizer "$MODEL_PATH/tokenizer.json" --output "$result" --framework "$framework" --job-id "$job" "$@" 2>&1 | tee "$result/benchmark.log"
