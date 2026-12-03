#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/setup_env.sh"
usage() { echo "Usage: $0 {vllm|trtllm} {1gpu|4gpu|8gpu} [serve|offline|nccl-test] [TP PP]" >&2; exit 2; }
[[ $# -ge 2 && $# -le 5 && $# -ne 4 ]] || usage
framework=$1; shape=$2; mode=${3:-serve}
case "$framework" in vllm|trtllm) ;; *) usage;; esac
case "$shape" in 1gpu) nodes=1; gpus=1;; 4gpu) nodes=1; gpus=4;; 8gpu) nodes=2; gpus=4;; *) usage;; esac
if [[ "$framework" == vllm ]]; then
    [[ "$mode" == serve || "$mode" == offline ]] || usage
    tasks=1; cpus=$((72*gpus)); tp=$gpus; pp=$nodes
else
    [[ "$mode" == serve || "$mode" == nccl-test ]] || usage
    tasks=$gpus; cpus=72; tp=$((nodes*gpus)); pp=1
fi
export TP_SIZE=${4:-$tp} PP_SIZE=${5:-$pp} RUN_MODE=$mode
[[ "$TP_SIZE" =~ ^[1-9][0-9]*$ && "$PP_SIZE" =~ ^[1-9][0-9]*$ ]] || usage
(( TP_SIZE*PP_SIZE == nodes*gpus )) || { echo 'TP x PP must equal total allocated GPUs' >&2; exit 2; }
[[ -n "${SLURM_ACCOUNT:-}" && "$SLURM_ACCOUNT" != YOUR_ACCOUNT ]] || { echo 'Set SLURM_ACCOUNT in configs/cluster.env' >&2; exit 2; }
mkdir -p "$COURSE_ROOT/out"
args=(--chdir="$COURSE_ROOT" --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" --nodes="$nodes" --ntasks="$((nodes*tasks))" --ntasks-per-node="$tasks" --gpus-per-node="$gpus" --cpus-per-task="$cpus" --mem-per-gpu=96G --time="${WALLTIME:-00:30:00}" --job-name="${framework}-${shape}-${mode}" --output=out/%x-%j.out --export=ALL)
[[ -z "${SLURM_RESERVATION:-}" ]] || args+=(--reservation="$SLURM_RESERVATION")
# Multi-node jobs use exclusive nodes; single GPU relies on Slurm GPU cgroups.
[[ "$nodes" == 1 ]] || args+=(--exclusive)
cd "$COURSE_ROOT"
exec sbatch "${args[@]}" "$COURSE_ROOT/$framework/run.slurm"
