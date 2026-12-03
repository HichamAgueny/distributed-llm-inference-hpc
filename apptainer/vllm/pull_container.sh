#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../../setup_env.sh"
# Alternative only: custom course SIF is preferred. Do not overwrite it.
image=${1:-$COURSE_ROOT/apptainer/vllm/vllm-0.12.0-aarch64.sif}
exec apptainer pull "$image" docker://vllm/vllm-openai:v0.12.0-aarch64
