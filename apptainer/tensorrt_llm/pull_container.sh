#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../../setup_env.sh"
mkdir -p "$(dirname "$TRTLLM_IMAGE")"
exec apptainer pull "$TRTLLM_IMAGE" docker://nvcr.io/nvidia/tensorrt-llm/release:1.2.0rc4
