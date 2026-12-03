#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../setup_env.sh"
# Run on a site-approved internet-enabled host with Hugging Face CLI installed.
# Authenticate with `hf auth login` after accepting model terms; never commit tokens.
mkdir -p "$MODEL_PATH"
args=(download meta-llama/Llama-3.2-1B-Instruct --local-dir "$MODEL_PATH")
[[ -z "${MODEL_REVISION:-}" ]] || args+=(--revision "$MODEL_REVISION")
exec hf "${args[@]}"
