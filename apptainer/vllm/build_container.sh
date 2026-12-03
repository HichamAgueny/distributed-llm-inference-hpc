#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../../setup_env.sh"
# Supply your actual tested custom definition. This repository does not contain it.
[[ $# == 1 && -f "$1" ]] || { echo 'Usage: build_container.sh /path/to/custom-vllm.def'; exit 2; }
exec apptainer build --fakeroot "$VLLM_IMAGE" "$1"
