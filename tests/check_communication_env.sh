#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../setup_env.sh"
source "$COURSE_ROOT/systems/olivia/modules.sh"
source "$COURSE_ROOT/systems/olivia/paths.sh"
module list
srun --mpi=list
for p in "$HOST_NCCL_PATH" "$HOST_AWS_OFI_NCCL_PATH" "$HOST_LIBFABRIC_LIB_PATH"; do test -d "$p"; printf '%s\n' "$p"; done
if command -v fi_info >/dev/null; then fi_info -p cxi || true; fi
