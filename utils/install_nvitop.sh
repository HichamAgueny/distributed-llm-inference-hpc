#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../setup_env.sh"
[[ $# == 1 ]] || { echo 'Usage: install_nvitop.sh JOBID'; exit 2; }
nodes=$(bash "$COURSE_ROOT/utils/job_nodes.sh" "$1"); node=${nodes%%$'\n'*}
venv=${NVITOP_ENV:-$COURSE_ROOT/utils/nvitop_env}
printf -v cmd 'bash -lc %q' "set -e; module load CrayEnv; module load cray-python/3.12.12; export PYTHONNOUSERSITE=1; python3 -m venv $(printf %q "$venv"); $(printf %q "$venv/bin/python") -m pip install nvitop"
ssh "$node" "$cmd"
