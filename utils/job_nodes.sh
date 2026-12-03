#!/bin/bash
# Print allocated nodes for a running job owned by the current user.
set -euo pipefail
[[ $# == 1 && "$1" =~ ^[0-9]+$ ]] || { echo 'Usage: job_nodes.sh JOBID' >&2; exit 2; }
state=$(squeue -h -u "$USER" -j "$1" -o '%T')
[[ "$state" == RUNNING ]] || { echo "Job $1 not running or not owned by $USER" >&2; exit 1; }
nodes=$(squeue -h -u "$USER" -j "$1" -o '%N')
[[ -n "$nodes" ]] || exit 1
scontrol show hostnames "$nodes"
