#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../setup_env.sh"
[[ $# == 1 ]] || { echo 'Usage: connect_server.sh JOBID'; exit 2; }
nodes=$(bash "$COURSE_ROOT/utils/job_nodes.sh" "$1")
node=${nodes%%$'\n'*}
printf -v cmd '%q ' env "BASE_URL=http://127.0.0.1:$SERVER_PORT/v1" bash "$COURSE_ROOT/utils/chat.sh"
exec ssh -t -o ConnectTimeout=10 "$node" "$cmd"
