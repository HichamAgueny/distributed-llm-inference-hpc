#!/bin/bash
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/../setup_env.sh"
[[ $# == 1 ]] || { echo 'Usage: nvitop_multinode.sh JOBID'; exit 2; }
command -v tmux >/dev/null || { echo 'tmux not available; use monitor_gpu.sh'; exit 1; }
nodes=$(bash "$COURSE_ROOT/utils/job_nodes.sh" "$1"); mapfile -t hosts <<< "$nodes"
venv=${NVITOP_ENV:-$COURSE_ROOT/utils/nvitop_env}
[[ -x "$venv/bin/nvitop" ]] || { echo 'Install nvitop first with utils/install_nvitop.sh JOBID'; exit 1; }
session=nvitop-$1
if ! tmux has-session -t "=$session" 2>/dev/null; then
    # A command string is passed to tmux, with safe shell quoting.
    printf -v remote 'bash -lc %q' "module load CrayEnv; module load cray-python/3.12.12; export PYTHONNOUSERSITE=1 NVITOP_MONITOR_MODE=compact,readonly; exec $(printf %q "$venv/bin/nvitop") -m compact"
    for i in "${!hosts[@]}"; do
        printf -v cmd '%q ' ssh -t -o ConnectTimeout=10 "${hosts[i]}" "$remote"
        if (( i == 0 )); then
            pane=$(tmux new-session -d -P -F '#{pane_id}' -s "$session" -n GPUs -x 160 -y 60 "$cmd")
        else
            pane=$(tmux split-window -v -P -F '#{pane_id}' -t "$session:GPUs" "$cmd")
            tmux select-layout -t "$session:GPUs" even-vertical
        fi
        tmux select-pane -t "$pane" -T "${hosts[i]}"
    done
    tmux set-option -w -t "$session:GPUs" pane-border-status top
    tmux set-option -w -t "$session:GPUs" pane-border-format ' #{pane_title} '
fi
if [[ -n "${TMUX:-}" ]]; then exec tmux switch-client -t "=$session"; else exec tmux attach -t "=$session"; fi
