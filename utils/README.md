# Utilities

From the repository root: `./utils/connect_server.sh JOBID` discovers the model and launches interactive chat over SSH; `/clear` resets the conversation. Use only synthetic prompts on shared nodes. `./utils/monitor_gpu.sh JOBID` displays each allocated node's GPU metrics sequentially. It reports visible GPUs, not necessarily only the job's GPUs on a shared node. `./utils/install_nvitop.sh JOBID` creates a shared Cray Python venv if needed; do this before class or configure an existing `NVITOP_ENV`. `./utils/nvitop_multinode.sh JOBID` uses one tmux pane per node; Ctrl+B then D detaches, `tmux kill-session -t nvitop-JOBID` stops monitoring. Requires site-approved SSH and tmux; fallback is nvidia-smi monitor.

`check_gpu_topology.sh` runs on a compute node and `download_model.sh` on an approved internet-enabled host. `job_nodes.sh` is shared by SSH tools and validates the running job belongs to you.
