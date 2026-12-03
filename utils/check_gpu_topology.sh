#!/bin/bash
set -euo pipefail
hostname
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi --query-gpu=index,uuid,compute_mode,memory.total --format=csv
if command -v lscpu >/dev/null; then lscpu; fi
