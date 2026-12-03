#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
exec bash "$root/submit.sh" trtllm "${1:-8gpu}" nccl-test
