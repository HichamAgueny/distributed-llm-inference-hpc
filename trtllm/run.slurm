#!/bin/bash
#SBATCH --job-name=trtllm-mps-2nodes
#SBATCH --partition=accel
#SBATCH --time=01:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --mem-per-gpu=96G
#SBATCH --output=out/%x-%j.out

set -eo pipefail
umask 077
set +x
ulimit -c 0

# ============================================================
# 1. Load host communication environment
# ============================================================
export COURSE_ROOT="${SLURM_SUBMIT_DIR}"
source "${COURSE_ROOT}/setup_env.sh"
source "${COURSE_ROOT}/systems/olivia/modules.sh"
module list

# ============================================================
# 2. Paths
# ============================================================
export WORKDIR="${SLURM_SUBMIT_DIR}"
export IMAGE="${TRTLLM_IMAGE}"
export MODEL="${MODEL_PATH}"

# ============================================================
# 3. Host communication libraries
# ============================================================
source "${COURSE_ROOT}/systems/olivia/paths.sh"

# ============================================================
# 4. Parallelism
# ============================================================
export GPUS_PER_NODE="${SLURM_GPUS_ON_NODE:?Missing GPU allocation}"
export TP_SIZE="${TP_SIZE:-$((SLURM_JOB_NUM_NODES * GPUS_PER_NODE))}"
export PP_SIZE="${PP_SIZE:-1}"
export WORLD_SIZE=$((TP_SIZE * PP_SIZE))
ALLOCATED_GPUS=$((SLURM_JOB_NUM_NODES * GPUS_PER_NODE))

if [[ "${WORLD_SIZE}" -ne "${ALLOCATED_GPUS}" || "${WORLD_SIZE}" -ne "${SLURM_NTASKS}" ]]; then
    echo "ERROR: Expected TP x PP = total GPUs = Slurm tasks."
    exit 1
fi

# ============================================================
# 5. TensorRT-LLM server configuration
# ============================================================
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
export KV_CACHE_FRACTION="${KV_CACHE_FRACTION:-0.8}"
export SERVER_HOST="127.0.0.1"
export SERVER_PORT="${SERVER_PORT:-8000}"
export RUN_MODE="${RUN_MODE:-serve}"

case "${RUN_MODE}" in
    serve|nccl-test) ;;
    *) echo "ERROR: Invalid RUN_MODE=${RUN_MODE}"; exit 1 ;;
esac

# ============================================================
# 6. Validate paths
# ============================================================
if [[ ! -f "${IMAGE}" || ! -d "${MODEL}" ]]; then
    echo "ERROR: Container or model not found: ${IMAGE} / ${MODEL}"
    exit 1
fi

for path in \
    "${HOST_NCCL_PATH}" \
    "${HOST_AWS_OFI_NCCL_PATH}" \
    "${HOST_LIBFABRIC_LIB_PATH}" \
    "${HOST_LIBFABRIC_INCLUDE_PATH}" \
    "${HOST_CXI_LIB_PATH}"
do
    if [[ ! -d "${path}" ]]; then
        echo "ERROR: Directory not found: ${path}"
        exit 1
    fi
done

# ============================================================
# 7. NCCL and Slingshot configuration (unchanged)
# ============================================================
source "${COURSE_ROOT}/systems/olivia/nccl_env.sh"

# ============================================================
# 8. Private shared job directory
# ============================================================
RUN_BASE="${HOME}/.trtllm-jobs"
mkdir -p "${RUN_BASE}"
chmod 700 "${RUN_BASE}"
export RUN_DIR
RUN_DIR=$(mktemp -d "${RUN_BASE}/${SLURM_JOB_ID}.XXXXXX")
chmod 700 "${RUN_DIR}"
echo "Private job directory: ${RUN_DIR}"

# ============================================================
# 9. Selective exposure of host CXI libraries
# ============================================================
# Stage only the SONAMEs needed by the communication stack.
# The source files remain read-only and are not copied or modified.
mkdir -m 700 "${RUN_DIR}/cxi-libs"
for soname in libcxi.so.1 libjson-c.so.5 libxpmem.so.0 libnl-3.so.200; do
    if [[ ! -r "${HOST_CXI_LIB_PATH}/${soname}" ]]; then
        echo "ERROR: Required host library missing: ${HOST_CXI_LIB_PATH}/${soname}"
        echo "Locate it with ldconfig -p or inspect the host OFI plugin with ldd."
        exit 1
    fi
    # Bind the resolved file separately at the SONAME (see wrapper).
    # This also works for absolute symlinks on the host.
    : > "${RUN_DIR}/cxi-libs/${soname}"
    echo "Host dependency: ${soname} -> $(readlink -f "${HOST_CXI_LIB_PATH}/${soname}")"
done

# ============================================================
# 10. Job information
# ============================================================
echo "=================================================="
echo "TensorRT-LLM multi-node serving with NVIDIA MPS"
echo "=================================================="
echo "Job ID:          ${SLURM_JOB_ID}"
echo "Nodes:           ${SLURM_JOB_NUM_NODES}"
echo "GPUs per node:   ${GPUS_PER_NODE}"
echo "Total GPUs:      ${ALLOCATED_GPUS}"
echo "MPI ranks:       ${WORLD_SIZE}"
echo "CPUs per rank:   ${SLURM_CPUS_PER_TASK}"
echo "TP size:         ${TP_SIZE}"
echo "PP size:         ${PP_SIZE}"
echo "Run mode:        ${RUN_MODE}"
echo "NCCL network:    ${NCCL_NET}"
echo "FI_PROVIDER:     ${FI_PROVIDER}"
echo "Container:       ${IMAGE}"
echo "Model:           ${MODEL}"
echo "Allocated nodes:"
scontrol show hostnames "${SLURM_JOB_NODELIST}"
export HEAD_NODE
HEAD_NODE=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | sed -n '1p')
echo "API server node: ${HEAD_NODE}"
echo "API address:     ${SERVER_HOST}:${SERVER_PORT}"
echo "=================================================="

# ============================================================
# 11. MPI plugin selection
# ============================================================
# Olivia reported pmix_v5 only; pmix selects the default plugin.
# Retain the original selection logic and allow MPI_TYPE override.
if [[ -z "${MPI_TYPE:-}" ]]; then
    MPI_PLUGINS=$(srun --mpi=list 2>&1)
    echo "${MPI_PLUGINS}"
    if grep -qw pmix_v3 <<< "${MPI_PLUGINS}"; then
        MPI_TYPE=pmix_v3
    else
        MPI_TYPE=pmix
    fi
fi
export MPI_TYPE
echo "Selected Slurm MPI plugin: ${MPI_TYPE}"

# ============================================================
# 12. MPI preflight test
# ============================================================
cp "${COURSE_ROOT}/tests/mpi_check.py" "${RUN_DIR}/mpi_check.py"

# ============================================================
# 13. Optional NCCL test
# ============================================================
cp "${COURSE_ROOT}/tests/nccl_check.py" "${RUN_DIR}/nccl_check.py"

# ============================================================
# 14. Container-side wrapper
# FIX: shebang is the first line (no blank line before it).
# ============================================================
cat > "${RUN_DIR}/inside_container.sh" <<'BASH'
#!/bin/bash
set -eo pipefail
umask 077
ulimit -c 0

MODE="$1"
RANK="${SLURM_PROCID}"
LOCAL_RANK="${SLURM_LOCALID}"
NODE_ID="${SLURM_NODEID}"

# Communication libraries
export LD_LIBRARY_PATH="/opt/nccl/lib:/opt/aws-ofi-nccl/lib:/opt/libfabric/lib:${RUN_DIR}/cxi-libs${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if [[ -f /opt/aws-ofi-nccl/lib/libnccl-net.so ]]; then
    export NCCL_NET_PLUGIN="/opt/aws-ofi-nccl/lib/libnccl-net.so"
elif [[ -f /opt/aws-ofi-nccl/lib/libnccl-net-ofi.so ]]; then
    export NCCL_NET_PLUGIN="/opt/aws-ofi-nccl/lib/libnccl-net-ofi.so"
else
    echo "ERROR: AWS OFI NCCL plugin not found."
    exit 1
fi

if [[ -d /opt/libfabric/lib/libfabric ]]; then
    export FI_PROVIDER_PATH=/opt/libfabric/lib/libfabric
fi

# Open MPI: MPI process coordination; NCCL handles GPU collectives.
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,vader,tcp
export OMPI_MCA_osc="^ucx"
export OMPI_MCA_coll_hcoll_enable=0
export OMPI_MCA_coll_ucc_enable=0

# Do not disable PMIx integration for direct srun launch.
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_MAX_THREADS="${SLURM_CPUS_PER_TASK}"

# MPI-only preflight
if [[ "${MODE}" == "mpi-check" ]]; then
    exec python3 "${RUN_DIR}/mpi_check.py"
fi

# Verify communication libraries on each node.
if [[ "${LOCAL_RANK}" -eq 0 ]]; then
    echo "=== Communication libraries: $(hostname) ==="
    deps=$(ldd "${NCCL_NET_PLUGIN}" 2>&1)
    printf '%s\n' "${deps}"
    if grep -q 'not found' <<< "${deps}"; then
        echo "ERROR: Unresolved AWS OFI plugin dependencies."
        exit 1
    fi
    # Show the actual libfabric selected by the loader (RPATH may take precedence).
    grep 'libfabric.so' <<< "${deps}" || true
    python3 - <<'PYTHON'
import ctypes
nccl = ctypes.CDLL("/opt/nccl/lib/libnccl.so.2")
version = ctypes.c_int()
rc = nccl.ncclGetVersion(ctypes.byref(version))
assert rc == 0
print("Host NCCL version code:", version.value, flush=True)
assert version.value == 23004, f"Expected NCCL 2.30.4, got {version.value}"
import os
ctypes.CDLL("libfabric.so.1", mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(os.environ["NCCL_NET_PLUGIN"])
print("libfabric and AWS OFI NCCL plugin loaded successfully", flush=True)
PYTHON
fi

# Node-local MPS configuration
READY_FILE="${RUN_DIR}/node-${NODE_ID}.mps-ready"
MPS_ROOT=""
MPS_STARTED=0

cleanup()
{
    local rc=$?
    if [[ "${LOCAL_RANK}" -eq 0 && -n "${MPS_ROOT}" ]]; then
        echo "[$(hostname)] Cleaning up MPS"
        if [[ "${MPS_STARTED}" -eq 1 ]]; then
            if printf 'quit\n' | timeout 30s nvidia-cuda-mps-control; then
                MPS_STARTED=0
            else
                echo "WARNING: MPS shutdown not confirmed."
            fi
        fi
        cp -a "${MPS_ROOT}/log" "${RUN_DIR}/mps-logs-node-${NODE_ID}" 2>/dev/null || true
        if [[ "${MPS_STARTED}" -eq 0 ]]; then
            rm -rf -- "${MPS_ROOT}"
            rm -f -- "${READY_FILE}"
        fi
    fi
    return "${rc}"
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Start exactly one MPS service per node.
if [[ "${LOCAL_RANK}" -eq 0 ]]; then
    command -v nvidia-cuda-mps-control
    command -v nvidia-cuda-mps-server
    MPS_ROOT=$(mktemp -d "/tmp/trtllm-mps.${SLURM_JOB_ID}.XXXXXX")
    chmod 700 "${MPS_ROOT}"
    export CUDA_MPS_PIPE_DIRECTORY="${MPS_ROOT}/pipe"
    export CUDA_MPS_LOG_DIRECTORY="${MPS_ROOT}/log"
    mkdir -m 700 "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"

    echo "[$(hostname)] Starting NVIDIA MPS"
    echo "[$(hostname)] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    echo "[$(hostname)] MPS pipe directory: ${CUDA_MPS_PIPE_DIRECTORY}"
    nvidia-cuda-mps-control -d
    MPS_STARTED=1
    printf 'get_server_list\n' | nvidia-cuda-mps-control

    # Publish the node-local directory to the other local ranks.
    printf '%s\n' "${MPS_ROOT}" > "${READY_FILE}.tmp"
    mv "${READY_FILE}.tmp" "${READY_FILE}"
else
    for ((i=0; i<120; i++)); do
        [[ -s "${READY_FILE}" ]] && break
        sleep 1
    done
    if [[ ! -s "${READY_FILE}" ]]; then
        echo "Rank ${RANK}: MPS startup timed out."
        exit 1
    fi
    MPS_ROOT=$(cat "${READY_FILE}")
    export CUDA_MPS_PIPE_DIRECTORY="${MPS_ROOT}/pipe"
    export CUDA_MPS_LOG_DIRECTORY="${MPS_ROOT}/log"
fi

# MPS remaps visible devices. Assumes Slurm device cgroup isolation
# and all allocated local GPUs visible to the MPS daemon.
unset CUDA_VISIBLE_DEVICES

# MPS clients must see exactly the allocated devices.
python3 -c 'import os, torch; n=torch.cuda.device_count(); assert n==int(os.environ["GPUS_PER_NODE"]), f"GPU visibility mismatch: {n}"'

echo "Rank ${RANK}: host=$(hostname) local_rank=${LOCAL_RANK}"
echo "Rank ${RANK}: MPS pipe=${CUDA_MPS_PIPE_DIRECTORY}"

rc=0
if [[ "${MODE}" == "nccl-test" ]]; then
    python3 "${RUN_DIR}/nccl_check.py" || rc=$?
else
    trtllm-llmapi-launch \
        trtllm-serve "${MODEL}" \
        --backend pytorch \
        --tp_size "${TP_SIZE}" \
        --pp_size "${PP_SIZE}" \
        --max_seq_len "${MAX_SEQ_LEN}" \
        --max_batch_size "${MAX_BATCH_SIZE}" \
        --kv_cache_free_gpu_memory_fraction "${KV_CACHE_FRACTION}" \
        --host "${SERVER_HOST}" \
        --port "${SERVER_PORT}" || rc=$?
fi

# Wait for local ranks before stopping MPS.
touch "${RUN_DIR}/node-${NODE_ID}-rank-${LOCAL_RANK}.done"
if [[ "${LOCAL_RANK}" -eq 0 ]]; then
    for ((i=0; i<60; i++)); do
        completed=0
        for ((r=0; r<GPUS_PER_NODE; r++)); do
            if [[ -f "${RUN_DIR}/node-${NODE_ID}-rank-${r}.done" ]]; then
                completed=$((completed + 1))
            fi
        done
        if [[ "${completed}" -eq "${GPUS_PER_NODE}" ]]; then
            break
        fi
        sleep 1
    done
fi
exit "${rc}"
BASH
chmod 700 "${RUN_DIR}/inside_container.sh"

# ============================================================
# 15. Host-side Apptainer wrapper
# FIX: shebang is the first line (no blank line before it).
# ============================================================
cat > "${RUN_DIR}/launch_container.sh" <<'BASH'
#!/bin/bash
set -eo pipefail
umask 077
MODE="$1"

# Preserve step-specific variables across Apptainer --cleanenv.
while IFS= read -r var; do
    case "${var}" in
        SLURM_*|PMIX_*|PMI_*|SLINGSHOT_*|FI_*|CXI_*|NCCL_*|CRAY_*|HSA_*|CUDA_VISIBLE_DEVICES)
            export "APPTAINERENV_${var}=${!var}"
            ;;
    esac
done < <(compgen -e)

for var in WORKDIR MODEL RUN_DIR GPUS_PER_NODE WORLD_SIZE TP_SIZE PP_SIZE \
    MAX_SEQ_LEN MAX_BATCH_SIZE KV_CACHE_FRACTION SERVER_HOST SERVER_PORT
do
    export "APPTAINERENV_${var}=${!var}"
done
export APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_PYTHONUNBUFFERED=1

# Optional PMIx compatibility overrides (only when supplied).
if [[ -n "${PMIX_GDS:-}" ]]; then
    export APPTAINERENV_PMIX_MCA_gds="${PMIX_GDS}"
fi
if [[ -n "${PMIX_PSEC:-}" ]]; then
    export APPTAINERENV_PMIX_MCA_psec="${PMIX_PSEC}"
fi

BINDS=(
    --bind "${WORKDIR}:${WORKDIR}"
    --bind "${RUN_DIR}:${RUN_DIR}"
    --bind "${MODEL}:${MODEL}:ro"
    --bind /cluster/software:/cluster/software:ro
    --bind "${HOST_NCCL_PATH}:/opt/nccl:ro"
    --bind "${HOST_AWS_OFI_NCCL_PATH}:/opt/aws-ofi-nccl/lib:ro"
    --bind "${HOST_LIBFABRIC_LIB_PATH}:/opt/libfabric/lib:ro"
    --bind "${HOST_LIBFABRIC_INCLUDE_PATH}:/opt/libfabric/include:ro"
    --bind "${HOST_LIBFABRIC_LIB_PATH}:${HOST_LIBFABRIC_LIB_PATH}:ro"
)
# Resolve paths on each allocated compute node, not on the login node.
for soname in libcxi.so.1 libjson-c.so.5 libxpmem.so.0 libnl-3.so.200; do
    src=$(readlink -f "${HOST_CXI_LIB_PATH}/${soname}")
    if [[ ! -f "${src}" || ! -r "${src}" ]]; then
        echo "ERROR: $(hostname): missing host dependency ${soname}"
        exit 1
    fi
    BINDS+=(--bind "${src}:${RUN_DIR}/cxi-libs/${soname}:ro")
done
if [[ -n "${PMIX_SERVER_TMPDIR:-}" && -d "${PMIX_SERVER_TMPDIR}" ]]; then
    BINDS+=(--bind "${PMIX_SERVER_TMPDIR}:${PMIX_SERVER_TMPDIR}")
fi
if [[ -d /run/munge ]]; then
    BINDS+=(--bind /run/munge:/run/munge)
fi
: "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES not set}"

exec apptainer exec \
    --cleanenv \
    --nv \
    "${BINDS[@]}" \
    --pwd "${WORKDIR}" \
    "${IMAGE}" \
    /bin/bash "${RUN_DIR}/inside_container.sh" "${MODE}"
BASH
chmod 700 "${RUN_DIR}/launch_container.sh"

# ============================================================
# 16. Slurm distributed launch configuration
# ============================================================
SRUN_ARGS=(
    --nodes="${SLURM_JOB_NUM_NODES}"
    --ntasks="${WORLD_SIZE}"
    --ntasks-per-node="${GPUS_PER_NODE}"
    --cpus-per-task="${SLURM_CPUS_PER_TASK}"
    --gpus-per-node="${GPUS_PER_NODE}"
    --gpu-bind=none
    --distribution=block:block
    --cpu-bind=cores
    --mpi="${MPI_TYPE}"
    --kill-on-bad-exit=1
    --export=ALL
    --label
)

# ============================================================
# 17. Validate wrapper syntax and run MPI preflight
# FIX: execute /bin/bash explicitly in srun.
# ============================================================
echo "=================================================="
echo "Validating generated Bash wrappers"
echo "=================================================="
bash -n "${RUN_DIR}/launch_container.sh"
bash -n "${RUN_DIR}/inside_container.sh"
echo "Generated Bash wrapper syntax: OK"

echo "=================================================="
echo "Running MPI preflight across allocated nodes"
echo "=================================================="
if ! srun \
    "${SRUN_ARGS[@]}" \
    --time=00:03:00 \
    /bin/bash "${RUN_DIR}/launch_container.sh" mpi-check
then
    echo "ERROR: Distributed MPI preflight failed."
    echo "TensorRT-LLM has not been started."
    echo "Inspect wrapper, Apptainer and MPI/PMIx errors above."
    echo "Diagnostic directory: ${RUN_DIR}"
    exit 1
fi

# ============================================================
# 18. Launch workload
# FIX: execute /bin/bash explicitly in srun.
# ============================================================
echo "=================================================="
echo "Starting workload: ${RUN_MODE}"
echo "=================================================="
srun \
    "${SRUN_ARGS[@]}" \
    /bin/bash "${RUN_DIR}/launch_container.sh" "${RUN_MODE}"

echo "Workload completed successfully."
echo "Diagnostic directory: ${RUN_DIR}"
