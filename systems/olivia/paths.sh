# Source after modules.sh. Override only with compatible site libraries.
export HOST_NCCL_PATH="${HOST_NCCL_PATH:-${EBROOTNCCL:-${NCCL_HOME:-/cluster/software/NRIS/neoverse_v2/software/NCCL/2.30.4-GCCcore-14.3.0-CUDA-13.0.0}}}"
export HOST_AWS_OFI_NCCL_PATH="${HOST_AWS_OFI_NCCL_PATH:-${EBROOTAWSMINOFIMINNCCL:-/cluster/software/NRIS/neoverse_v2/software/aws-ofi-nccl/1.19.1-GCCcore-14.3.0-CUDA-13.0.0}/lib}"
export HOST_LIBFABRIC_ROOT="${HOST_LIBFABRIC_ROOT:-${EBROOTLIBFABRIC:-/cluster/software/NRIS/neoverse_v2/software/libfabric/2.3.1-GCCcore-14.3.0-CUDA-13.0.0}}"
export HOST_LIBFABRIC_LIB_PATH="${HOST_LIBFABRIC_LIB_PATH:-${HOST_LIBFABRIC_ROOT}/lib64}"
export HOST_LIBFABRIC_INCLUDE_PATH="${HOST_LIBFABRIC_INCLUDE_PATH:-${HOST_LIBFABRIC_ROOT}/include}"
export HOST_CXI_LIB_PATH="${HOST_CXI_LIB_PATH:-/usr/lib64}"
