# CUDA Multi-Process Service (MPS)

Olivia's GPUs may use exclusive-process compute mode. In the tested TensorRT-LLM process organization, multiple local processes need CUDA contexts on the same device; MPS enables their access through a server. MPS is not a universal requirement for inference, and it does not by itself distribute model weights.

The launcher starts one MPS service per node using private job directories, shares its pipe path among local ranks, and attempts to stop only that service during cleanup. Inspect log lines containing `MPS pipe directory`. In the matching compute node, using the exact job-owned path:

```bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/<job-specific-directory>/pipe
printf 'get_server_list\n' | nvidia-cuda-mps-control
# Substitute the returned job-owned PID:
printf 'get_client_list <PID>\n' | nvidia-cuda-mps-control
```

MPS can aggregate attribution in NVML monitoring. Client presence does not prove computation. Confirm visibility by UUID and check GPU isolation before launching. Never use global `quit`, kill another user's processes or change GPU compute mode on a shared cluster.
