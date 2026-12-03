from mpi4py import MPI
import torch
import torch.distributed as dist
import os
import socket
from datetime import timedelta

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
world_size = comm.Get_size()
local_rank = int(os.environ["SLURM_LOCALID"])

assert torch.cuda.device_count() == int(os.environ["GPUS_PER_NODE"])

torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")
print(f"Rank={rank} local_rank={local_rank} host={socket.gethostname()} "
      f"GPU={torch.cuda.get_device_name(local_rank)} NCCL={torch.cuda.nccl.version()}", flush=True)

store_path = os.path.join(os.environ["RUN_DIR"], "nccl.store")
dist.init_process_group(
    backend="nccl",
    init_method=f"file://{store_path}",
    rank=rank,
    world_size=world_size,
    timeout=timedelta(seconds=120),
)

x = torch.full((1024 * 1024,), rank + 1, device=device, dtype=torch.float32)
expected = world_size * (world_size + 1) // 2
dist.all_reduce(x, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()
assert torch.all(x == expected).item(), f"Rank {rank}: incorrect NCCL result"
print(f"Rank {rank}: NCCL all_reduce SUCCESS result={x[0].item()} expected={expected}", flush=True)
dist.destroy_process_group()
comm.Barrier()
if rank == 0:
    print(f"ALL {world_size} NCCL RANKS PASSED", flush=True)
