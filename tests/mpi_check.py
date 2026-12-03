from mpi4py import MPI
import socket
import os
from collections import Counter

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
hostname = socket.gethostname()
expected = int(os.environ["WORLD_SIZE"])
slurm_rank = int(os.environ["SLURM_PROCID"])

assert size == expected, f"Expected MPI world size {expected}, got {size}"
assert rank == slurm_rank, f"MPI rank {rank} differs from Slurm rank {slurm_rank}"

hosts = comm.allgather(hostname)
print(f"MPI rank {rank}/{size} host={hostname} "
      f"local_rank={os.environ['SLURM_LOCALID']} MPI initialization SUCCESS", flush=True)

if rank == 0:
    placement = Counter(hosts)
    print("MPI rank distribution:", dict(placement), flush=True)
    print("MPI library:", MPI.Get_library_version(), flush=True)
    assert len(placement) == int(os.environ["SLURM_JOB_NUM_NODES"])
    assert all(n == int(os.environ["GPUS_PER_NODE"]) for n in placement.values())
    print("MPI PREFLIGHT PASSED", flush=True)

comm.Barrier()
