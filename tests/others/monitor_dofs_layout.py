from mpi4py import MPI
from dolfinx import mesh, fem
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.rank

msh = mesh.create_unit_square(comm, 4, 4)
V = fem.functionspace(msh, ("Lagrange", 1))

imap = V.dofmap.index_map
bs   = V.dofmap.index_map_bs   # block size (1 for scalar, 3 for vector, etc.)

print(f"[Rank {rank}]")
print(f"  size_local  = {imap.size_local}")    # owned DOFs
print(f"  num_ghosts  = {imap.num_ghosts}")    # ghost DOFs
print(f"  size_global = {imap.size_global}")   # total across all ranks
print(f"  local_range = {imap.local_range}")   # global [start, end)
print(f"  block size  = {bs}")

# All local DOF → global DOF
all_local = np.arange(imap.size_local + imap.num_ghosts, dtype=np.int32)
all_global = imap.local_to_global(all_local)
print(f"  global indices seen here: {all_global}")