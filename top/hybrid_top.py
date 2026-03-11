
from nullspace_optimizer import nlspace_solve
from cellgen.top.lsm_density import level_set_to_density, density_to_level_set

"""
Topology Optimization Using a density-based optimization step,
    But use heuristic method, which combines both level-set method and
    SIMP based method to make the iteration steps,

We use the research though similar to the topCut implement
    see https://doi.org/10.1007/s00158-020-02527-1 
"""

