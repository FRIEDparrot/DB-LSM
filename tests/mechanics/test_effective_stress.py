from dolfinx import mesh, fem
from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.mechanics import (
    effective_stress_u,
    effective_strain_e,
    effective_strain_energy
)

"""
Test file for the effective stress, effective strain energy
"""

mat, msh, V0, phi0  = initialize_cantilever_example_mid()

fixed_bc = fem.dirichletbc()
sigma_eff = effective_stress_u(
    u=phi0,
    mu=mat.mu,
    lmbda=mat.lmbda,
    fixed_bc=fixed_bc
)