from .materials import MaterialProperty
from .mechanics import (
    strain,
    stress_u,
    strain_energy_density,
    strain_energy,
    deviatoric_stress,
    mises_stress,
    mises_strain,
    effective_stress_u,
    effective_stress_e,
    effective_strain_energy
)
from .drivers import (
    DensityLSMDriverConfig,
    DensityLSMDriver
)
try:
    from .homo import (
        CellHomogenization,
        HomogenizationVisualizer,
    )
except:
    print("dolfinx_mpc is unavailable, cell connection benchmark would be unaccessable")

from .sdf import (
    blend_sdf,
    normalize_levelset,
    reinitialize_level_set,
)
from .problems import (
    DensityLSMOptimProblem, DensityLSMProblemConfig, DensityLSMBestResult,
    LevelSetOptimProblem, LevelSetProblemConfig,
    ODELSMProblem, ODELSMProblemConfig, ODELSMResult,
    SIMPOptimProblem, SIMPOptimProblemConfig
)
from .filters import (
    HelmholtzFilter,
    DistanceBasedFilter,
    ProjectionFilter,
)
from .utils import (
    solve_linear_problem,
    LinearSolver,
    heaviside,
    heaviside_cubic,
    dirac_delta,
    dirac_delta_gaussian,
    dirac_delta_cubic,
    dirac_delta_cp,
    dirac_delta_cm,
    # region
    Region,
    transform_region_points,
)




"""
Density-Bridged LevelSet Method(DB-LSM) 
Copyright @2026
Author: FriedParrot 
https://orcid.org/0009-0008-2937-2509

For my dear kindred, teachers, and my best friend wreg.

This project is licensed under GNU Affero General Public License (AGPL) version 3.0
"""
