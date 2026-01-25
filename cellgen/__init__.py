from .material import MaterialProperty
from .mechanics import (
    strain, 
    stress_u,
    strain_energy_density,
    strain_energy,
    deviatoric_stress,
    mises_stress,
    mises_strain,
    effective_stress,
)
from .utils.integrate_functions import (
    heaviside,
    heaviside_cubic,
    dirac_delta,
    dirac_delta_gaussian,
    dirac_delta_cubic,
    dirac_delta_cp,
    dirac_delta_cm,
)
from .utils.region import Region
