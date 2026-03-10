from .region import Region, transform_region_points
from .integrate_functions import (
    heaviside,
    heaviside_smooth,
    heaviside_smooth_array,
    heaviside_cubic,
    dirac_delta,
    dirac_delta_cm,
    dirac_delta_cp,
    dirac_delta_cubic,
    dirac_delta_gaussian,
    smoothed_sign_function,
)
from .gmsh_helper import (
    element_volumes,
    element_centroids,
    volume_fraction,
    min_mesh_size,
    build_affine_mat,
    scale_mesh, 
    scale_mesh_to_unit, 
    unit_scales,
)
from .fdm import (
    finite_difference
)
from .gaussian_points import elem_gaussian_points
from .helper_functions import evaluate_ufl_expression
from .fast_linear_solver import solve_linear_problem
