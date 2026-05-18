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
    sigmoid,
)
from .msc import (
    element_volumes,
    element_centroids,
    volume_fraction_phi,
    min_mesh_size,
    build_affine_mat,
    scale_mesh,
    scale_mesh_to_unit,
    unit_scales,
    elem_gaussian_points,
    evaluate_ufl_expression,
    nodal_volumes,
    is_cg1_space,
    is_dg0_space,
    node_mask_from_elem_mask,
)
from .fdm import (
    finite_difference
)
from .fast_linear_solver import solve_linear_problem, LinearSolver
from .hilbertian_calculus import (
    Hilbertian_product,
    Hilbertian_norm,
)
from .l2_projection import solve_l2_projection, CachedL2Projector