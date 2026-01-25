from dolfinx import mesh 

unit_scales = {
    'm': 1.0,
    'mm': 1e-3,
    'cm': 1e-2,
    'um': 1e-6,
    'μm': 1e-6,
    'nm': 1e-9,
}

def scale_mesh(msh:mesh.Mesh , factor: float=1.0):
    if factor == 1.0:
        return msh
    msh.geometry.x[:] *= factor
    return msh


def scale_mesh_to_unit(msh:mesh.Mesh, unit: str):
    if unit not in unit_scales:
        raise ValueError(f"Unknown unit '{unit}'. Supported units are: {list(unit_scales.keys())}")
    factor = unit_scales[unit]
    return scale_mesh(msh, factor)