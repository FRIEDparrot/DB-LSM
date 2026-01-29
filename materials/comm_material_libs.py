from .base import MaterialProperty

StructuralSteel = MaterialProperty(
    name="Structural Steel",
    rho=7850,  # kg/m^3
    E=210e9,  # Pa
    nu=0.3,
)