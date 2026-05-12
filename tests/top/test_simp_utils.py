from cellgen.benchmarks import initialize_cantilever_example_mid
from cellgen.metrics import gsr, mnd
from cellgen.top import level_set_to_density
from time import time
from dolfinx import fem

def test_mnd_gsr():
    mat, msh, V1, V2, phi0, bcs, ds_load = initialize_cantilever_example_mid()
    start_time = time()
    V_rho = fem.functionspace(msh, ("DG", 0))
    rho0, _, _ = level_set_to_density(phi0, V_rho=V_rho, vol_frac=0.3)
    convert_time = time() - start_time
    print(f"Time for converting level-set to density: {convert_time:.4f} seconds")

    start_time = time()
    mnd_rho = mnd(rho0)
    mnd_time = time() - start_time
    print(f"Time for MND conversion: {mnd_time:.4f} seconds, mnd :{mnd_rho}")

    start_time = time()
    gsr_rho = gsr(rho0)
    gsr_time = time() - start_time
    print(f"Time for GSR conversion: {gsr_time:.4f} seconds, gsr :{gsr_rho}")


if __name__ == "__main__":
    test_mnd_gsr()
