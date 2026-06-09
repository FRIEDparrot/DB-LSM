import numpy as np
from dolfinx import fem, mesh 
from dolfinx.fem.petsc import assemble_matrix
from slepc4py import SLEPc
from mpi4py import MPI
import ufl

from cellgen.utils import heaviside_smooth_array

msh = mesh.create_rectangle(comm=MPI.COMM_WORLD, points=((0.0, 0.0), (1.0, 1.0)), n=(100, 100)) 
V1 = fem.functionspace(msh, ("CG", 1))  # scalar function space for phi and eigenmodes
rho = fem.Function(V1)  # also give a density-field function
cords = V1.tabulate_dof_coordinates()


def solid(xx):
    connected_solid = True
    if connected_solid:
        return ((np.abs(xx[0] - 0.5) <= 0.2) & (np.abs(xx[1] - 0.7) < 0.1)) | ((np.abs(xx[0] - 0.5) <= 0.5) & (np.abs(xx[1] - 0.275) <= 0.075)) | (np.abs(xx[0] - 0.5) <= 0.05)
    else:
        return ((np.abs(xx[0] - 0.5) <= 0.2) & (np.abs(xx[1] - 0.7) < 0.1)) | ((np.abs(xx[0] - 0.5) <= 0.5) & (np.abs(xx[1] - 0.275) <= 0.075)) 

rho.x.array[:] = heaviside_smooth_array(solid(cords.T)-0.5, h=1e-6)
eps = fem.Constant(msh, 1e-8)
u = ufl.TrialFunction(V1)
v = ufl.TestFunction(V1)  # same with phi
penalty = 3.0

use_void = False

w = (1 - eps) * rho ** penalty + eps if not use_void else (1 - eps) * (1 - rho) ** penalty + eps
a = w * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
b = rho * u * v *  ufl.dx

a_form = fem.form(a)
b_form = fem.form(b)

K = assemble_matrix(a_form)
K.assemble()
M = assemble_matrix(b_form)
M.assemble()

N_EIGS = 6
E = SLEPc.EPS().create(msh.comm)
E.setOperators(K, M)
E.setProblemType(SLEPc.EPS.ProblemType.GHEP)
E.setDimensions(nev=N_EIGS, ncv=max(2 * N_EIGS, 20))
# Add these two:

# Shift-and-invert: essential for small eigenvalues + semi-definite M
# Internally solves (K - σM)^{-1} M  per Krylov step — uses KSP/MUMPS
st = E.getST()
st.setType(SLEPc.ST.Type.SINVERT)
st.setShift(1.0)           # set the shift as 1.0, corresponding to the article. 
E.setTarget(1e-3)          
E.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
E.solve()

# ── Extract eigenmodes ────────────────────────────────────────────────────────
nconv = E.getConverged()
print(f"Converged: {nconv} eigenpairs")

vr, _ = K.createVecs()
phi_mode = fem.Function(V1, name="eigenmode")

lambdas = []
for i in range(min(nconv, N_EIGS)):
    lam = E.getEigenpair(i, vr)          # returns complex lam; real for GHEP
    lambdas.append(lam.real)

    phi_mode.x.array[:] = vr.array       # vr.array_r on complex PETSc builds
    phi_mode.x.scatter_forward()

    print(f"  λ[{i}] = {lam.real:.8f}")
    # use phi_mode.x.array for sensitivity, or write to VTX/XDMF

print("λ =", lambdas)

# connected :  λ = [7.353229136697337e-12, 0.4196847255887368, 0.4361280929646504, 1.1326494163159457, 1.1541865974813996, 1.1614688613919537] 
# unconnected : λ = [6.558339304962857e-07, 6.9821926018676095e-12, 0.39903435092125317, 0.42159271013565813, 0.9694447321048446, 1.0603134823914497]