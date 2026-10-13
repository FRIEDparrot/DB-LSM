# Property-based unit-cell optimization

`property_optimization.py` owns two direct subclasses of `UnitCellOptimProblem`:

- BulkModulusOptimizationProblem(UnitCellOptimProblem): maximize bulk.
- ShearModulusOptimizationProblem(UnitCellOptimProblem): maximize shear.

Both use the inherited full-C_H sensitivity and solve pipeline and record only
their selected modulus. The combined target-matching objective remains private
to its owning 2D sweep script.
Bulk is sum(C_H[:d,:d])/d^2. Shear is the xy response in 2D or the average
xy/xz/yz shear diagonal in 3D. Gradients use the corresponding entries of
dC_H/drho. Both objectives share the same complete tensor evaluation.

`bulk_modulus(C_H)`, `shear_modulus(C_H)` and
`moduli_to_properties(K, G, dim=...)` belong to
`cellgen.mechanics.homogenized`; H-S bounds belong to
`cellgen.mechanics.hashin_shtrikman`.

UnitCellOptimProblem.solve() writes its initial physical density and every
updated density through XDMF/HDF5. OC volume_tolerance retains its historical
default 0.001; workflows can request tighter bisection accuracy.

The 3D comparison runner is works/inversehomo_dataset/optimize_3d.py in the parent
workspace. Reusable uncut solid-voxel picture groups belong to cellgen.plot.

`CellHomogenization(..., backend="warp", device="cuda:0")` selects Warp
finite-element assembly and solving. The default `backend="dolfinx"` retains
the UFL/PETSc path. Warp is an optional dependency (`warp-lang`); using the
default backend does not require it. Use `device="cpu"` explicitly to run
the same kernels on CPU. A requested CUDA device never silently falls back.

The reusable weak-form core is `cellgen.mechanics.warp_elasticity`.
`cellgen.homo.warp_adapter` validates DOLFINx geometry and maps its DG0 density
and nodal displacement ordering to the core's Cartesian indexing. The Warp
path integrates isotropic elasticity using eight Gauss points on the selected
device and assembles a 27-neighbour 3x3 block stencil. It does not convert a
PETSc matrix or CPU-assembled global matrix. CG uses a symmetric geometric
multigrid V-cycle on nested even grids, and block Jacobi otherwise. Each
corrector's true residual is recomputed and unconverged solves raise an error.

The currently supported Warp problem is a serial, complete, axis-aligned,
uniform Cartesian 3D hexahedral box with Q1 geometry and displacement, at
least two cells along every axis, isotropic material, and periodic elasticity.
Shifted boxes and unequal axis lengths/counts are supported. MPI meshes,
tetrahedra, 2D meshes, warped/missing cells and higher degrees are explicitly
rejected. Arbitrary UFL forms and general FEM boundary conditions continue to
use DOLFINx; this backend does not claim to compile arbitrary UFL.

Both backends preserve the engineering-strain Voigt order
`xx, yy, zz, xy, xz, yz`, the additive SIMP floor
`rho_min + (rho_max - rho_min) * rho**penalty`, complete `C_H[6,6]`, exact
`dC_H/drho[6,6,N_cells]` in original DG0 order, and optional DOLFINx corrector
fields anchored at the existing interior reference node. No archive format
or objective contraction changes.

For optimization, set `UnitCellOptimProblemConfig(homogenization_backend="warp",
homogenization_device="cuda:0", ...)`. Its `backend="oc"` or `"mma"` still
selects the density optimizer. `solver_rtol` and `solver_maxiter` control FEM
solves independently. The existing density filter and its exact adjoint,
physical-volume constraint, masks, and XDMF outputs are retained.

`homogenization.last_solver_stats` records device, per-corrector iterations
and true relative residuals, assembly/solve/total seconds, multigrid levels,
and stencil storage. First-use kernel compilation is separate from warm
evaluation timings. The double-precision stencil occupies approximately
486 MiB at 64^3 cells; multigrid and vectors add linear storage. Public
sensitivities themselves require 72 MiB at that resolution.
