# Property-based unit-cell optimization

`property_optimization.py` owns two direct subclasses of `UnitCellOptimProblem`:

- BulkModulusOptimizationProblem(UnitCellOptimProblem): maximize bulk.
- ShearModulusOptimizationProblem(UnitCellOptimProblem): maximize shear.

Both use the inherited full-C_H sensitivity and solve pipeline and record only
their selected modulus. The combined target-matching objective remains private
to its owning 2D sweep script.
Bulk is sum(C_H[:d,:d])/d^2. Shear is the xy response in 2D or the average
xy/xz/yz shear diagonal in 3D. Gradients use the corresponding entries of
dC_H/drho. No separate bulk evaluator or alternate elasticity backend exists.

`bulk_modulus(C_H)`, `shear_modulus(C_H)` and
`moduli_to_properties(K, G, dim=...)` belong to
`cellgen.mechanics.homogenized`; H-S bounds belong to
`cellgen.mechanics.hashin_shtrikman`.

UnitCellOptimProblem.solve() writes its initial physical density and every
updated density through XDMF/HDF5. OC volume_tolerance retains its historical
default 0.001; workflows can request tighter bisection accuracy.

The 3D comparison runner is works/inversehomo_dataset/optimize_3d.py in the parent
workspace. Reusable uncut solid-voxel picture groups belong to cellgen.plot.
