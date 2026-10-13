"""DOLFINx geometry and field adapters for the reusable Warp elasticity core."""
import numpy as np
from dolfinx import fem, mesh

from cellgen.mechanics.warp_elasticity import CartesianHexGrid, PeriodicWarpElasticity


class WarpHomogenizationAdapter:
    """Validate a DOLFINx Q1 box and preserve its DG0 and displacement ordering."""

    def __init__(self, homo, degree, device, rtol, maxiter):
        msh = homo.msh
        if msh.comm.size != 1:
            raise NotImplementedError("Warp elasticity currently requires a serial mesh; MPI is unsupported.")
        if homo.dim != 3 or msh.topology.cell_type != mesh.CellType.hexahedron:
            raise NotImplementedError("Warp elasticity currently supports 3D Cartesian hexahedra only.")
        if degree != 1 or msh.geometry.cmap.degree != 1:
            raise NotImplementedError("Warp elasticity requires degree 1 geometry and displacement.")
        coordinates = msh.geometry.x[:, :3]
        lower, upper = (np.asarray(c) for c in homo.loc.corners)
        lengths = upper-lower
        if np.any(lengths <= 0):
            raise ValueError("Warp periodic box must have positive lengths.")
        axes = [np.unique(np.round((coordinates[:, d]-lower[d])/lengths[d], 12)) for d in range(3)]
        counts = tuple(len(axis)-1 for axis in axes)
        for axis, count in zip(axes, counts):
            if count < 2 or not np.allclose(axis, np.linspace(0., 1., count+1), atol=1e-10, rtol=0.):
                raise NotImplementedError("Warp elasticity requires a complete uniform Cartesian box with at least two cells per axis.")
        if len(coordinates) != int(np.prod(np.asarray(counts)+1)):
            raise NotImplementedError("Warp elasticity requires a complete Cartesian box without missing or duplicate nodes.")
        tdim = msh.topology.dim
        n = msh.topology.index_map(tdim).size_local
        if n != int(np.prod(counts)):
            raise NotImplementedError("Warp elasticity requires a complete Cartesian hexahedral box.")
        geometry = msh.geometry.dofmap
        vertices = coordinates[geometry[:n]]
        h = lengths/counts
        minimum = vertices.min(axis=1)
        maximum = vertices.max(axis=1)
        if not np.allclose(maximum-minimum, h, atol=1e-10, rtol=1e-10):
            raise NotImplementedError("Warp elasticity requires axis-aligned, unwarped Cartesian hexahedra.")
        bits = np.rint((vertices-minimum[:, None, :])/h).astype(int)
        expected = np.arange(8)
        encoded = bits[..., 0]+2*bits[..., 1]+4*bits[..., 2]
        if not np.all(np.sort(encoded, axis=1) == expected):
            raise NotImplementedError("Warp elasticity requires eight unique box corners in every hexahedron.")
        cell_ijk = np.rint((minimum-lower)/h).astype(int)
        cell_indices = cell_ijk[:, 0]+counts[0]*(cell_ijk[:, 1]+counts[1]*cell_ijk[:, 2])
        if len(np.unique(cell_indices)) != n:
            raise NotImplementedError("Warp elasticity requires unique Cartesian cells.")
        dg_dofs = np.array([homo.V0.dofmap.cell_dofs(c)[0] for c in range(n)])
        self.dg_to_grid = np.empty(n, dtype=int)
        self.dg_to_grid[dg_dofs] = cell_indices
        dof_coordinates = homo.V.tabulate_dof_coordinates()[:, :3]
        ijk = np.rint((dof_coordinates-lower)/h).astype(int)
        wrapped = ijk % counts
        self.dof_to_grid = wrapped[:, 0]+counts[0]*(wrapped[:, 1]+counts[1]*wrapped[:, 2])
        reference = homo._reference_dofs()
        anchor = int(self.dof_to_grid[reference[0]])
        grid = CartesianHexGrid(counts, tuple(lengths), anchor)
        self.core = PeriodicWarpElasticity(grid, homo.mat.mu, homo.mat.lmbda, device, rtol, maxiter)
        self.homo = homo

    def solve(self):
        """Return C_H, dC_H in DG0 order and periodic DOLFINx corrector fields."""
        density = np.empty_like(self.homo.rho0.x.array)
        density[self.dg_to_grid] = self.homo.rho0.x.array
        matrix, gradient, values = self.core.solve(density, self.homo.penalty, self.homo.rho_min, self.homo.rho_max)
        fields = []
        for case in range(6):
            field = fem.Function(self.homo.V)
            field.x.array[:] = values[case, self.dof_to_grid].reshape(-1)
            field.x.scatter_forward()
            fields.append(field)
        return matrix, gradient[:, :, self.dg_to_grid], fields
