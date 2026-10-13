import numpy as np
import dolfinx as dfx
import ufl
from typing import Literal
from dolfinx import fem, mesh
from dolfinx.fem import functionspace
from mpi4py import MPI
from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_e, effective_lame_params
from cellgen.homo.warp_adapter import WarpHomogenizationAdapter

try:
    from dolfinx_mpc import MultiPointConstraint, LinearProblem as MPCProblem
except:
    print("dolfinx_mpc is unavailable, cell connection benchmark would be unaccessable")

from cellgen.utils import Region
import tqdm
from itertools import product

def unit_strain_tensors(dim=3):
    """
    Return list of numpy arrays representing the basis of unit strain tensors.
    
    For dim=2: 3 tensors (2x2 each)
    For dim=3: 6 tensors (3x3 each)
    """
    assert dim in (2, 3)
    
    basis = []
    
    # Normal strains: diagonal = 1
    for i in range(dim):
        E = [[0.0]*dim for _ in range(dim)]
        E[i][i] = 1.0
        basis.append(E)
    
    # Shear strains: symmetric off-diagonal = 0.5
    for i in range(dim):
        for j in range(i + 1, dim):
            E = [[0.0]*dim for _ in range(dim)]
            E[i][j] = 0.5
            E[j][i] = 0.5
            basis.append(E)
    
    return basis

class CellHomogenization:
    def __init__(self,
                 mat: MaterialProperty,
                 msh: mesh.Mesh,
                 rho0: np.ndarray|None = None,
                 region:Region|None=None,
                 dim=3,
                 degree=1,
                 penalty: float = 3.5,
                 rho_min: float = 1e-3,
                 rho_max: float = 1.0,
                 disable_progress_bar: bool = True,
                 backend: Literal["dolfinx", "warp"] = "dolfinx",
                 device: str = "cuda:0",
                 solver_rtol: float = 1e-8,
                 solver_maxiter: int = 2000):
        """
        input : DG0 density [N_cells] on a periodic mesh
        output : homogenization problem returning C_H [M, M], M=3 or 6

        Reading .msh file and making homogenization of cells
        
        :param mat: Isotropic solid material property.
        :param msh: DOLFINx mesh covering the periodic region.
        :param rho0: Elementwise density [N_cells] in DG0 ordering; omitted
            density initializes a fully solid cell.
        :param region: Homogenization geometry and periodic box bounds.
        :param dim: Dimension used when constructing the default region.
        :param degree: Displacement finite-element degree.
        :param penalty: SIMP penalization exponent.
        :param rho_min: Additive minimum relative material stiffness.
        :param rho_max: Relative material stiffness at unit density.
        :param disable_progress_bar: Disable homogenization progress bars.
        :param backend: ``dolfinx`` for UFL/PETSc or ``warp`` for GPU weak-form
            assembly and CG on serial uniform Cartesian Q1 hexahedra.
        :param device: Warp device (``cuda:0`` or explicit ``cpu``), only take effect at warp
        :param solver_rtol: Relative corrector residual tolerance.
        :param solver_maxiter: Maximum corrector CG iterations.
        """
        if backend not in ("dolfinx", "warp"):
            raise ValueError("backend must be 'dolfinx' or 'warp'.")
        self.backend = backend
        self.device = device
        self.solver_rtol = solver_rtol
        self.solver_maxiter = solver_maxiter
        self.last_solver_stats = {}
        self.mat = mat
        self.E = mat.E
        self.nu = mat.nu
        self.msh = msh
        self.penalty = penalty
        self.rho_min = rho_min
        self.rho_max = rho_max
        self.disable_progress_bar = disable_progress_bar
        self.V0 = functionspace(self.msh, ("DG", 0))
        self.rho0 = fem.Function(self.V0)
        self.mu = fem.Function(self.V0)
        self.lmbda = fem.Function(self.V0)
        self.update_density(rho0)

        if region is None:
            if dim == 2:
                region = Region(np.array([0., 0., 1., 1.]), dim=2)
            else:
                region = Region(np.array([0., 0., 0., 1., 1., 1.]), dim=3)
        self.dim = region.dim
        self.loc = region
        self.vx, self.vy, self.vz = region.dx, region.dy, region.dz
        self.vol =  (self.vx * self.vy) if self.dim == 2 else (self.vx * self.vy * self.vz) # Volume of the domain
        if self.vol == 0:
            raise ValueError("volume is 0")
        # define the function space
        self.V = functionspace(self.msh, ("P", degree, (self.dim,)))
        self._warp_adapter = (
            WarpHomogenizationAdapter(self, degree, device, solver_rtol, solver_maxiter)
            if backend == "warp" else None
        )

    def update_density(self, rho0: np.ndarray | None) -> None:
        """input : DG0 density [N_cells] or None
        output : updated DG0 density and Lamé fields [N_cells]

        Update the DG0 density and its effective Lamé parameter fields.

        :param rho0: Elementwise density values in the ordering of ``self.V0``.
            When omitted, the cell is fully solid.
        """
        rho0_values = (
            np.ones_like(self.rho0.x.array)
            if rho0 is None
            else np.asarray(rho0, dtype=self.rho0.x.array.dtype)
        )
        if rho0_values.shape != self.rho0.x.array.shape:
            raise ValueError(
                "rho0 must contain one DG0 value for every local cell, "
                "including ghost cells."
            )
        self.rho0.x.array[:] = rho0_values
        self.rho0.x.scatter_forward()

        mu_values, lmbda_values = effective_lame_params(
            self.E,
            self.nu,
            self.rho0.x.array,
            penalty=self.penalty,
            rho_min=self.rho_min,
            rho_max=self.rho_max,
        )
        self.mu.x.array[:] = mu_values
        self.lmbda.x.array[:] = lmbda_values
        self.mu.x.scatter_forward()
        self.lmbda.x.scatter_forward()
        
    def _periodic_indicator(self, x, direction=0, masters=(0.0, 0.0, 0.0), slaves=(1.0, 1.0, 1.0)):
        """
        :param x:
        :param direction:
        :return:
        
        """
        masters = np.asarray(masters)
        slaves = np.asarray(slaves)
        if self.dim == 3:
            all_axis = {0, 1, 2}
            # remove other axis
            all_axis.remove(direction)
            ax1, ax2 = tuple(all_axis)
            # set periodic condition at face only, remove edges and corners
            at_ax1_edge = np.logical_or(np.isclose(x[ax1], masters[ax1]), np.isclose(x[ax1], slaves[ax1]))
            at_ax2_edge = np.logical_or(np.isclose(x[ax2], masters[ax2]), np.isclose(x[ax2], slaves[ax2]))
            at_edges = np.logical_or(at_ax1_edge, at_ax2_edge)
            return np.logical_and(np.isclose(x[direction], slaves[direction]), np.logical_not(at_edges))
        else:
            other_axis = 1 - direction
            # set periodic condition at slave edge only, remove corner points
            at_other_edge = np.logical_or(np.isclose(x[other_axis], masters[other_axis]), np.isclose(x[other_axis], slaves[other_axis]))
            return np.logical_and(np.isclose(x[direction], slaves[direction]), np.logical_not(at_other_edge))
             
    @staticmethod
    def _periodic_relation(x, direction=0, master=0.0, slave=1.0):
        """
        Check if the mapping is close to the identity mapping
        :return:
        """
        out_x = x.copy()
        out_x[direction] = x[direction] + master - slave # from slave surface to master surface
        return out_x

    def _periodic_edge_indicator(
        self,
        x,
        directions=(0, 1),
        edge_position=(1, 1),
        masters=(0.0, 0.0, 0.0),
        slaves=(1.0, 1.0, 1.0),
    ):
        """
        Mark the interior of an edge in 3-D.

        :param x:
        :param directions:
        :return:
        """
        on_edge = np.ones(x.shape[1], dtype=bool)
        for direction, is_slave in zip(directions, edge_position):
            coord = slaves[direction] if is_slave else masters[direction]
            on_edge = np.logical_and(on_edge, np.isclose(x[direction], coord))

        other_axis = tuple(set(range(self.dim)) - set(directions))
        for direction in other_axis:
            on_master = np.isclose(x[direction], masters[direction])
            on_slave = np.isclose(x[direction], slaves[direction])
            on_edge = np.logical_and(on_edge, np.logical_not(np.logical_or(on_master, on_slave)))
        return on_edge

    @staticmethod
    def _periodic_edge_relation(
        x,
        directions=(0, 1),
        edge_position=(1, 1),
        masters=(0.0, 0.0, 0.0),
        slaves=(1.0, 1.0, 1.0),
    ):
        """
        Map an edge onto the corresponding master-master edge.

        :param x:
        :param directions:
        :return:
        """
        out_x = x.copy()
        for direction, is_slave in zip(directions, edge_position):
            if is_slave:
                out_x[direction] = x[direction] + masters[direction] - slaves[direction]
        return out_x

    def _periodic_corner_indicator(
        self,
        x,
        corner_position=(1, 1, 1),
        masters=(0.0, 0.0, 0.0),
        slaves=(1.0, 1.0, 1.0),
    ):
        """
        Mark a corner in the periodic box.

        :param x:
        :return:
        """
        on_corner = np.ones(x.shape[1], dtype=bool)
        for direction, is_slave in enumerate(corner_position[:self.dim]):
            coord = slaves[direction] if is_slave else masters[direction]
            on_corner = np.logical_and(on_corner, np.isclose(x[direction], coord))
        return on_corner

    @staticmethod
    def _periodic_corner_relation(
        x,
        corner_position=(1, 1, 1),
        masters=(0.0, 0.0, 0.0),
        slaves=(1.0, 1.0, 1.0),
    ):
        """
        Map a corner onto the reference master corner.

        :param x:
        :return:
        """
        out_x = x.copy()
        for direction, is_slave in enumerate(corner_position[:len(masters)]):
            if is_slave:
                out_x[direction] = x[direction] + masters[direction] - slaves[direction]
        return out_x
    
    def apply_periodic_bc(self, V, bcs, masters=(0.0, 0.0, 0.0), slaves=(1.0, 1.0, 1.0)):
        # Define boundary conditions -> periodic boundary conditions
        masters = np.asarray(masters)
        slaves = np.asarray(slaves)
        mpc = MultiPointConstraint(V = V)  # Define MPC object
        for direction in range(self.dim):
            mpc.create_periodic_constraint_geometrical(
                V,
                lambda x, d=direction, masters=masters, slaves=slaves:self._periodic_indicator(x, d, masters, slaves),
                lambda x, d=direction, masters=masters, slaves=slaves:self._periodic_relation(x, d, masters[d], slaves[d]),
                bcs
            )

        if self.dim == 3:
            edge_families = ((0, 1), (0, 2), (1, 2))
            for directions in edge_families:
                for edge_position in product((0, 1), repeat=len(directions)):
                    if not any(edge_position):
                        continue
                    mpc.create_periodic_constraint_geometrical(
                        V,
                        lambda x, dirs=directions, edge_pos=edge_position, masters=masters, slaves=slaves:
                            self._periodic_edge_indicator(x, dirs, edge_pos, masters, slaves),
                        lambda x, dirs=directions, edge_pos=edge_position, masters=masters, slaves=slaves:
                            self._periodic_edge_relation(x, dirs, edge_pos, masters, slaves),
                        bcs
                    )

            for corner_position in product((0, 1), repeat=self.dim):
                if not any(corner_position):
                    continue
                mpc.create_periodic_constraint_geometrical(
                    V,
                    lambda x, corner_pos=corner_position, masters=masters, slaves=slaves:
                        self._periodic_corner_indicator(x, corner_pos, masters, slaves),
                    lambda x, corner_pos=corner_position, masters=masters, slaves=slaves:
                        self._periodic_corner_relation(x, corner_pos, masters, slaves),
                    bcs
                )
        else:
            for corner_position in product((0, 1), repeat=self.dim):
                if not any(corner_position):
                    continue
                mpc.create_periodic_constraint_geometrical(
                    V,
                    lambda x, corner_pos=corner_position, masters=masters, slaves=slaves:
                        self._periodic_corner_indicator(x, corner_pos, masters, slaves),
                    lambda x, corner_pos=corner_position, masters=masters, slaves=slaves:
                        self._periodic_corner_relation(x, corner_pos, masters, slaves),
                    bcs
                )
        
        mpc.finalize()  # finalize creation of MPC constraints
        return mpc

    def _reference_dofs(self) -> np.ndarray:
        """Select one interior displacement DOF nearest the region center.

        Periodic correctors are defined up to a constant translation. Choose
        one interior node nearest the geometric center as the gauge, so an odd
        element count does not require an exact center node. Meshes without an
        interior node are rejected instead of silently switching to a corner.
        """
        lower, upper = (np.asarray(corner) for corner in self.loc.corners)
        coordinates = self.V.tabulate_dof_coordinates()[:, :self.dim]
        owned_count = self.V.dofmap.index_map.size_local
        interior = np.all(
            (coordinates[:owned_count] > lower + 1e-8)
            & (coordinates[:owned_count] < upper - 1e-8),
            axis=1,
        )
        center = np.asarray(self.loc.center)
        candidates = np.flatnonzero(interior)
        if len(candidates):
            distances = np.linalg.norm(coordinates[candidates] - center, axis=1)
            best = candidates[int(np.argmin(distances))]
            local_best = (
                float(np.min(distances)),
                tuple(float(value) for value in coordinates[best]),
                self.msh.comm.rank,
            )
        else:
            local_best = (np.inf, (np.inf,) * self.dim, self.msh.comm.rank)

        global_best = min(self.msh.comm.allgather(local_best))
        if not np.isfinite(global_best[0]):
            raise ValueError(
                "The periodic cell has no interior displacement node to anchor "
                "at its center. Refine the mesh or add an interior node; "
                "corner anchoring is not used."
            )

        anchor = np.asarray(global_best[1]).reshape(self.dim, 1)
        dofs = fem.locate_dofs_geometrical(
            self.V,
            lambda x: np.all(
                np.isclose(x[:self.dim], anchor, rtol=0.0, atol=1e-8), axis=0
            ),
        )
        owned = np.count_nonzero(dofs < owned_count)
        if self.msh.comm.allreduce(owned, op=MPI.SUM) != 1:
            raise ValueError("The interior center reference node is not unique.")
        return dofs

    @staticmethod
    def _solve_checked(problem, load_case: int):
        """Reject unconverged periodic correctors instead of returning bad C_H."""
        solution = problem.solve()
        reason = problem.solver.getConvergedReason()
        if reason <= 0:
            raise RuntimeError(
                f"Homogenization corrector {load_case} failed to converge "
                f"(PETSc KSP reason {reason})."
            )
        return solution
        
    def solve_homogenization(self, return_u_solu: bool = False):
        r"""
        input : current DG0 density [N_cells]
        output : C_H [M, M], optionally with M displacement fields [N_nodes, dim]

        1. Solve the displacement under each load case
        2. Apply the periodic boundary conditions
        3. Calculate the effective stiffness tensor :math:`C_H`

        Effective stiffness tensor:

        .. math::

            C_{ijkl}^{H} = \frac{1}{\lvert Y \rvert} \int_{Y}
            C_{pqrs} \left(\varepsilon_{pq}^{0(ij)} - \varepsilon_{pq}^{(ij)}\right)
            \left(\varepsilon_{rs}^{0(kl)} - \varepsilon_{rs}^{(kl)}\right) \, d\Omega

        :param return_u_solu: Return the periodic corrector solutions together
            with the effective stiffness tensor.
        :return: The effective stiffness tensor in Voigt notation, or
            ``(C_H, u_solu)`` when ``return_u_solu`` is ``True``.
        """
        if self._warp_adapter is not None:
            return self.solve_ebhm(return_u_solu)
        # Define function space
        V = self.V  
        
        # voigt index mapping
        u_solu = []
        uh = ufl.TrialFunction(V)  # Displacement Function u^{ij}(x,y,z)
        v = ufl.TestFunction(V)   # Test function v(x,y,z)
        
        eps0_group = unit_strain_tensors(dim=self.dim) # unit strain tensor function  
        l = len(eps0_group)
        # step_forward the homogenization problem for each directional load case
        eps = strain(uh)
        a = ufl.inner(stress_e(self.mu, self.lmbda, eps), strain(v)) * ufl.dx(self.msh)

        progress_bar = tqdm.tqdm(
            total=l,
            desc="Solving homogenization problems",
            disable=self.disable_progress_bar,
        )
        for i in range(l) :
            # get the unit strain tensor eps0_ij
            eps0 = fem.Constant(self.msh, eps0_group[i]) # 3x3 strain tensor
            # Define variational problem
            L = ufl.inner(stress_e(self.mu, self.lmbda, eps0), strain(v)) * ufl.dx(self.msh)
            
            # Dirichlet boundary condition at center point
            dofs = self._reference_dofs()
            bc = dfx.fem.dirichletbc(value=np.zeros(self.dim), dofs=dofs, V=V)
            bcs = [bc]
            
            cord_min, cord_max = self.loc.corners
            mpc = self.apply_periodic_bc(V, bcs, masters=cord_min, slaves=cord_max)
            PETSC_OPTIONS = {"ksp_type": "cg", "pc_type": "hypre", "ksp_rtol": self.solver_rtol,
                             "ksp_max_it": self.solver_maxiter}
            problem = MPCProblem(a, L, mpc, bcs, petsc_options=PETSC_OPTIONS)

            u_sol = self._solve_checked(problem, i)
            u_solu.append(u_sol)    # get 6 u solutions at each load case
            progress_bar.update(1)
        progress_bar.close()
        
        # do integration over the domain to get the effective stiffness tensor
        progress_bar = tqdm.tqdm(
            total=l * l,
            desc="Calculating effective stiffness tensor",
            disable=self.disable_progress_bar,
        )
        C_H = np.zeros((l, l))  # effective stiffness tensor in voigt notation 
        for I in range(l):
            eps0_I = fem.Constant(self.msh, eps0_group[I])  # strain tensor
            u_I =  u_solu[I]
            for J in range(I, l):
                eps0_J = fem.Constant(self.msh, eps0_group[J])  # strain tensor
                u_J = u_solu[J]  # u^{ij} (x,y,z) and u^{kl} (x,y,z)

                # calculate the strain tensor field over the domain (3x3 tensor field) 
                eps_I = strain(u_I) - eps0_I   # ij,  I is voigt notation of load case
                eps_J = strain(u_J) - eps0_J   # kl,  J is voigt notation of load case
                sig_I = stress_e(self.mu, self.lmbda, eps_I)  # stress field corresponding to eps_I
                
                integral = 1.0 * ufl.inner(sig_I, eps_J) * ufl.dx(self.msh)
                C_H[I, J] = dfx.fem.assemble_scalar(dfx.fem.form(integral)) / self.vol
                C_H[J, I] = C_H[I, J]  # Symmetric matrix
                progress_bar.update(1)
        progress_bar.close()
        if return_u_solu:
            return C_H, u_solu
        return C_H

    def solve_ebhm(self, return_u_solu: bool = False):
        r"""
        input : current DG0 density [N_cells]
        output : C_H [M, M], optionally with M displacement fields [N_nodes, dim]

        Compute the effective elastic matrix with EBHM corrector fields.

        The corrector for each unit macroscopic strain :math:`E^{(J)}` uses
        the sign convention

        .. math::

            \varepsilon^{(J)}_{\mathrm{total}}
            = E^{(J)} - \varepsilon(\chi^{(J)}).

        The returned Voigt matrix is assembled from the average total stress,

        .. math::

            C^H_{IJ} = \frac{1}{\lvert \Omega_y \rvert}
            \int_{\Omega_y} \left[\mathbb{C} :
            \left(E^{(J)} - \varepsilon(\chi^{(J)})\right)\right]_I
            \, dY.

        Equivalently, this is the column-wise form of
        :math:`\mathbb{C}^H = \lvert \Omega_y \rvert^{-1}
        \int_{\Omega_y} \mathbb{C}[I - E_\chi] \, dY`.
        Thermal-expansion terms are not included in this mechanical solve.

        :param return_u_solu: Return the periodic corrector solutions together
            with the effective stiffness tensor.
        :return: The effective stiffness tensor in Voigt notation, or
            ``(C_H, u_solu)`` when ``return_u_solu`` is ``True``.
        :rtype: numpy.ndarray | tuple[numpy.ndarray, list[fem.Function]]
        """
        if self._warp_adapter is not None:
            matrix, self._warp_gradient, fields = self._warp_adapter.solve()
            self.last_solver_stats = self._warp_adapter.core.stats.copy()
            return (matrix, fields) if return_u_solu else matrix
        V = self.V
        uh = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)
        eps_uh = strain(uh)
        eps_v = strain(v)

        unit_strains = unit_strain_tensors(dim=self.dim)
        num_components = len(unit_strains)
        u_solu = []   # the solutions of the displacement vector

        # The same periodic corrector problem is solved for every unit strain.
        a = ufl.inner(stress_e(self.mu, self.lmbda, eps_uh), eps_v) * ufl.dx(self.msh)
        dofs = self._reference_dofs()
        bc = dfx.fem.dirichletbc(value=np.zeros(self.dim), dofs=dofs, V=V)
        bcs = [bc]
        cord_min, cord_max = self.loc.corners
        mpc = self.apply_periodic_bc(V, bcs, masters=cord_min, slaves=cord_max)
        petsc_options = {"ksp_type": "cg", "pc_type": "hypre", "ksp_rtol": self.solver_rtol,
                         "ksp_max_it": self.solver_maxiter}

        progress_bar = tqdm.tqdm(
            total=num_components,
            desc="Solving EBHM corrector problems",
            disable=self.disable_progress_bar,
        )
        for unit_strain in unit_strains:
            eps0 = fem.Constant(self.msh, unit_strain)
            L = ufl.inner(stress_e(self.mu, self.lmbda, eps0), eps_v) * ufl.dx(self.msh)
            problem = MPCProblem(a, L, mpc, bcs, petsc_options=petsc_options)
            u_solu.append(self._solve_checked(problem, len(u_solu)))
            progress_bar.update(1)
        progress_bar.close()

        C_H = np.zeros((num_components, num_components))
        progress_bar = tqdm.tqdm(
            total=num_components * num_components,
            desc="Calculating EBHM effective stiffness",
            disable=self.disable_progress_bar,
        )

        # CH = 1/Y \int C(eps0 - eps(chi))
        for J, chi in enumerate(u_solu):   # 6 x 6
            eps0 = fem.Constant(self.msh, unit_strains[J])
            eps_total = eps0 - strain(chi)
            sigma_total = stress_e(self.mu, self.lmbda, eps_total)
            sigma_voigt = self._stress_voigt_components(sigma_total)

            for I, sigma_component in enumerate(sigma_voigt):
                integral = sigma_component * ufl.dx(self.msh)
                C_H[I, J] = dfx.fem.assemble_scalar(dfx.fem.form(integral)) / self.vol
                progress_bar.update(1)
        progress_bar.close()

        # The continuum elasticity tensor is major-symmetric; averaging can
        # introduce only small numerical asymmetry between paired entries.
        C_H = 0.5 * (C_H + C_H.T)
        if return_u_solu:
            return C_H, u_solu
        return C_H

    def _stress_voigt_components(self, sigma):
        r"""Return stress components ordered as :func:`unit_strain_tensors`.

        Normal components come first, followed by shear components. The strain
        basis uses engineering shear strains, whereas Voigt stress shear
        components remain unscaled.
        """
        components = [sigma[i, i] for i in range(self.dim)]
        components.extend(
            sigma[i, j]
            for i in range(self.dim)
            for j in range(i + 1, self.dim)
        )
        return components


def effective_stiffness_sensitivity(
    homo: CellHomogenization,
    rho: np.ndarray|None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""input : density [N_cells] in the homogenization problem's DG0 order
    output : (C_H [M, M], dC_H/drho [M, M, N_cells]), M=3 or 6

    Assemble the elementwise derivatives of the homogenized stiffness.

    .. math::
        \frac{\partial C^H_{IJ}}{\partial \rho_e}
        = \frac{1}{\lvert Y \rvert} \int_{Y_e} \eta^{(I)} : \mathbb{C}_{,\rho} : \eta^{(J)} \, dY.

    where :math:`I = ij,  J = kl`

    The EBHM correctors use
    :math:`\eta^{(I)} = E^{(I)} - \varepsilon(\chi^{(I)})`.

    :param homo: Homogenization problem selecting a FEM backend.
    :param rho: DG0 density [N_cells], or None to reuse current density.
    :return: Effective stiffness and its exact elementwise density derivatives.
    """
    rho = homo.rho0.x.array if rho is None else rho
    homo.update_density(rho)
    if homo._warp_adapter is not None:
        C_H = homo.solve_ebhm()
        return C_H, homo._warp_gradient.copy()
    mat, msh = homo.mat, homo.msh
    V0 = fem.functionspace(msh, ("DG", 0))
    C_H, correctors = homo.solve_ebhm(return_u_solu=True)
    dim = homo.dim
    comps = len(unit_strain_tensors(dim=dim))
    if len(correctors) != comps:
        raise ValueError("Number of correctors must match the Voigt components.")

    unit_strains = unit_strain_tensors(dim=dim)
    eta = [
        fem.Constant(msh, unit_strains[I]) - strain(correctors[I])
        for I in range(comps)
    ]
    unit_vec = ufl.TestFunction(V0)
    dC_H_drho = np.zeros((comps, comps, len(rho)))

    dscale = (
        homo.penalty
        * (homo.rho_max - homo.rho_min)
        * rho ** (homo.penalty - 1.0)
    )
    for I, eta_I in enumerate(eta):
        for J, eta_J in enumerate(eta):
            Q = ufl.inner(stress_e(mat.mu, mat.lmbda, eta_I), eta_J)
            Q_vec = fem.assemble_vector(
                fem.form(Q * unit_vec * ufl.dx)
            )
            dC_H_drho[I, J, :] = dscale * Q_vec.array / homo.vol
    return C_H, dC_H_drho
