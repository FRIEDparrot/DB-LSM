import numpy as np
import dolfinx as dfx
import ufl
from dolfinx import io
from mpi4py import MPI
from dolfinx import fem 
from dolfinx.fem import functionspace, locate_dofs_geometrical
from cellgen.materials import MaterialProperty
from cellgen.mechanics import strain, stress_e, unit_strain_tensors
from dolfinx_mpc import MultiPointConstraint, LinearProblem as MPCProblem
from cellgen.homo.homo_visual_toolkit import HomogenizationVisualizer
from cellgen.utils import Region, scale_mesh_to_unit, unit_scales
import tqdm
import os
from itertools import product

class CellHomogenization:
    def __init__(self, 
                 filename, 
                 E, nu, 
                 region:Region=None, dim=3, 
                 unit_scale='mm',
                 degree=1):
        """
        Reading .msh file and making homogenization of cells
        
        Args:
            filename: the mesh file for homogenization calculation 
            E, nu: Elastic Constants 
            region: region for  definiting homogenization geometry  
            unit_scale: unit when we read from the mesh to calculate the homogenization.
            degree: degree of function space used for homogenization
        """
        assert dim == 2 or dim == 3, "only 2d or 3d are supported" 
        
        self.E = E
        self.nu = nu
        mat = MaterialProperty(E=E, nu=nu)
        self.dim = dim
        self.lmbda, self.mu = mat.lmbda, mat.mu
        
        msh_data = io.gmsh.read_from_msh(filename, MPI.COMM_WORLD, gdim=dim)
        msh = msh_data.mesh
        msh = scale_mesh_to_unit(msh, unit_scale)
        self.msh = msh
        
        if region is None:
            if dim == 3:
                region = Region(np.array([0., 0., 0., 1., 1., 1.]), dim=3)
            elif dim == 2:
                region = Region(np.array([0., 0., 1., 1.]), dim=2)
        region.scale_by(unit_scales[unit_scale])
        self.loc = region
        self.vx, self.vy, self.vz = region.dx, region.dy, region.dz
        self.vol =  (self.vx * self.vy) if dim == 2 else (self.vx * self.vy * self.vz) # Volume of the domain
        
        # define the function space 
        self.V = functionspace(self.msh, ("P", degree, (self.dim,)))  
        
    def _periodic_indicator(self, x, direction=0, masters=(0.0, 0.0, 0.0), slaves=(1.0, 1.0, 1.0)):
        """
        :param x:
        :param direction:
        :return:
        
        """
        masters = np.asarray(masters)
        slaves = np.asarray(slaves)
        if self.dim == 3:
            all_axis = set((0, 1, 2)) 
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

    def close_to_center(self, x):
        """
        :param x:
        :return:
        """
        center = np.array(self.loc.center).reshape(self.dim, 1) # reshape to (dim, 1) 
        return np.all(np.isclose(x[:self.dim], center, atol=1e-6),  axis=0)
        
    def solve_homogenization(self):
        r"""
        1. Solve the displacement under each load case
        2. Apply the periodic boundary conditions
        3. Calculate the effective stiffness tensor :math:`C_H`

        Effective stiffness tensor:

        .. math::

            C_{ijkl}^{H} = \frac{1}{\lvert Y \rvert} \int_{Y}
            C_{pqrs} \left(\varepsilon_{pq}^{0(ij)} - \varepsilon_{pq}^{(ij)}\right)
            \left(\varepsilon_{rs}^{0(kl)} - \varepsilon_{rs}^{(kl)}\right) \, d\Omega

        :return: Effective stiffness tensor in Voigt notation.
        """
        # Define function space
        V = self.V  
        
        # voigt index mapping
        u_solu = []
        uh = ufl.TrialFunction(V)  # Displacement Function u^{ij}(x,y,z)
        v = ufl.TestFunction(V)   # Test function v(x,y,z)
        
        eps0_group = unit_strain_tensors(dim=self.dim) # unit strain tensor function  
        l = len(eps0_group)
        # step_forward the homogenization problem for each directional load case
        progress_bar = tqdm.tqdm(total=l, desc="Solving homogenization problems")
        for i in range(l) :
            # get the unit strain tensor eps0_ij
            eps0 = fem.Constant(self.msh, eps0_group[i]) # 3x3 strain tensor
            eps = strain(uh)
            # Define variational problem
            a = ufl.inner(stress_e(self.mu, self.lmbda, eps), strain(v)) * ufl.dx(self.msh)
            L = ufl.inner(stress_e(self.mu, self.lmbda, eps0), strain(v)) * ufl.dx(self.msh)
            
            # Dirichlet boundary condition at center point
            dofs = dfx.fem.locate_dofs_geometrical(V, marker=self.close_to_center)
            bc = dfx.fem.dirichletbc(value=np.zeros(self.dim), dofs=dofs, V=V)
            bcs = [bc]
            
            cord_min, cord_max = self.loc.corners
            mpc = self.apply_periodic_bc(V, bcs, masters=cord_min, slaves=cord_max)
            PETSC_OPTIONS = {"ksp_type": "cg", "pc_type": "hypre"}
            problem = MPCProblem(a, L, mpc, bcs, petsc_options=PETSC_OPTIONS)

            u_sol = problem.solve() # Solve problem
            u_solu.append(u_sol)    # get 6 u solutions at each load case
            progress_bar.update(1)
        progress_bar.close()
        
        # do integration over the domain to get the effective stiffness tensor
        progress_bar = tqdm.tqdm(total=l*l, desc="Calculating effective stiffness tensor")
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
        return C_H

