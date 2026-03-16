import time

import ufl
from dolfinx import fem, mesh, plot
import numpy as np
from abc import ABC, abstractmethod
from typing import Literal
import pyvista as pv

from cellgen import MaterialProperty
from cellgen.mechanics import stress_e, strain
from cellgen.top.lsm_density import level_set_to_density, density_to_level_set
from cellgen.filters import DistanceBasedFilter, ThresholdProjectionFilter
from cellgen.optim import optimization_criteria
from cellgen.sdf import reinitialize_level_set
from cellgen.utils import min_mesh_size, element_volumes

"""
Topology optimization using Level-set method with density-based updating 
    strategy for better hole searching and faster convergence.

We use the research though similar to the topCut implement
    see https://doi.org/10.1007/s00158-020-02527-1 
"""

DENSITY_LSM_BACKEND_TYPE = Literal["oc", "nlspace"]

def effective_lame_params(
        E: float, nu: float, rho: fem.Function, penalty: float = 3.5,
        rho_min: float = 1e-3, rho_max: float = 1.0):
    """
    Compute Lamé parameters.
    """
    rho_arr = rho.x.array
    E_eff = E * (rho_min + (rho_max - rho_min) * rho_arr ** penalty)
    mu = E_eff / (2 * (1 + nu))
    lmbda = E_eff * nu / ((1 + nu) * (1 - 2 * nu))

    lmbda_func = fem.Function(rho.function_space)
    mu_func = fem.Function(rho.function_space)
    lmbda_func.x.array[:] = lmbda
    mu_func.x.array[:] = mu
    return lmbda_func, mu_func

def normalize_levelset(
    phi,
    h_min:float,
    factor:float=5.0,
):
    """
    Normalize the level-set function to be in the range of (-1, 1)
        for better density mapping.

    :param phi:
    :param h_min:
    :param factor:
    :return:
    """
    # reinitialize the level-set function to be a signed distance function
    phi_reinit = reinitialize_level_set(phi)
    phi_array = phi_reinit.x.array / (h_min * factor)
    phi_reinit.x.array[:] = np.clip(phi_array, -1.0, 1.0)
    phi_reinit.x.scatter_forward()
    return phi_reinit

class DensityLevelSetOptimProblem(ABC):
    def __init__(self,
                 mat: MaterialProperty,
                 msh: mesh.Mesh,
                 V_phi: fem.FunctionSpace,
                 phi0: fem.Function,
                 vol_frac=0.4, penalty=3.0,
                 backend: DENSITY_LSM_BACKEND_TYPE="oc"):
        """
        Level set optimization with density-based strategy.

        :param msh:
        :param phi0:
        :param vol_frac:
        :param penalty:
        """
        self.rho_min = 1e-3
        self.rho_max = 1.0 - 1e-3

        self.mat = mat
        self.msh = msh
        self.vol_frac = vol_frac
        self.h_min = min_mesh_size(msh)
        self.phi0 = normalize_levelset(phi0, h_min=self.h_min, factor=5.0)
        # V0 : function space for density, DG0 space
        self.V0 = fem.functionspace(msh, ("DG", 0))
        # V1 : function space for level-set function, typically CG1 space
        self.V1 = V_phi
        self.penalty = penalty
        self.density_filter = DistanceBasedFilter(
            msh=msh, rmin=2.0 * self.h_min, p=1.0,
            filter_type="element",
        )
        self.proj_filter = ThresholdProjectionFilter(
            beta=10.0,
            delta=0.05,
            eta=vol_frac
        )
        self.elem_vols = element_volumes(msh=self.msh)
        self.backend = backend
        self.reinit_epoch = 10

    @abstractmethod
    def compute_displacement(self, mu: fem.Function, lmbda: fem.Function):
        """
        Compute the displacement field based on the current density field
        :return:
        """
        raise NotImplementedError("compute_displacement method must be implemented by subclass")

    def solve(self):
        """
        Solve the topology optimization problem

        :return:
        """
        if self.backend == "oc":
            # use optimality criteria method to update the level-set function
            phi = self.phi0

            print("Begin Density level set optimization")
            rho, _, _ = level_set_to_density(
                phi, V_rho=self.V0,
                vol_frac=self.vol_frac,
                rho_min=self.rho_min,
                rho_max=self.rho_max,
            )
            
            # plot the density field
            grid = pv.UnstructuredGrid(*plot.vtk_mesh(self.msh))
            plotter = pv.Plotter()
            plotter.view_xy()

            grid.cell_data["density"] = rho.x.array.real
            grid_actor = plotter.add_mesh(grid, cmap="viridis")
            plotter.show(auto_close=False, interactive_update=True)

            for epoch in range(100):
                t0 = time.time()
                rho_b, rho_e, rho_d, dJ_drho = self.optim_target(rho)
                rho_new_arr, _ = optimization_criteria(
                    rho=rho_b,
                    dc_drho=dJ_drho,
                    elem_vols=self.elem_vols,
                    vol_frac=self.vol_frac,
                    rho_min=self.rho_min,
                    rho_max=self.rho_max,
                    method="asymptotic"
                )
                rho.x.array[:] = rho_new_arr
                if (epoch + 1) % self.reinit_epoch == 0:
                    # Extract the levelset function
                    rho_new = fem.Function(self.V0)
                    rho_new.x.array[:] = rho_new_arr
                    rho_new.x.scatter_forward()
                    phi_new = density_to_level_set(
                        rho_new, V_phi=self.V1,
                        vol_frac=self.vol_frac,
                    )
                    phi_new = normalize_levelset(
                        phi_new, h_min=self.h_min, factor=5.0
                    )
                    phi.x.array[:] = phi_new.x.array[:]
                    phi.x.scatter_forward()
                print("epoch: {}, time: {:.2f}s".format(epoch, time.time() - t0))
                plotter.remove_actor(grid_actor)
                grid_actor = plotter.add_mesh(
                    grid, cmap="viridis", scalars=rho.x.array.real, show_scalar_bar=False
                )
            return phi
        else:
            raise NotImplementedError(f"Backend {self.backend} not implemented yet")

    def optim_target(
        self,
        rho: fem.Function,
    ):
        """
        Global sensitivity analysis on whole phi domain,
            making faster iteration and better hole generation.

        :param rho: density function in the design domain, typically in DG0 space
        :return:
            1. rho_b, rho_e, rho_d : filtered density
            2. dJ_drho : sensitivity of the objective function with respect to the density
                (used for density-based updating strategy)
            3. drho_dphi : sensitivity of the density with respect to the level-set function
        """
        rho_filtered = self.density_filter.apply(rho.x.array)
        rho_b, rho_e, rho_d = self.proj_filter.apply(rho_filtered)
        # Compute the displacement in eroded space,
        #   the boundary condition is defined outside
        rho_eroded = fem.Function(self.V0)
        rho_eroded.x.array[:] = rho_e
        mu, lmbda = effective_lame_params(
            E=self.mat.E, nu=self.mat.nu,
            rho=rho_eroded, penalty=self.penalty,
            rho_min=self.rho_min,
            rho_max=self.rho_max,
        )
        u = self.compute_displacement(mu, lmbda)
        eps_u = strain(u)
        sgm_u = stress_e(mu, lmbda, eps_u)
        v = ufl.TestFunction(self.V0)   # V is the vector in target space
        J_i = fem.assemble_vector(fem.form(
            ufl.inner(sgm_u, eps_u) * v * ufl.dx
        ))  # Energy density at each element
        dJ_drho = - self.penalty * (1.0 - self.rho_min) * \
            (rho_e ** (self.penalty - 1.0)) * J_i.array / self.mat.E
        return rho_b, rho_e, rho_d, dJ_drho
