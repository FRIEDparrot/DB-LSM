import numpy as np
import dolfinx as dfx
import ufl
from dolfinx.io import gmshio
from mpi4py import MPI
from dolfinx import fem 
from dolfinx.fem import functionspace, locate_dofs_geometrical
from cellgen.material import MaterialProperty
from cellgen.mechanics import strain, stress_u, stress_e, unit_strain_tensors
from dolfinx_mpc import MultiPointConstraint, LinearProblem as MPCProblem
from cellgen.homo.homo_visual_toolkit import HomogenizationVisualizer
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

class CellHomogenization:
    def __init__(self, filename, E, nu, dim=3):
        """
        Reading .msh file and making homogenization of cells
        """
        self.E = E
        self.nu = nu
        mat = MaterialProperty(E=E, nu=nu)
        self.dim = dim
        self.lmbda, self.mu = mat.lmbda, mat.mu
        self.C_voigt = mat.elasticity_tensor_viogt 
        
        msh, _, _ = gmshio.read_from_msh(filename, MPI.COMM_WORLD, gdim=3)
        self.domain = msh
        self.vx = 1.0
        self.vy = 1.0
        self.vz = 1.0
        self.vol = self.vx * self.vy * self.vz  # Volume of the domain
        
        # define the function space 
        self.V = functionspace(self.domain, ("CG", 2, (self.dim,)))  
        
    @staticmethod
    def _periodic_indicator(x, direction=0, master=0.0, slave=1.0):
        """
        :param x:
        :param direction:
        :return:
        """
        all_axis = set((0, 1, 2)) 
        all_axis.remove(direction)
        ax1, ax2 = tuple(all_axis)
        # remove other axis  
        at_ax1_edge = np.logical_or(np.isclose(x[ax1],master), np.isclose(x[ax1],slave))
        at_ax2_edge = np.logical_or(np.isclose(x[ax2],master), np.isclose(x[ax2],slave))
        at_edge = np.logical_or(at_ax1_edge, at_ax2_edge)
        return np.logical_and(np.isclose(x[direction], slave), np.logical_not(at_edge))
        
    @staticmethod
    def _periodic_relation(x, direction=0, master=0.0, slave=1.0):
        """
        Check if the mapping is close to the identity mapping
        :return:
        """
        out_x = x.copy()
        out_x[direction] = x[direction] + master - slave # from slave surface to master surface
        return out_x
    
    def apply_periodic_bc(self, V, bcs, master=0.0, slave=1.0):
        # Define boundary conditions -> periodic boundary conditions
        mpc = MultiPointConstraint(V = V)  # Define MPC object
        for direction in range(self.dim):
            mpc.create_periodic_constraint_geometrical(
                V,
                lambda x, d=direction:self._periodic_indicator(x, d, master, slave),
                lambda x, d=direction:self._periodic_relation(x, d, master, slave),
                bcs
            )
        mpc.finalize()  # finalize creation of MPC constraints
        return mpc

    @staticmethod
    def close_to_center(x):
        """
        :param x:
        :return:
        """
        return np.all(np.isclose(x, 0.5, atol=1e-6),  axis=0)

    def solve_homogenization(self):
        r"""
        1. Solve the displacement under each load case
        2. Apply the periodic boundary conditions
        3. Calculate the effective stiffness tensor C_H
        
        Effective stiffness tensor
            C_{ijkl}^{H} = \frac{1}{|Y|} \int_{Y} C_{pqrs} (
                \varepsilon_{pq}^{0(ij)} -\varepsilon_{pq}^{(ij)}) (\varepsilon_{rs}^{0(kl)} - \varepsilon_{rs}^{(kl)}
            ) d\Omega
        :return:
        """
        # Define function space
        V = self.V  
        
        # voigt index mapping
        u_solu = []
        uh = ufl.TrialFunction(V)  # Displacement Function u^{ij}(x,y,z)
        v = ufl.TestFunction(V)   # Test function v(x,y,z)
        
        eps0_group = unit_strain_tensors(dim=self.dim) # unit strain tensor function  
        l = len(eps0_group)
        # solve the homogenization problem for each directional load case 
        for i in range(l) :
            # get the unit strain tensor eps0_ij
            eps0 = fem.Constant(self.domain, eps0_group[i]) # 3x3 strain tensor
            eps = strain(uh)
            # Define variational problem
            a = ufl.inner(stress_e(self.lmbda, self.mu, eps), strain(v)) * ufl.dx(self.domain)
            L = ufl.inner(stress_e(self.lmbda, self.mu, eps0), strain(v)) * ufl.dx(self.domain)
            
            # Dirichlet boundary condition at center point
            dofs = dfx.fem.locate_dofs_geometrical(V, marker=self.close_to_center)
            bc = dfx.fem.dirichletbc(value=np.zeros(3), dofs=dofs, V=V)
            bcs = [bc]
            
            mpc = self.apply_periodic_bc(V, bcs)
            PETSC_OPTIONS = {"ksp_type": "cg", "pc_type": "hypre"}
            problem = MPCProblem(a, L, mpc, bcs, petsc_options=PETSC_OPTIONS)

            u_sol = problem.solve() # Solve problem
            u_solu.append(u_sol)    # get 6 u solutions at each load case
            
        # do integration over the domain to get the effective stiffness tensor
        C_H = np.zeros((l, l))  # effective stiffness tensor in voigt notation 
        for I in range(l):
            eps0_I = fem.Constant(self.domain, eps0_group[I])  # strain tensor
            u_I =  u_solu[I]
            for J in range(I, l):
                eps0_J = fem.Constant(self.domain, eps0_group[J])  # strain tensor
                u_J = u_solu[J]  # u^{ij} (x,y,z) and u^{kl} (x,y,z)

                # calculate the strain tensor field over the domain (3x3 tensor field) 
                eps_I = strain(u_I) - eps0_I   # ij,  I is voigt notation of load case
                eps_J = strain(u_J) - eps0_J   # kl,  J is voigt notation of load case
                sig_I = stress_e(self.lmbda, self.mu, eps_I) # stress field corresponding to eps_I 
                 
                integral = 1.0 * ufl.inner(sig_I, eps_J) * ufl.dx(self.domain)
                C_H[I, J] = dfx.fem.assemble_scalar(dfx.fem.form(integral)) / self.vol
                C_H[J, I] = C_H[I, J]  # Symmetric matrix
        return C_H

def main():
    import os  
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    # only use cube cell for test
    filename  = "./star_cube.msh"
    E = 200e9 # Young's modulus in Pa
    nu = 0.3  # Poisson's ratio
    homo = CellHomogenization(filename, E, nu)
    print("begin solving homogenization")
    C_H = homo.solve_homogenization()
    print(C_H)  # Effective stiffness tensor (in GPa)
    
    visualizer = HomogenizationVisualizer(C_H)
    visualizer.plot_directional_young_modulus_3d(resolution=100)

if __name__ == "__main__":
    main()

