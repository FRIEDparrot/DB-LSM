from scipy.sparse import csr_matrix
import numpy as np
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
import ufl
from scipy.special import comb
from typing import Any
import basix
from cellgen.utils import element_volumes, element_centroids

def _is_dg0_space(V: fem.FunctionSpace) -> bool:
    """Check if a function space is DG0 (Discontinuous Galerkin, order 0)."""
    b = V.element.basix_element
    return (
        b.family == basix.ElementFamily.P
        and b.degree == 0
        and b.discontinuous  # True for DG, False for CG
    )

class ElementSensitivityFilter:
    r"""
    Element-based sensitivity filter for unstructured meshes.
    By default, it applies to DG0 space, for other function space, the filter
        will project to the following space, but this will cost a lot time

    Implements weighted averaging based on element distances and volumes: 
        ... math::
            e_{i} =  \frac{\sum_{i \in  \mathcal{N}_{A}} \left( \frac{r - d_{i}}{r} \right)^{p} V_{i} s_{i}}{\sum_{i \in  \mathcal{N}_{A}} \left( \frac{r  - d_{i}}{r} \right)^{p} V_{i}} 
            
    where e_i is a distance-based weight.
    """
    
    def __init__(self, msh, rmin: float=1.42, p:float=0.7):
        """
        Parameters:
        -----------
        mesh : dolfinx.mesh.Mesh
            Computational mesh
        filter_radius : float
            Physical radius for filtering (in mesh units)    
        """
        self.msh = msh
        self.dim = msh.topology.dim
        # Use the provided physical filter radius directly
        self.filter_radius = rmin
        self.H = None  # Weight matrix
        self.p = p # Tapering power
        # Compute element volumes
        self.volumes = element_volumes(msh)
        self._build_filter_matrix()
        self.DG0 = fem.functionspace(self.msh, ("DG", 0))  # DG0 space object
        self._is_dg0 = None # Will be set when apply_to_function is called 

    def _build_filter_matrix(self):
        """Build element-to-element weight matrix based on centroid distances."""
        # Get element centroids
        centroids = element_centroids(self.msh)
        num_cells = len(centroids)
        
        # Build sparse weight matrix
        row_idx = []
        col_idx = []
        weights = []
        
        for i in range(num_cells):
            # Compute distances from element i to all other elements
            distances = np.linalg.norm(centroids - centroids[i], axis=1)
            # Find neighbors within radius
            neighbors = np.where(distances <= self.filter_radius)[0]
            
            # Compute weights (squared tapering)
            w = np.maximum(0.0, ((self.filter_radius - distances[neighbors]) / self.filter_radius) ** self.p) 
            
            # Weight by volume
            w_vol = w * self.volumes[neighbors]
            
            # Normalize so sum = 1
            w_normalized = w_vol / (np.sum(w_vol) + 1e-16)
            
            # Store
            row_idx.extend([i] * len(neighbors))
            col_idx.extend(neighbors)
            weights.extend(w_normalized)
            
        # Create sparse matrix
        self.H = csr_matrix(
            (weights, (row_idx, col_idx)),
            shape=(num_cells, num_cells))
    
    def apply(self, sensitivity: np.ndarray) -> np.ndarray:
        """
        Apply filter to element-wise sensitivity.
        
        Parameters:
        -----------
        sensitivity : np.ndarray
            Element-wise sensitivity values (length = num_cells)
            
        Returns:
        --------
        filtered_sensitivity : np.ndarray
            Filtered sensitivity values
        """
        return self.H.dot(sensitivity)
    
    def apply_to_function(
        self,
        beta: fem.Function,
        design_mask = None
    ) -> fem.Function:
        """
        Apply filter directly to a UFL expression.
        
        Parameters:
        -----------
        beta : Sensitivity expression
            
        Returns:
        --------
        beta_filtered : fem.Function (DG0)
            Filtered sensitivity as a function
        """
        V = beta.function_space
        if self._is_dg0 is None:
            self._is_dg0 = _is_dg0_space(V)
            if not self._is_dg0:
                print("Warning: Applying element-based filter to non-DG0 space. This will significantly slow down the filter computation")
        beta_filtered = fem.Function(self.DG0)
        if self._is_dg0:
            # beta is defined on dg0 apply filter directly to DG0 function 
            beta_filtered_array = self.apply(beta.x.array)
            beta_filtered.x.array[:] = beta_filtered_array
        else:
            beta_filtered = self._project_filter_beta(beta)

        if design_mask is not None:
            """
            Apply mask to filtered the non-design region values
            """
            beta_filtered.x.array[~design_mask] = 0.0
        return beta_filtered
    
    def _project_filter_beta(self, beta: fem.Function) -> fem.Function:
        # Project to DG0, add filter and then project back to the original space
        V = beta.function_space
        beta_dg0 = fem.Function(self.DG0)
        beta_expr_interpolant = fem.Expression(beta, self.DG0.element.interpolation_points())
        beta_dg0.interpolate(beta_expr_interpolant)
        
        # Filter the DG0 array
        beta_filtered = fem.Function(self.DG0)
        beta_filtered_array = self.apply(beta_dg0.x.array)
        
        # convert to a function on DG0
        beta_filtered.x.array[:] = beta_filtered_array
        beta_filtered.x.scatter_forward()
        
        # Project back to the original space with an L2 projection
        u = ufl.TrialFunction(V)
        v = ufl.TestFunction(V)
        a = ufl.inner(u, v) * ufl.dx
        L = ufl.inner(beta_filtered, v) * ufl.dx
        problem = LinearProblem(a, L)
        beta_projected = problem.solve()
        return beta_projected
    
class BinomialSensitivityFilter:
    """Binomial filter for structured rectangular meshes (Fig. 3 from paper)."""
    
    def __init__(self, nelx: int, nely: int, filter_order: int = 1):
        """
        Parameters:
        -----------
        nelx, nely : int
            Number of elements in x and y directions
        filter_order : int
            0, 1, 2, or 3 (corresponding to (a), (b), (c) in your image)
        """
        self.nelx = nelx
        self.nely = nely
        self.order = filter_order
        self.H = self._build_binomial_filter()
    
    @staticmethod
    def _build_kernel(order) -> np.ndarray:
        """Build 2D binomial kernel based on filter order."""
        kernel_size = 2 * order + 1
        
        # Build 1D binomial kernel
        kernel_1d = np.array([comb(2*order, i, exact=True) for i in range(kernel_size)])
        
        # Build 2D kernel via outer product
        kernel_2d = np.outer(kernel_1d, kernel_1d)
        
        # Normalize
        kernel_2d = kernel_2d / np.sum(kernel_2d)
        
        return kernel_2d
    
    def _build_binomial_filter(self):
        """Build filter matrix using binomial coefficients."""
        n = self.order
        kernel = self._build_kernel(self.order)
        
        # Build sparse matrix (similar to your MATLAB code)
        num_cells = self.nelx * self.nely
        row_idx = []
        col_idx = []
        weights = []
        
        for ix in range(self.nelx):
            for iy in range(self.nely):
                cell_A = ix * self.nely + iy
                
                # Loop over kernel
                for kx in range(-n, n+1):
                    for ky in range(-n, n+1):
                        ix_neighbor = ix + kx
                        iy_neighbor = iy + ky
                        
                        # Check bounds
                        if 0 <= ix_neighbor < self.nelx and 0 <= iy_neighbor < self.nely:
                            cell_i = ix_neighbor * self.nely + iy_neighbor
                            weight = kernel[kx + n, ky + n]
                            
                            row_idx.append(cell_A)
                            col_idx.append(cell_i)
                            weights.append(weight)
        
        return csr_matrix((weights, (row_idx, col_idx)), shape=(num_cells, num_cells))
    
    def apply(self, sensitivity: np.ndarray) -> csr_matrix[Any]:
        """Apply binomial filter."""
        return self.H.dot(sensitivity)
