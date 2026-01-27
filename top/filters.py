from scipy.sparse import csr_matrix
import numpy as np
from dolfinx import mesh, fem
import ufl

from cellgen.utils import element_volumes

class ElementSensitivityFilter:
    """
    Element-based sensitivity filter for unstructured meshes.
    
    Implements weighted averaging based on element distances and volumes:
        s̃_A = Σ(e_i * vol_i * s_i) / Σ(e_i * vol_i)
    
    where e_i is a distance-based weight.
    """
    
    def __init__(self, mesh, filter_radius: float=1.0):
        """
        Parameters:
        -----------
        mesh : dolfinx.mesh.Mesh
            Computational mesh
        filter_radius : float
            Physical radius for filtering (in mesh units)
        """
        self.mesh = mesh
        self.filter_radius = filter_radius
        self.H = None  # Weight matrix
        self.volumes = None
        self._build_filter_matrix()
    
    def _build_filter_matrix(self):
        """Build element-to-element weight matrix based on centroid distances."""
        # Get element centroids
        centroids = self._compute_element_centroids()
        num_cells = len(centroids)
        
        # Compute element volumes
        self.volumes = element_volumes(self.mesh)
        
        # Build sparse weight matrix
        row_idx = []
        col_idx = []
        weights = []
        
        for i in range(num_cells):
            # Compute distances from element i to all other elements
            distances = np.linalg.norm(centroids - centroids[i], axis=1)
            
            # Find neighbors within radius
            neighbors = np.where(distances <= self.filter_radius)[0]
            
            # Compute weights (linear cone filter)
            w = np.maximum(0, self.filter_radius - distances[neighbors])
            
            # Weight by volume
            w_vol = w * self.volumes[neighbors]
            
            # Normalize so sum = 1
            w_normalized = w_vol / (np.sum(w_vol) + 1e-16)
            
            # Store
            row_idx.extend([i] * len(neighbors))
            col_idx.extend(neighbors)
            weights.extend(w_normalized)
            
        # Create sparse matrix
        self.H = csr_matrix((weights, (row_idx, col_idx)), 
                            shape=(num_cells, num_cells))
    
    def _compute_element_centroids(self) -> np.ndarray:
        """Compute centroid of each element."""
        tdim = self.mesh.topology.dim
        num_cells = self.mesh.topology.index_map(tdim).size_local
        
        # Get vertex coordinates
        x = self.mesh.geometry.x
        
        # Get cell-to-vertex connectivity
        self.mesh.topology.create_connectivity(tdim, 0)
        c_to_v = self.mesh.topology.connectivity(tdim, 0)
        
        centroids = np.zeros((num_cells, self.mesh.geometry.dim))
        
        for cell_idx in range(num_cells):
            # Get vertices of this cell
            vertices = c_to_v.links(cell_idx)
            # Centroid is average of vertex positions
            centroids[cell_idx] = np.mean(x[vertices], axis=0)
        
        return centroids    
    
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
        beta_expr: fem.Function,
    ) -> fem.Function:
        """
        Apply filter directly to a UFL expression.
        
        Parameters:
        -----------
        beta_expr : ufl expression
            Sensitivity expression
            
        Returns:
        --------
        beta_filtered : fem.Function (DG0)
            Filtered sensitivity as a function
        """
        V = beta_expr.function_space
        # Project to DG0
        DG0 = fem.functionspace(self.mesh, ("DG", 0))
        beta_dg0 = fem.Function(DG0)
        beta_expr_interpolant = fem.Expression(beta_expr, DG0.element.interpolation_points())
        beta_dg0.interpolate(beta_expr_interpolant)
        
        # Filter
        beta_filtered_array = self.apply(beta_dg0.x.array)
        
        # convert to a function on DG0
        beta_filtered = fem.Function(DG0) 
        beta_filtered.x.array[:] = beta_filtered_array
        
        # project back to original space
        beta_projected = fem.Function(V)
        fem.petsc.assemble_vector(beta_projected.vector, beta_filtered)
        fem.petsc.apply_lifting(beta_projected.vector)
        beta_projected.vector.ghostUpdate(addv=fem.PETSc.InsertMode.ADD, mode=fem.PETSc.ScatterMode.REVERSE)
        return beta_projected
    
    
class BinomialSensitivityFilter:
    """Binomial filter for structured rectangular meshes (Fig. 3 from paper)."""
    
    def __init__(self, mesh, nelx: int, nely: int, filter_order: int = 1):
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
    
    def _build_binomial_filter(self):
        """Build filter matrix using binomial coefficients."""
        from scipy.special import comb
        
        n = self.order
        kernel_size = 2 * n + 1
        
        # Build 1D binomial kernel
        kernel_1d = np.array([comb(2*n, i, exact=True) for i in range(kernel_size)])
        
        # Build 2D kernel via outer product
        kernel_2d = np.outer(kernel_1d, kernel_1d)
        
        # Normalize
        kernel_2d = kernel_2d / np.sum(kernel_2d)
        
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
                            weight = kernel_2d[kx + n, ky + n]
                            
                            row_idx.append(cell_A)
                            col_idx.append(cell_i)
                            weights.append(weight)
        
        return csr_matrix((weights, (row_idx, col_idx)), shape=(num_cells, num_cells))
    
    def apply(self, sensitivity: np.ndarray) -> np.ndarray:
        """Apply binomial filter."""
        return self.H.dot(sensitivity)