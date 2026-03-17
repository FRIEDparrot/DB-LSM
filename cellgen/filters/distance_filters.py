from scipy.sparse import csr_matrix
import numpy as np
from dolfinx import fem
from scipy.special import comb
from typing import Any, Literal
from cellgen.utils import (
    element_volumes,
    element_centroids,
    is_cg1_space,
    is_dg0_space
)

r"""
The Distance Based Filter for unstructured meshes.
    can be applied both as Density filter and Sensitivity filter. 

This apply on two types of data : 

1. Element-based filter (``type="element"``) 
    This uses element centroid distances and volumes to compute a weighted average of DG0 sensitivities:
    work on DG0 space
    .. math::
        e_{i} = \frac{
            \sum_{j \in \mathcal{N}_{i}} \left(\frac{r - d_{ij}}{r}\right)^{p} V_{j} s_{j}
        }{
            \sum_{j \in \mathcal{N}_{i}} \left(\frac{r - d_{ij}}{r}\right)^{p} V_{j}
        }

2. Node-based filter (``type="node"``) 
    uses the same distance weighting, operating on CG1 nodal values:
    work on CG1 space
    .. math::
        e_{i} = \frac{
            \sum_{j \in \mathcal{N}_{i}} \left(\frac{r - d_{ij}}{r}\right)^{p} s_{j}
        }{
            \sum_{j \in \mathcal{N}_{i}} \left(\frac{r - d_{ij}}{r}\right)^{p}
        }
"""

FilterType = Literal["element", "node"]

class DistanceBasedFilter:
    r"""
    Element-based sensitivity filter

    Weighted averaging based on element centroid distances and volumes:
    """

    def __init__(
        self,
        msh,
        rmin: float,
        p: float = 0.7,
        filter_type: FilterType = "element",
    ):
        r"""
        Parameters
        ----------
        msh : dolfinx.mesh.Mesh
            Computational mesh.
        rmin : float
            Physical filter radius
            Since this is not normalized in mesh, be sure to multiply h_min if you use factor
        p : float
            Tapering power for the weight function.

        good practice is r_{\max} = 1.42 * h_min \qquad  p = 0.7

        filter_type : {"element", "node"}
            ``"element"`` — DG0 element-centroid filter (volume-weighted).
            ``"node"``    — CG1 nodal filter (no volume weighting).
        """
        self.msh = msh
        self.dim = msh.topology.dim
        self.filter_radius = rmin
        self.p = p
        self.H = None
        self._filter_type = filter_type
        self._is_dg0 = None  # lazily set in apply_to_function

        if filter_type == "element":
            self.DG0 = fem.functionspace(msh, ("DG", 0))
            self.volumes = element_volumes(msh)
            self._build_element_filter_matrix()

        elif filter_type == "node":
            self.CG1 = fem.functionspace(msh, ("CG", 1))
            self._build_node_filter_matrix()

        else:
            raise ValueError(f"Unknown filter type '{filter_type}'. Use 'element' or 'node'.")

    # ------------------------------------------------------------------
    # Matrix builders
    # ------------------------------------------------------------------

    def _compute_weights(
        self,
        point: np.ndarray,
        all_points: np.ndarray,
        volumes: np.ndarray = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute normalized weights for neighbors within filter radius.

        Parameters
        ----------
        point : np.ndarray
            Reference point coordinates.
        all_points : np.ndarray
            Array of all point coordinates (shape: num_points x dim).
        volumes : np.ndarray, optional
            Volume weights for each point. If None, no volume weighting is applied.

        Returns
        -------
        neighbors : np.ndarray
            Indices of neighboring points within filter radius.
        w_normalized : np.ndarray
            Normalized weights for each neighbor.
        """
        distances = np.linalg.norm(all_points - point, axis=1)
        neighbors = np.where(distances <= self.filter_radius)[0]

        w = np.maximum(
            0.0,
            ((self.filter_radius - distances[neighbors]) / self.filter_radius) ** self.p,
        )

        if volumes is not None:
            w = w * volumes[neighbors]

        w_normalized = w / (np.sum(w) + 1e-16)
        return neighbors, w_normalized

    def _build_element_filter_matrix(self):
        """Build element-to-element weight matrix based on centroid distances."""
        centroids = element_centroids(self.msh)
        num_cells = len(centroids)

        row_idx, col_idx, weights = [], [], []

        for i in range(num_cells):
            neighbors, w_normalized = self._compute_weights(
                centroids[i], centroids, self.volumes
            )
            row_idx.extend([i] * len(neighbors))
            col_idx.extend(neighbors)
            weights.extend(w_normalized)

        self.H = csr_matrix(
            (weights, (row_idx, col_idx)),
            shape=(num_cells, num_cells),
        )

    def _build_node_filter_matrix(self):
        """
        Build node-to-node weight matrix based on geometric node distances.

        Uses the mesh geometry coordinates directly, so the number of rows/
        columns equals ``len(msh.geometry.x)`` — consistent with the DOF
        ordering of a CG1 scalar function space on the same mesh.

        Weight formula (no volume term):

        .. math::
            w_{ij} = \\left(\\frac{r - d_{ij}}{r}\\right)^{p}, \\quad d_{ij} \\le r
        """
        coords = self.msh.geometry.x          # shape (num_nodes, 3)
        num_nodes = coords.shape[0]

        row_idx, col_idx, weights = [], [], []

        for i in range(num_nodes):
            neighbors, w_normalized = self._compute_weights(coords[i], coords)

            row_idx.extend([i] * len(neighbors))
            col_idx.extend(neighbors)
            weights.extend(w_normalized)

        self.H = csr_matrix(
            (weights, (row_idx, col_idx)),
            shape=(num_nodes, num_nodes),
        )

    # ------------------------------------------------------------------
    # Core apply
    # ------------------------------------------------------------------

    def apply(self, x: np.ndarray, design_mask: np.ndarray=None) -> np.ndarray:
        """
        Apply the filter weight matrix to a raw sensitivity array.

        Parameters
        ----------
        x : np.ndarray
            Element-wise (DG0) or node-wise (CG1) sensitivity values.
        design_mask: np.ndarray or None
            Boolean array indicating design DOFs; non-design DOFs will be zeroed out after filtering

        Returns
        -------
        np.ndarray
            Filtered sensitivity values, same shape as input.
        """
        beta = self.H.dot(x)
        if design_mask is not None:
            beta[~design_mask] = 0.0
        return beta

    # ------------------------------------------------------------------
    # High-level apply on fem.Function
    # ------------------------------------------------------------------

    def apply_to_function(
        self,
        x: fem.Function,
        design_mask: np.ndarray = None,
    ) -> fem.Function:
        """
        Apply the filter directly to a ``fem.Function``.

        For an **element** filter the output lives in DG0 space.
        For a **node** filter the output lives in CG1 space.

        Parameters
        ----------
        x : fem.Function
            Sensitivity field to filter.
        design_mask : np.ndarray or None
            Boolean array; non-design DOFs are zeroed out after filtering.

        Returns
        -------
        fem.Function
            Filtered sensitivity.
        """
        if self._filter_type == "element":
            return self._apply_element(x, design_mask)
        else:
            return self._apply_node(x, design_mask)

    def _apply_element(
        self,
        beta: fem.Function,
        design_mask: np.ndarray = None,
    ) -> fem.Function:
        """Element-based filter path (DG0)."""
        V = beta.function_space
        if self._is_dg0 is None:
            self._is_dg0 = is_dg0_space(V)
            if not self._is_dg0:
                print(
                    "Warning: Applying element-based filter to non-DG0 space. "
                    "This will significantly slow down the filter computation."
                )

        beta_filtered = fem.Function(self.DG0)

        if self._is_dg0:
            beta_filtered.x.array[:] = self.apply(beta.x.array)
        else:
            raise ValueError(
                "Element-based filter currently only supports direct application on DG0 spaces. "
                "If you want to interpolate in CG1 space, use `filter_type` = 'node' instead."
            )

        if design_mask is not None:
            beta_filtered.x.array[~design_mask] = 0.0
        return beta_filtered

    def _apply_node(
        self,
        beta: fem.Function,
        design_mask: np.ndarray = None,
    ) -> fem.Function:
        """
        Node-based filter path (CG1).

        If ``beta`` is already on CG1 space the filter is applied directly.
        Otherwise, ``beta`` is interpolated to CG1 first, filtered, and
        projected back to the original space.
        """
        V = beta.function_space
        is_cg1 = is_cg1_space(V)

        beta_filtered = fem.Function(self.CG1)

        if is_cg1:
            # Direct application — no projection needed
            beta_filtered.x.array[:] = self.apply(beta.x.array)
        else:
            raise ValueError(
                "Node-based filter currently only supports direct application on CG1 spaces. "
                "If you want to interpolate in DG0 space, use `filter_type` = 'element' instead."
            )

        beta_filtered.x.scatter_forward()

        if design_mask is not None:
            beta_filtered.x.array[~design_mask] = 0.0
        return beta_filtered

# ----------------------------------------------------------------------
# Binomial filter (structured meshes only)
# ----------------------------------------------------------------------

class BinomialSensitivityFilter:
    """Binomial filter for structured rectangular meshes."""

    def __init__(self, nelx: int, nely: int, filter_order: int = 1):
        self.nelx = nelx
        self.nely = nely
        self.order = filter_order
        self.H = self._build_binomial_filter()

    @staticmethod
    def _build_kernel(order: int) -> np.ndarray:
        kernel_size = 2 * order + 1
        kernel_1d = np.array([comb(2 * order, i, exact=True) for i in range(kernel_size)])
        kernel_2d = np.outer(kernel_1d, kernel_1d)
        return kernel_2d / np.sum(kernel_2d)

    def _build_binomial_filter(self) -> csr_matrix:
        n = self.order
        kernel = self._build_kernel(n)
        num_cells = self.nelx * self.nely
        row_idx, col_idx, weights = [], [], []

        for ix in range(self.nelx):
            for iy in range(self.nely):
                cell_A = ix * self.nely + iy
                for kx in range(-n, n + 1):
                    for ky in range(-n, n + 1):
                        ix_n = ix + kx
                        iy_n = iy + ky
                        if 0 <= ix_n < self.nelx and 0 <= iy_n < self.nely:
                            cell_i = ix_n * self.nely + iy_n
                            row_idx.append(cell_A)
                            col_idx.append(cell_i)
                            weights.append(kernel[kx + n, ky + n])

        return csr_matrix((weights, (row_idx, col_idx)), shape=(num_cells, num_cells))

    def apply(self, sensitivity: Any) -> np.ndarray:
        """Apply binomial filter."""
        return self.H.dot(sensitivity)