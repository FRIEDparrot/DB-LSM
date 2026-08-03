from scipy.sparse import csr_matrix, coo_matrix, diags
import numpy as np
from dolfinx import fem
from scipy.spatial import cKDTree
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

    def _build_distance_filter_matrix(
        self,
        points: np.ndarray,
        volumes: np.ndarray | None = None,
    ) -> csr_matrix:
        """
        Build a row-normalized distance filter matrix using ``cKDTree`` neighbor queries.

        Parameters
        ----------
        points : np.ndarray
            Coordinates of the filtered entities with shape ``(n, dim)``.
        volumes : np.ndarray | None
            Optional volume/measure weighting applied on source indices ``j``.
            For DG0 element filtering, this should be element volumes.
        """
        points = np.asarray(points, dtype=np.float64)
        n = points.shape[0]
        r = float(self.filter_radius)

        if r <= 0.0:
            return diags(np.ones(n), format="csr")

        tree = cKDTree(points)
        pairs = tree.query_pairs(r, output_type="ndarray")
        diag = np.arange(n, dtype=np.int64)

        if pairs.size == 0:
            row = diag
            col = diag
        else:
            pairs = pairs.reshape(-1, 2).astype(np.int64, copy=False)
            row = np.concatenate([pairs[:, 0], pairs[:, 1], diag])
            col = np.concatenate([pairs[:, 1], pairs[:, 0], diag])

        dist = np.linalg.norm(points[row] - points[col], axis=1)
        w = np.maximum(0.0, ((r - dist) / r) ** self.p)

        if volumes is not None:
            w = w * volumes[col]

        H = coo_matrix((w, (row, col)), shape=(n, n)).tocsr()

        row_sum = np.asarray(H.sum(axis=1)).ravel()
        inv_row_sum = np.divide(
            1.0,
            row_sum,
            out=np.zeros_like(row_sum),
            where=row_sum > 1e-16,
        )

        return diags(inv_row_sum).dot(H).tocsr()

    def _build_element_filter_matrix(self):
        """Build element-to-element weight matrix based on centroid distances."""
        centroids = element_centroids(self.msh)
        self.H = self._build_distance_filter_matrix(centroids, volumes=self.volumes)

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
        self.H = self._build_distance_filter_matrix(coords)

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
        if design_mask is None:
            return self.H.dot(x)
        x_filtered = self.H.dot(x.copy())
        x_filtered[~design_mask] = x[~design_mask]
        return x_filtered

    def apply_adjoint(self, x: np.ndarray) -> np.ndarray:
        r"""Apply the adjoint of the filtering operator.

        For a physical density field :math:`\rho_\mathrm{phys} = H\rho`,
        this maps sensitivities according to

        .. math::

            \frac{\partial J}{\partial \rho}
            = H^T \frac{\partial J}{\partial \rho_\mathrm{phys}}.
        """
        return self.H.T.dot(x)

    # ------------------------------------------------------------------
    # High-level apply on fem.Function
    # ------------------------------------------------------------------

    def apply_to_function(
        self,
        x: fem.Function,
        design_mask: np.ndarray = None,
    ) -> None:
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

        Notes
        -----
        The input function is modified in-place and no value is returned.
        """
        if self._filter_type == "element":
            self._apply_element(x, design_mask)
        else:
            self._apply_node(x, design_mask)

    def _apply_element(
        self,
        beta: fem.Function,
        design_mask: np.ndarray = None,
    ) -> None:
        """Element-based filter path (DG0)."""
        V = beta.function_space
        if self._is_dg0 is None:
            self._is_dg0 = is_dg0_space(V)
            if not self._is_dg0:
                print(
                    "Warning: Applying element-based filter to non-DG0 space. "
                    "This will significantly slow down the filter computation."
                )

        if self._is_dg0:
            filtered = self.apply(beta.x.array, design_mask=design_mask)
            beta.x.array[:] = filtered
        else:
            raise ValueError(
                "Element-based filter currently only supports direct application on DG0 spaces. "
                "If you want to interpolate in CG1 space, use `filter_type` = 'node' instead."
            )
        beta.x.scatter_forward()

    def _apply_node(
        self,
        beta: fem.Function,
        design_mask: np.ndarray = None,
    ) -> None:
        """
        Node-based filter path (CG1).

        If ``beta`` is already on CG1 space the filter is applied directly.
        Otherwise, ``beta`` is interpolated to CG1 first, filtered, and
        projected back to the original space.
        """
        V = beta.function_space
        is_cg1 = is_cg1_space(V)

        if is_cg1:
            # Direct application — no projection needed
            filtered = self.apply(beta.x.array, design_mask=design_mask)
            beta.x.array[:] = filtered
        else:
            raise ValueError(
                "Node-based filter currently only supports direct application on CG1 spaces. "
                "If you want to interpolate in DG0 space, use `filter_type` = 'element' instead."
            )
        beta.x.scatter_forward()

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
