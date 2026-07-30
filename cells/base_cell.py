import warnings
import numpy as np
import gmsh
from abc import ABC, abstractmethod
from enum import Enum
from ..utils import Region
from typing import Tuple

class CellSectionType(Enum):
    CIRCLE = 1
    SQUARE = 2
    CUSTOM = 3

occ = gmsh.model.occ   # short write
geo = gmsh.model.geo   # short write

EPS = 1e-6
   
class BaseCell(ABC):
    """
    3D cell type definition 
    """
    def __init__(self, region: Region, gdim: int=3):
        self.region = region
        self.gdim = gdim
        
    def initialize_gmsh(self):
        gmsh.initialize()        # initialize gmsh
        gmsh.option.setNumber("Geometry.Tolerance", EPS)
        gmsh.option.setNumber("Geometry.ToleranceBoolean", EPS)
        gmsh.option.setNumber("Geometry.OCCBoundsUseStl", 1) #  use STL for OCC bounds to compute more accurate bounding boxes
        
    @staticmethod
    def locate_box_boundary(gdim: int, tag: int, p0: np.ndarray, p1: np.ndarray):
        assert gdim in (2, 3)
        assert p0.shape == (gdim,) and p1.shape == (gdim,)

        boundary_dim = gdim - 1
        entities = gmsh.model.getBoundary([(gdim, tag)], oriented=False)

        if not entities:
            raise ValueError("No boundary entities found")

        if gdim == 3:
            axis_map = {
                0: ("left", "right"),
                1: ("front", "back"),
                2: ("bottom", "top")
            }
        else:  # 2D
            axis_map = {
                0: ("left", "right"),
                1: ("bottom", "top")
            }

        faces = {name: [] for pair in axis_map.values() for name in pair}

        for dim_bnd, tag_bnd in entities:
            bbox = gmsh.model.getBoundingBox(dim_bnd, tag_bnd)

            coords = [(bbox[2*i], bbox[2*i+1]) for i in range(gdim)]

            for axis, (low_name, high_name) in axis_map.items():
                low, high = coords[axis]
                if abs(low - high) < EPS:
                    if abs(low - p0[axis]) < EPS:
                        faces[low_name].append((dim_bnd, tag_bnd))
                    elif abs(low - p1[axis]) < EPS:
                        faces[high_name].append((dim_bnd, tag_bnd))
                    break

        # symmetry check
        for low, high in axis_map.values():
            if len(faces[low]) != len(faces[high]):
                raise ValueError(f"Non-periodic geometry: {low} vs {high}")

        return faces
    
    def _build_affine_mat(self, shift: Tuple[float, ...]) -> np.ndarray:
        mat =  np.eye(3)   # always 3D affine matrix  
        mat[:-1, -1] = shift
        return mat.reshape(-1)
    
    def _generate_mesh(self, 
                       tags,
                       domain,
                       file_path: str,
                       mesh_size: float,
                       enforce_periodic: bool=True,
                       cell_dim: int | None = None) -> dict:
        """
        Wraps the create method, enforces periodic conditions, generates the mesh,
        and returns mesh data as a dictionary instead of saving to file.
        """
        p0, p1 = domain.corners
        
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size) # max mesh size
        # Enforce periodic conditions
        if (enforce_periodic):
            try:
                sym_faces = self.locate_box_surface(dim=3, tag=tags, p0=p0, p1=p1)
                gmsh.model.mesh.setPeriodic(2,
                                            [tag for (_, tag) in sym_faces["right"]], [tag for (_, tag) in sym_faces["left"]],
                                            self._build_affine_mat(1, 0, 0))
                gmsh.model.mesh.setPeriodic(2,
                                            [tag for (_, tag) in sym_faces["back"]], [tag for (_, tag) in sym_faces["front"]],
                                            self._build_affine_mat(0, 1, 0))
                if (self.gdim == 3):
                    gmsh.model.mesh.setPeriodic(2,
                                            [tag for (_, tag) in sym_faces["top"]], [tag for (_, tag) in sym_faces["bottom"]],
                                            self._build_affine_mat(0, 0, 1))
            except Exception as e:
                warnings.warn(f"Failed to generate periodic mesh: {e}")
        
        occ.synchronize()
        
        # Add physical groups
        cell_dim = self.gdim if cell_dim is None else cell_dim
        boundary_dim = cell_dim - 1
        edge_dim = cell_dim - 2
        gmsh.model.addPhysicalGroup(cell_dim, tags, -1, name="cell")
        all_faces = gmsh.model.getEntities(boundary_dim)
        if all_faces:
            gmsh.model.addPhysicalGroup(
                boundary_dim, [tag for (_, tag) in all_faces], -1, name="faces"
            )
        if edge_dim >= 1:
            all_edges = gmsh.model.getEntities(edge_dim)
            if all_edges:
                gmsh.model.addPhysicalGroup(
                    edge_dim, [tag for (_, tag) in all_edges], -1, name="edges"
                )
        all_vertices = gmsh.model.getEntities(0)
        if all_vertices:
            gmsh.model.addPhysicalGroup(
                0, [tag for (_, tag) in all_vertices], -1, name="vertices"
            )
        
        # Generate mesh
        gmsh.model.mesh.setOrder(1)
        gmsh.model.mesh.generate(cell_dim)

        # Retrieve mesh data
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        element_types, element_tags, element_node_tags = gmsh.model.mesh.getElements()

        gmsh.write(file_path)
        gmsh.finalize()

        # Return mesh data as dict
        return {
            'node_tags': node_tags,
            'node_coords': node_coords,
            'element_types': element_types,
            'element_tags': element_tags,
            'element_node_tags': element_node_tags
        }

    @abstractmethod
    def create(self,
       region: Region,
       file_name: str,
       mesh_size: float,
    ) -> Tuple[str, dict]:
        """
        Returns:
            Tuple[str, dict]: (mesh file path, mesh metadata)
        """
        raise NotImplementedError(
            "This method should be implemented in a subclass"
        )