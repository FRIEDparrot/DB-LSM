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

def check_valid_strut(points: np.ndarray, grid: np.ndarray, dim: int=2):
    assert points.ndim == 2 and points.shape[1] == dim, "Points must be 2D coordinates"
    assert grid.ndim == 2 and grid.shape[1] == 2, "Grid must be 2D indices"
    assert np.all(np.sort(np.unique(grid.reshape(-1)))) == np.arange(len(points)), \
        "Invalid grid, some points are floating or out of range"
    assert len(np.unique(grid, axis=0)) == len(grid), \
        "Invalid grid, some connections are duplicated"
        
class BaseCell3D(ABC):
    """
    3D cell type definition 
    """
    def __init__(self, region: Region):
        self.region = region
        gmsh.initialize()        # initialize gmsh
        gmsh.model.add("Cell")   # add a new model
        gmsh.option.setNumber("Geometry.Tolerance", EPS)
        gmsh.option.setNumber("Geometry.ToleranceBoolean", EPS)
        gmsh.option.setNumber("Geometry.OCCBoundsUseStl", 1) #  use STL for OCC bounds to compute more accurate bounding boxes

    @staticmethod
    def locate_box_surface(dim: int, tag: int, p0: np.ndarray, p1: np.ndarray):
        assert dim == 3, "dim should be 3, but got {}".format(dim)
        assert p0.shape == (3,) and p1.shape == (3,), "x0 and x1 should be 3D vectors"

        surfaces = gmsh.model.getBoundary([(dim, tag)], oriented=False)
        if not surfaces:
            raise ValueError(f"No boundaries found for entity (dim={dim}, tag={tag})")
        axis_map = {
            0: ("left", "right"),
            1: ("front", "back"),
            2: ("bottom", "top")
        }
        faces = { 
            "left": [], 
            "right": [], 
            "bottom": [], 
            "top": [], 
            "front": [], 
            "back": [] 
        }
        for dim_srf, tag_srf in surfaces:    # debug
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim_srf, tag_srf)
            coords = [(xmin, xmax), (ymin, ymax), (zmin, zmax)]
            for axis, (low_face, high_face) in axis_map.items():
                low, high = coords[axis]
                if abs(low - high) < EPS:
                    if abs(low - p0[axis]) < EPS:
                        faces[low_face].append((dim_srf, tag_srf))
                    elif abs(low - p1[axis]) < EPS:
                        faces[high_face].append((dim_srf, tag_srf))
                    break

        # check the symmetry and
        for axis, (low_face, high_face) in axis_map.items():
            if len(faces[low_face]) != len(faces[high_face]):
                raise ValueError(f"The cell is not symmetric, Number of {low_face} and {high_face} faces should be the same")
            faces[low_face].sort(key=lambda x: gmsh.model.getBoundingBox(*x)[axis])
            faces[high_face].sort(key=lambda x: gmsh.model.getBoundingBox(*x)[axis])
        return faces

    @staticmethod
    def _build_affine_mat(dx: float, dy: float, dz: float):
        affine_mat = np.array(
            [[1.0,0,0,dx],
             [0,1.0,0,dy],
             [0,0,1.0,dz],
             [0,0,0, 1.0]],
            dtype=np.float64
        )
        return affine_mat.reshape(-1)

    def _generate_mesh(self, 
                      tags,
                      domain, 
                      file_path: str,
                      mesh_size: float,
                      enforce_periodic: bool=True) -> dict:
        """
        Wraps the create method, enforces periodic conditions, generates the mesh,
        and returns mesh data as a dictionary instead of saving to file.
        """
        p0, p1 = domain.cornors
        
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
                gmsh.model.mesh.setPeriodic(2,
                                            [tag for (_, tag) in sym_faces["top"]], [tag for (_, tag) in sym_faces["bottom"]],
                                            self._build_affine_mat(0, 0, 1))
            except Exception as e:
                warnings.warn(f"Failed to generate periodic mesh: {e}")
        
        occ.synchronize()
        
        # Add physical groups
        pg1 = gmsh.model.addPhysicalGroup(3, tags, -1, name="cell")
        all_faces = gmsh.model.getEntities(2)
        gmsh.model.addPhysicalGroup(2, [tag for (_, tag) in all_faces], -1, name="faces")
        all_edges = gmsh.model.getEntities(1)
        gmsh.model.addPhysicalGroup(1, [tag for (_, tag) in all_edges], -1, name="edges")
        all_vertices = gmsh.model.getEntities(0)
        gmsh.model.addPhysicalGroup(0, [tag for (_, tag) in all_vertices], -1, name="vertices")

        gmsh.model.mesh.setOrder(1)
        gmsh.model.mesh.generate(3)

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
