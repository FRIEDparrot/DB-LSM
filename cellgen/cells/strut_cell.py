from ast import Call
from matplotlib.pylab import spacing
import numpy as np
import gmsh
from .base_cell import BaseCell3D, CellSectionType
from ..utils.region import Region, transform_domain_points
from ..utils.file_path import get_next_filename
import os
from typing import Tuple, Callable
from pathlib import Path 
from skimage.measure import marching_cubes

"""
Convert a strut-based or implicit cell definition to a volumetric mesh using gmsh.
This module provides classes for generating 3D cell structures (strut-based or TPMS-based)
and exporting them as volumetric meshes suitable for simulation or manufacturing.

NOTE : We can use microgen instead to 
        generate the 3D cell as CAD format and make mesh now.
"""

EPS = 1e-3 

occ = gmsh.model.occ   # short write
geo = gmsh.model.geo   # short write

class StrutCell(BaseCell3D):
    def __init__(self,
                 domain : Region,
                 points : np.ndarray,
                 grid: np.ndarray,
                 section: CellSectionType = CellSectionType.CIRCLE,
                 diameter: float = 0.2):
        """
        Initialize a StrutCell object.

        Args:
            domain (Domain): The spatial domain for the cell.
            points (np.ndarray): (n, 3) array of 3D points.
            grid (np.ndarray): (m, 2) array defining connections between points.
            section (CellSectionType): Cross-section type of struts.
            diameter (float): Diameter of the struts.
        """
        super().__init__(domain=domain) 
        
        self.n = len(points)
        self.diameter = diameter
        self.points = points
        self.grid = grid
        self.section = section
        self._check_valid()
        
    def _check_valid(self):
        """
        Perform basic validation on the grid and points.
        Raises AssertionError if invalid.
        """
        assert self.diameter > 0, "diameter should be positive and less than 1"
        assert self.points.ndim == 2 and self.points.shape[1] == 3, "points should be n x 3 array"
        assert self.grid.ndim == 2 and self.grid.shape[1] == 2, "grid should be an array with each row containing two integers"
        assert len(self.points) == len(np.unique(self.points, axis=0)), \
            "some points are duplicated"
        assert np.all(np.sort(np.unique(self.grid.reshape(-1))) == np.arange(self.n)), \
            "Invalid grid, some points are floating or out of range"
        assert len(np.unique(self.grid, axis=0)) == len(self.grid), \
            "Invalid grid, some connections are duplicated"
    
    def create(self, 
            domain: Region = None, 
            mesh_size: float = None,
            file_name: str = None,
            add_vertex: bool = True,
        ) ->  Tuple[str, dict]:
        """
        Build the mesh geometry of the strut cell and return the mesh file path and metadata.

        Args:
            domain (Domain, optional): Target domain for the cell. Defaults to self.domain.
            mesh_size (float, optional): Mesh size for gmsh. Defaults to r/2.
            file_name (str, optional): Output mesh filename. If None, auto-generated.
            add_vertex (bool, optional): Whether to add spheres at vertices.

        Returns:
            Tuple[str, dict]: (mesh file path, mesh metadata)
        """
        if domain is None:
            domain = self.domain
        p0, p1 = domain.cornors
        r = self.diameter / 2.0
        
        object_volumes = []  # list of (3, tag) to record the volume tags
        if mesh_size is None:
            mesh_size = r / 2.0 
        
        # transform the points into a new domain
        points = transform_domain_points(self.points, self.domain, domain)
        # create main struct of the cell
        for i,j in self.grid :
            if self.section == CellSectionType.CIRCLE:
                start = points[i].astype(float)
                vec   = (points[j] - points[i]).astype(float)
                cyl_tag = occ.addCylinder(*start, *vec, r=r)
                object_volumes.append((3, cyl_tag))
            elif self.section == CellSectionType.SQUARE:
                raise NotImplementedError
            elif self.section == CellSectionType.CUSTOM:
                raise NotImplementedError
        
        if add_vertex :
            vertex_diameter = self.diameter
            vertices_tag = [occ.addSphere(*p, vertex_diameter/2) for p in points]
        
            for v_tag in vertices_tag:
                object_volumes.append((3, v_tag))
        
        occ.synchronize()
        if len(object_volumes) > 0:
            fused, _ =  occ.fuse(object_volumes[0:1], object_volumes[1:], -1,  True, True)   # fuse all volumes
        occ.synchronize()
        
        bnd_box = occ.addBox(*p0,*(p1-p0))  # add a unit cube as boundary box -> return tag 1
        occ.synchronize()
        
        # the needed part is part of the fused volume inside the box, not the box inside the fused volume
        vol_res, _ = occ.intersect(
            fused,
            [(3, bnd_box)])
        
        occ.removeAllDuplicates()  # remove duplicates
        occ.synchronize()
        
        # ---- generate mesh for the file ---- 
        
        save_base_dir = Path(__file__).parent / "data" / "strut_cells"
        if file_name is None:
            file_name = get_next_filename(save_base_dir, "cell", ext=".step")
        file_path = str(save_base_dir / file_name)
        
        tags = [dimTag[1] for dimTag in vol_res]
        metadata = self._generate_mesh(tags, domain, file_path=file_path, mesh_size=mesh_size, enforce_periodic=True)
        
        return file_path, metadata
