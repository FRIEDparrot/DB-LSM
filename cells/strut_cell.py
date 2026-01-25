import numpy as np
import gmsh
from typing import Tuple, Callable, List 
from pathlib import Path 
from skimage.measure import marching_cubes
import os 

from .base_cell import BaseCell3D, CellSectionType, check_valid_strut
from ..utils.region import Region, transform_domain_points

"""
Convert a strut-based or implicit cell definition to a volumetric mesh using gmsh.
This module provides classes for generating 3D cell structures (strut-based or TPMS-based)
and exporting them as volumetric meshes suitable for simulation or manufacturing.

NOTE : We can use microgen instead to 
        generate the 3D cell as CAD format and make mesh now.
"""

occ = gmsh.model.occ   # short write
geo = gmsh.model.geo   # short write

class StrutCell(BaseCell3D):
    """
    Class for generating 3D strut-based cell structures.
    """
    def __init__(self,
                 region : Region,
                 points : np.ndarray,
                 grid: np.ndarray):
        """
        Initialize a StrutCell object.
        
        Args:
            domain (Domain): The spatial define domain for the cell.
            points (np.ndarray): (n, 3) array of 3D points.
            grid (np.ndarray): (m, 2) array defining connections between points.
            
        """
        super().__init__(region=region) 
        
        self.n = len(points)
        self.points = points
        self.grid = grid
        self.dim = self.region.dim
        check_valid_strut(self.points, self.grid, dim=self.dim)
        
    def create(self,
            region: Region,
            diameters: float | List[float],
            section: CellSectionType = CellSectionType.CIRCLE,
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
            section (CellSectionType): Cross-section type of struts.
            diameter (float): Diameter of the struts. | List of diameters for each strut.
        
        Returns:
            Tuple[str, dict]: (mesh file path, mesh metadata)
        """
        if region is None:
            region = self.region
        p0, p1 = region.cornors
        diameters = np.full(len(self.grid), diameters) if isinstance(diameters, (int, float)) else np.array(diameters)
        assert len(diameters) == len(self.grid), "diameters length should match grid length"
        
        object_volumes = []  # list of (3, tag) to record the volume tags
        if mesh_size is None:
            mesh_size = min(diameters) / 2.0 
        
        # transform the points into a new domain
        points = transform_domain_points(self.points, self.region, region)
        # create main struct of the cell
        for i,j in self.grid :
            if section == CellSectionType.CIRCLE:
                start = points[i].astype(float)
                vec   = (points[j] - points[i]).astype(float)
                cyl_tag = occ.addCylinder(*start, *vec, r=diameters[i]/2)
                object_volumes.append((3, cyl_tag))
            elif section == CellSectionType.SQUARE:
                raise NotImplementedError
            elif section == CellSectionType.CUSTOM:
                raise NotImplementedError
        
        if add_vertex :
            vertex_diameter = max(diameters)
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
                
        tags = [dimTag[1] for dimTag in vol_res]
        if file_name is None:
            file_name = f"strut_cell_{region.size[0]:.3f}_{region.size[1]:.3f}_{region.size[2]:.3f}.msh"
        metadata = self._generate_mesh(tags, region, file_path=file_name, mesh_size=mesh_size, enforce_periodic=True)
        file_path = os.path.abspath(file_name)
        return file_path, metadata
