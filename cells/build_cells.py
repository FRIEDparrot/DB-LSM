from ast import Call
from matplotlib.pylab import spacing
import numpy as np
import gmsh
from .base_cell import BaseCell, CellSectionType
from ..utils.domain import Domain, transform_domain_points
from ..utils.file_path import get_next_filename
import os
from typing import Tuple, Callable
from pathlib import Path 
from skimage.measure import marching_cubes
import re

"""
Convert a strut-based or implicit cell definition to a volumetric mesh using gmsh.
This module provides classes for generating 3D cell structures (strut-based or TPMS-based)
and exporting them as volumetric meshes suitable for simulation or manufacturing.
"""

EPS = 1e-3 

occ = gmsh.model.occ   # short write
geo = gmsh.model.geo   # short write

#region Helper functions
def save_next_cell_mesh(save_base_dir: Path, gmsh_model, prefix="cell", ext=".msh"):
    """
    Save the next available mesh file in the specified directory, using an incrementing index.

    Args:
        save_base_dir (Path): Directory to save mesh files.
        gmsh_model: The gmsh model to save.
        prefix (str): Filename prefix.
        ext (str): File extension.

    Returns:
        str: The path to the saved mesh file.
    """
    save_base_dir = Path(save_base_dir)
    save_base_dir.mkdir(parents=True, exist_ok=True)
    file_name = f"{prefix}_{i}{ext}"
    file_path = str(save_base_dir / file_name)
    # pattern to match files like cell_1.msh, cell_12.mesh (case-insensitive ext)
    pat = re.compile(rf'^{re.escape(prefix)}_(\d+)\{re.escape(ext)}$', flags=re.IGNORECASE)

    existing_idxs = set()
    for fn in os.listdir(save_base_dir):
        m = pat.match(fn)
        if m:
            try:
                existing_idxs.add(int(m.group(1)))
            except ValueError:
                pass
     # find smallest positive integer not in existing_idxs
    i = max(existing_idxs) + 1 if existing_idxs else 1
    try:
        # common gmsh Python API:
        gmsh.write(file_path)
    except Exception:
        # fallback: try gmsh.model.mesh.write or model.save if available
        if hasattr(gmsh, "model") and hasattr(gmsh.model, "mesh") and hasattr(gmsh.model.mesh, "write"):
            gmsh.model.mesh.write(file_path)
        elif hasattr(gmsh, "save"):
            gmsh.save(file_path, ignore_discard=False, ignore_expires=False)
        else:
            raise

    return file_path

#endregion

class StrutCell(BaseCell):
    def __init__(self,
                 domain : Domain,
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
            domain: Domain = None, 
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
            file_name = get_next_filename(save_base_dir, "cell", ".msh")
        file_path = str(save_base_dir / file_name)
        
        tags = [dimTag[1] for dimTag in vol_res]
        metadata = self._generate_mesh(tags, domain, file_path=file_path, mesh_size=mesh_size, enforce_periodic=True)
        
        return file_path, metadata
    
class TPMSCell(BaseCell):
    def __init__(self,
                 F: Callable,
                 resolution=64,
                 **kwargs):
        """
        TPMS cell definition.

        The default domain to create the TPMS cell is [0, 2*pi] in each direction.
        The cell geometry is built from the 0-level set of F.

        Args:
            F (Callable): Implicit function F(X, Y, Z, ...) defining the surface.
            resolution (int): Number of grid points per axis.
            **kwargs: Additional parameters for F.
        """
        domain = Domain(
            [0, 0, 0, 2*np.pi, 2*np.pi, 2*np.pi]
        )
        super().__init__(domain=domain)
        self.resolution = resolution
        self.F = F   # cell function 
        self.other_params = kwargs
        
        # the cell geometry is built from the 0-level set of F, 
        # and the range is always [0, 2*pi] in each direction  
        
    def create(self, 
               domain: Domain=None,
               mesh_size: float = None,
               file_name: str = None,
        ) -> Tuple[str, dict]:
        """
        Create mesh for the TPMS cell definition.

        Args:
            domain (Domain, optional): Target domain for the cell. Defaults to self.domain.
            mesh_size (float, optional): Mesh size for gmsh.
            file_name (str, optional): Output mesh filename.

        Returns:
            Tuple[str, dict]: (mesh file path, mesh metadata)
        """
        if domain is None: 
            domain = self.domain
        
        # ----------- create scalar field -------------
        X, Y, Z = self.domain.meshgrid(self.resolution)
        mat_value = self.F(X, Y, Z, **self.other_params)
        
        # ----------- extract isosurface using marching cubes -------------
        grid_spacing = self.domain.deltas / (self.resolution - 1) 
        
        # Extract 0-level isosurface
        verts, faces, normals, values = marching_cubes(mat_value, level=0.0, spacing=grid_spacing)
        
        # Offset vertices to domain origin
        verts += self.domain.cornors[0]
        
        # Scale to target domain if different
        if domain != self.domain:
            scale_factor = (domain.cornors[1] - domain.cornors[0]) / (self.domain.cornors[1] - self.domain.cornors[0])
            verts = (verts - self.domain.cornors[0]) * scale_factor + domain.cornors[0]
        
        # ----------- import surface into gmsh -------------
        gmsh.model.add("tpms_model")
        
        # Add vertices
        vertex_tags = []
        for v in verts:
            tag = occ.addPoint(v[0], v[1], v[2])
            vertex_tags.append(tag)
        
        # Add triangular faces
        surface_loop_tags = []
        for face in faces:
            # Create lines for triangle edges
            line_tags = []
            for i in range(3):
                p1 = vertex_tags[face[i]]
                p2 = vertex_tags[face[(i+1)%3]]
                line_tag = occ.addLine(p1, p2)
                line_tags.append(line_tag)
            
            # Create curve loop and surface
            curve_loop = occ.addCurveLoop(line_tags)
            surf_tag = occ.addPlaneSurface([curve_loop])
            surface_loop_tags.append(surf_tag)
        
        occ.synchronize()
        
        # Create surface loop and volume from all surfaces
        if len(surface_loop_tags) > 0:
            surf_loop = occ.addSurfaceLoop(surface_loop_tags)
            vol_tag = occ.addVolume([surf_loop])
            occ.synchronize()
        
        # Intersect with bounding box if needed
        p0, p1 = domain.cornors
        bnd_box = occ.addBox(*p0, *(p1-p0))
        occ.synchronize()
        
        vol_res, _ = occ.intersect([(3, vol_tag)], [(3, bnd_box)])
        occ.removeAllDuplicates()
        occ.synchronize()
        
        # ----------- generate mesh -------------
        save_base_dir = Path(__file__).parent / "data" / "tpms_cells"
        if file_name is None:
            file_name = get_next_filename(save_base_dir, "tpms", ".msh")
        file_path = str(save_base_dir / file_name)
        
        tags = [dimTag[1] for dimTag in vol_res]
        metadata = self._generate_mesh(tags, domain, file_path=file_path, mesh_size=mesh_size, enforce_periodic=True)
        
        return file_path, metadata
    
class ImplicitCell(BaseCell):
    def __init__(self, domain:Domain, sdf: np.array):
        """
        Create cell mesh by signed distance field (SDF) array.

        Args:
            domain (Domain): The spatial domain for the cell.
            sdf (np.array): Signed distance field array.
        """
           
        grid_length = 2 * np.pi / (self.resolution - 1) 
        spacing = (grid_length, grid_length, grid_length) 
        
        pass



