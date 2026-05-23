import warnings
import numpy as np
import gmsh
from typing import Tuple, List
import os

from .base_cell import BaseCell, CellSectionType
from ..utils.region import Region, transform_region_points

"""
Convert a strut-based or implicit cell definition to a volumetric mesh using gmsh.
This module provides classes for generating 3D cell structures (strut-based or TPMS-based)
and exporting them as volumetric meshes suitable for simulation or manufacturing.

NOTE : We can use microgen instead to 
        generate the 3D cell as CAD format and make mesh, 
        it also has various strut cross-section types.
"""

occ = gmsh.model.occ   # short write
geo = gmsh.model.geo   # short write

def _normalize_resolution(resolution, dim: int) -> Tuple[int, ...]:
    if isinstance(resolution, int):
        res = (resolution,) * dim
    else:
        res = tuple(resolution)
    if len(res) < dim:
        raise ValueError(f"Resolution must have at least {dim} entries, got {len(res)}.")
    if len(res) > dim:
        res = res[:dim]
    return res

def _grid_points(region: Region,
                 resolution: Tuple[int, ...],
                 nodal: bool) -> Tuple[Tuple[int, ...], np.ndarray, np.ndarray]:
    if region.dim == 2:
        nx, ny = resolution
        if nodal:
            xs = np.linspace(region.xmin, region.xmax, nx + 1)
            ys = np.linspace(region.ymin, region.ymax, ny + 1)
        else:
            x_edges = np.linspace(region.xmin, region.xmax, nx + 1)
            y_edges = np.linspace(region.ymin, region.ymax, ny + 1)
            xs = 0.5 * (x_edges[:-1] + x_edges[1:])
            ys = 0.5 * (y_edges[:-1] + y_edges[1:])
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        coords = np.stack([X, Y], axis=-1)
        points = coords.reshape(-1, 2)
        return X.shape, points, coords
    nx, ny, nz = resolution
    if nodal:
        xs = np.linspace(region.xmin, region.xmax, nx + 1)
        ys = np.linspace(region.ymin, region.ymax, ny + 1)
        zs = np.linspace(region.zmin, region.zmax, nz + 1)
    else:
        x_edges = np.linspace(region.xmin, region.xmax, nx + 1)
        y_edges = np.linspace(region.ymin, region.ymax, ny + 1)
        z_edges = np.linspace(region.zmin, region.zmax, nz + 1)
        xs = 0.5 * (x_edges[:-1] + x_edges[1:])
        ys = 0.5 * (y_edges[:-1] + y_edges[1:])
        zs = 0.5 * (z_edges[:-1] + z_edges[1:])
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.stack([X, Y, Z], axis=-1)
    points = coords.reshape(-1, 3)
    return X.shape, points, coords

def capsule_strut_sdf(query_points: np.ndarray, p0: np.ndarray, p1: np.ndarray, radius: float) -> np.ndarray:
    v = p1 - p0
    vv = float(np.dot(v, v))
    if vv < 1e-12:
        return np.linalg.norm(query_points - p0, axis=1) - radius
    t = np.dot(query_points - p0, v) / vv
    t = np.clip(t, 0.0, 1.0)
    closest = p0 + t[:, None] * v
    dist = np.linalg.norm(query_points - closest, axis=1)
    return dist - radius

def strut_sdf_grid(points: np.ndarray,
                   grid: np.ndarray,
                   diameters: np.ndarray,
                   region: Region,
                   resolution: Tuple[int, ...],
                   nodal: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    r"""
    Compute the signed distance field for the union of struts.

    The SDF is negative inside the strut volume and positive outside.
    """
    resolution = _normalize_resolution(resolution, region.dim)
    grid_shape, query_points, coords = _grid_points(region, resolution, nodal)
    sdf = np.full(query_points.shape[0], np.inf, dtype=float)
    for idx, (i, j) in enumerate(grid):
        radius = float(diameters[idx]) / 2.0
        sdf_strut = capsule_strut_sdf(query_points, points[i].astype(float), points[j].astype(float), radius)
        sdf = np.minimum(sdf, sdf_strut)
    return sdf.reshape(grid_shape), coords

class StrutCell(BaseCell):
    """
    Class for generating 3D strut-based cell structures.
    
    Allowing both strut + diameter representation and mesh representation of the cell.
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
        super().__init__(region=region, gdim=region.dim) 
        self.dim = region.dim
        self.points = points
        self.grid = grid
        self.check_valid_strut()
    
    def check_valid_strut(self):
        points = self.points
        grid = self.grid
        dim = self.dim
        assert (points.ndim == 2 or  points.ndim == 3) and points.shape[1] == dim, "Points must be 2D or 3D coordinates"
        assert (grid.ndim == 2 or grid.ndim == 3) and grid.shape[1] == 2, "Grid must be 2D or 3D indices"
        assert np.all(np.sort(np.unique(grid.reshape(-1))) == np.arange(len(points))), \
            "Invalid grid, some points are floating or out of range"
        assert len(np.unique(grid, axis=0)) == len(grid), \
            "Invalid grid, some connections are duplicated"
    
    def create(self,
            region: Region,
            diameters: float | List[float],
            section: CellSectionType = CellSectionType.CIRCLE,
            mesh_size: float = None,
            file_name: str = None,
            add_vertex: bool = True,
        ) ->  Tuple[str, dict]:
        """
        Build the mesh of the strut cell geometry  and return the mesh file path and metadata.

        Args:
            region (Region, optional): Target domain for the cell. Defaults to self.domain.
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
        
        diameters = np.full(len(self.grid), diameters) if isinstance(diameters, (int, float)) else np.array(diameters)
        assert len(diameters) == len(self.grid), "diameters length should match grid length"

        if self.dim == 2:
            if section != CellSectionType.CIRCLE:
                warnings.warn("Only CIRCLE section is supported in 2D strut cell, switching to CIRCLE SECTION.")
            return self._create_2d(
                region=region,
                diameters=diameters,
                mesh_size=mesh_size,
                file_name=file_name,
                add_vertex=add_vertex,
            )
        elif self.dim == 3: 
            return self._create_3d(
                region=region,
                diameters=diameters,
                section=section,
                mesh_size=mesh_size,
                file_name=file_name,
                add_vertex=add_vertex,
            )
        else:
            raise ValueError("StrutCell only supports 2D or 3D generation.")
    
    def create_strut(
        self,
        region: Region,
        mesh_size: float = None,
        file_name: str = "truss_structure.msh"
    ):
        """
        Create a truss structure based on the strut cell definition. 
        
        No need on diameter, just create lines between points. 
        """
        self.initialize_gmsh()
        gmsh.model.add("Truss")   # add a new model  
        points = transform_region_points(self.points, self.region, region)
        
        if self.dim == 2:
            points = np.hstack([points, np.zeros((points.shape[0], 1))])  # add z=0 for 2D points
        
        for i, j in self.grid : 
            start = points[i].astype(float)
            vec   = (points[j] - points[i]).astype(float)
            p_start = occ.addPoint(*start)
            p_end   = occ.addPoint(*(start + vec))
            occ.addLine(p_start, p_end) 
                
        occ.synchronize()

        all_lines = occ.getEntities(dim=1) # get all line tags 
        tags = [dimTag[1] for dimTag in all_lines]        
        metadata = self._generate_mesh(
            tags, self.region, 
            file_path=file_name, 
            mesh_size=mesh_size, 
            enforce_periodic=False,
            cell_dim=1,  # generate  a 1D  lattice structure
        )
        file_path = os.path.abspath(file_name)
        return file_path, metadata
        
    def _create_2d(
        self,
        region: Region,
        diameters: np.ndarray,
        mesh_size: float = None,
        file_name: str = None,
        add_vertex:  bool = True,
    ):
        """
        Create 2D strut cell mesh with rectangular cross-section.
        """
        self.initialize_gmsh()
        gmsh.model.add("Cell2D")   # add a new model
        object_faces = []  # list of (self.dim, tag) to record the face
        
        if mesh_size is None:
            mesh_size = min(diameters) / 2.0
        
        # transform the points into the region to be created
        points = transform_region_points(self.points, self.region, region)
        
        # Create struts as rectangles
        for idx, (i, j) in enumerate(self.grid):
            d = diameters[idx]
            p_i, p_j = points[i].astype(float), points[j].astype(float)
            
            # Vector from i to j
            vec = p_j - p_i
            length = np.linalg.norm(vec)
            
            if length < 1e-10:
                warnings.warn(f"Skipping strut {i}-{j}: zero length")
                continue
            
            # Angle of rotation
            angle = np.arctan2(vec[1], vec[0])
            
            # Create rectangle centered at origin: [-d/2, d/2] x [0, length]
            # This way the rectangle extends from (0,0) along +x direction
            rect_tag = occ.addRectangle(
                x=0,      # Center horizontally
                y=-d/2,         # Start at origin
                z=0,            # z is always 0 for 2D
                dx=length,      # Width (thickness)
                dy=d            # Length along the strut
            )
            
            # Rotate around z-axis (perpendicular to 2D plane)
            occ.rotate(
                [(2, rect_tag)],
                x=0, y=0, z=0,  # Rotation center
                ax=0, ay=0, az=1,  # Rotation axis (z-axis)
                angle=angle
            )
            
            # Translate to starting point
            occ.translate(
                [(2, rect_tag)],
                dx=p_i[0],
                dy=p_i[1],
                dz=0
            )
            
            object_faces.append((2, rect_tag))
        
        occ.synchronize()
        
        if add_vertex : 
            vertex_diameter = max(diameters)
            r = vertex_diameter/2 
            vertices_tag = [occ.addDisk(*p, 0, r, r) for p in self.points]
            
            for v_tag in vertices_tag:
                object_faces.append((2, v_tag))
        
        occ.synchronize()
        
        # Fuse all faces
        if len(object_faces) > 0:
            fused, _ = occ.fuse(
                object_faces[0:1],
                object_faces[1:],
                tag=-1,
                removeObject=True,
                removeTool=True
            )
        else:
            raise ValueError("No geometry created") 
        
        occ.synchronize()
        
        p0, p1 = region.corners
        bnd_box = occ.addRectangle(*p0, 0, *(p1 - p0))  # add a unit square as boundary box -> return tag 1
        occ.synchronize()
        
        face_res, _ = occ.intersect(
            fused,
            [(2, bnd_box)]
        )
        occ.removeAllDuplicates()  # remove duplicates
        occ.synchronize()
        
        # Extract tags from result
        tags = [dimTag[1] for dimTag in face_res]
        
        if file_name is None:
            file_name = f"strut_cell_2d_{region.deltas[0]:.3f}_{region.deltas[1]:.3f}.msh"
        
        metadata = self._generate_mesh(
            tags,
            region,
            file_path=file_name,
            mesh_size=mesh_size,
            enforce_periodic=True
        )
        
        file_path = os.path.abspath(file_name)
        return file_path, metadata
            
    def _create_3d(
        self,
        region: Region,
        diameters: np.ndarray,
        section: CellSectionType,
        mesh_size: float = None,
        file_name: str = None,
        add_vertex:  bool = True,
    ):
        """
        Create 3D strut cell mesh with given cross-section.
        
        Args:
            region (Region): Target region for the creation of the cell.
            diameters (np.ndarray): Array of diameters for each strut.
            section (CellSectionType): Cross-section type of struts.
            mesh_size (float, optional): Mesh size for gmsh. Defaults to r/2.
            file_name (str, optional): Output mesh filename. If None, auto-generated.
            add_vertex (bool, optional): Whether to add spheres at vertices.
        """
        self.initialize_gmsh()
        gmsh.model.add("Cell3D")   # add a new model
        object_volumes = []  # list of (self.dim, tag) to record the volume tags
        if mesh_size is None:
            mesh_size = min(diameters) / 2.0 

        # transform the points into the region to be created
        points = transform_region_points(self.points, self.region, region)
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
        else:
            raise ValueError("No geometry created")
        occ.synchronize()
        
        p0, p1 = region.corners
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
            file_name = f"strut_cell_{region.deltas[0]:.3f}_{region.deltas[1]:.3f}_{region.deltas[2]:.3f}.msh"
        metadata = self._generate_mesh(tags, region, file_path=file_name, mesh_size=mesh_size, enforce_periodic=True)
        file_path = os.path.abspath(file_name)
        return file_path, metadata

    def _check_build_params(
        self,
        resolution: int|Tuple[int, ...],
        diameters,
        section_type: CellSectionType,
    ) -> tuple[tuple[int,...], np.ndarray]:
        resolution = np.full(self.dim, resolution) if isinstance(resolution, int) else np.array(resolution)
        assert len(resolution) == self.dim, f"resolution length should match dim, got {len(resolution)} and {self.dim}"
        diameters: np.ndarray = np.full(len(self.grid), diameters) if (
            isinstance(diameters, (int, float))) else np.array(diameters)
        assert len(diameters) == len(self.grid), "diameters length should match grid length"
        if section_type != CellSectionType.CIRCLE:
            raise NotImplementedError("Only CIRCLE section is supported for strut SDF generation.")
        return tuple(resolution), diameters

    def to_binary(
        self,
        diameter: int | float | np.ndarray,
        section: CellSectionType,
        resolution: int|Tuple[int, ...],
    ) :
        resolution_new, diameter = self._check_build_params(resolution, diameter, section)
        sdf, coords = strut_sdf_grid(self.points, self.grid, diameter, self.region, resolution_new, nodal=False)
        return (sdf <= 0.0).astype(float), coords

    def to_lsf(
        self,
        diameter: int | float | np.ndarray,
        section: CellSectionType,
        resolution: int | Tuple[int, ...],
    ):
        """
        Levelset function is
        :param diameter:
        :param section:
        :param resolution:
        :return:
        """
        resolution, diameter = self._check_build_params(resolution, diameter, section)
        sdf, coords = strut_sdf_grid(self.points, self.grid, diameter, self.region, resolution, nodal=True)
        return -sdf, coords


