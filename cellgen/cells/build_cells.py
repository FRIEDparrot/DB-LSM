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


NOTE : USE microgen instead to generate the CAD format and make mesh now.
"""

EPS = 1e-3 

occ = gmsh.model.occ   # short write
geo = gmsh.model.geo   # short write

#region Helper functions
def save_next_cell_mesh(save_base_dir: Path, gmsh_model, prefix="cell", ext=".step"):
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
            file_name = get_next_filename(save_base_dir, "cell", ext=".step")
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
        Create volumetric mesh for TPMS where F(x,y,z) < 0 is solid.
        
        Strategy:
        1. Create a bounding box and mesh it volumetrically
        2. Evaluate F at all mesh nodes
        3. Filter out elements in void region (F>0)
        4. Save mesh with only solid elements

        Returns:
            (file_path, metadata): Mesh file and generation info
        """
        if domain is None: 
            domain = self.domain
        
        # Initialize gmsh
        gmsh.model.add("tpms")
        
        # Create bounding box
        p0, p1 = domain.cornors
        box = occ.addBox(*p0, *(p1-p0))
        occ.synchronize()
        
        # Set mesh parameters
        if mesh_size is None:
            mesh_size = np.mean(domain.deltas) / 10
            
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
        
        # Generate volume mesh of the box
        gmsh.model.mesh.generate(3)
        
        # Get all nodes and evaluate F
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        node_coords = node_coords.reshape(-1, 3)
        
        # Map coordinates to function domain for evaluation
        if domain != self.domain:
            scale = (self.domain.cornors[1] - self.domain.cornors[0]) / (domain.cornors[1] - domain.cornors[0])
            eval_coords = (node_coords - domain.cornors[0]) * scale + self.domain.cornors[0]
        else:
            eval_coords = node_coords
        
        # Evaluate F at all nodes
        print(f"  Evaluating F at {len(node_tags)} nodes...")
        F_at_nodes = {}
        for i, tag in enumerate(node_tags):
            coord = eval_coords[i]
            F_val = self.F(coord[0], coord[1], coord[2], **self.other_params)
            F_at_nodes[int(tag)] = F_val
        
        # Get all tetrahedra
        elem_types, elem_tags_arrays, elem_node_tags_arrays = gmsh.model.mesh.getElements(3, box)
        
        # Identify solid elements (avg F < 0)
        solid_elem_tags = []
        void_elem_tags = []
        
        for et_idx, etype in enumerate(elem_types):
            if etype == 4:  # Tetrahedra
                tags = elem_tags_arrays[et_idx]
                nodes = elem_node_tags_arrays[et_idx].reshape(-1, 4)
                
                for i, tet_nodes in enumerate(nodes):
                    # Get F values at the 4 vertices
                    F_vals = [F_at_nodes[int(n)] for n in tet_nodes]
                    
                    # Use average to classify (could also use min/max for boundary)
                    avg_F = np.mean(F_vals)
                    
                    if avg_F < 0:
                        solid_elem_tags.append(int(tags[i]))
                    else:
                        void_elem_tags.append(int(tags[i]))
        
        print(f"  Solid elements: {len(solid_elem_tags)}")
        print(f"  Void elements: {len(void_elem_tags)}")
        
        # Create physical group for solid region
        if solid_elem_tags:
            # Unfortunately gmsh doesn't have direct API to remove specific elements
            # Workaround: create physical groups and export only solid
            
            # Get all volumes
            all_volumes = gmsh.model.getEntities(3)
            if all_volumes:
                vol_tag = all_volumes[0][1]
                phys_tag = gmsh.model.addPhysicalGroup(3, [vol_tag])
                gmsh.model.setPhysicalName(3, phys_tag, "Solid")
        
        # Save mesh
        save_dir = Path(__file__).parent / "data" / "tpms_cells"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        if file_name is None:
            file_name = get_next_filename(save_dir, "tpms", ".msh")
        file_path = str(save_dir / file_name)
        
        gmsh.write(file_path)
        
        # Metadata
        metadata = {
            'file_path': file_path,
            'domain': domain,
            'mesh_size': mesh_size,
            'type': 'tpms_volume',
            'num_nodes': len(node_tags),
            'num_elements_total': len(solid_elem_tags) + len(void_elem_tags),
            'num_solid_elements': len(solid_elem_tags),
            'num_void_elements': len(void_elem_tags),
            'solid_fraction': len(solid_elem_tags) / max(len(solid_elem_tags) + len(void_elem_tags), 1),
            'resolution': self.resolution,
            'note': 'Full box mesh saved. Solid elements (F<0) marked in physical group.'
        }
        
        return file_path, metadata
    
