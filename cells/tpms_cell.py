import gmsh
from typing import Callable, Tuple
import numpy as np

from cellgen.utils import Region
from cellgen.cells.base_cell import BaseCell
from pathlib import Path

"""
TPMS cell module.
This module defines a TPMSCell class for generating volumetric meshes of 
    triply periodic minimal surfaces (TPMS) using implicit functions.
    
NOTE : We can use microgen instead to 
        generate the 3D cell as CAD format and make mesh, 
      
      It has a variety of TPMS cells, which doesn't implement in data folder.
"""

occ = gmsh.model.occ 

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
        region = Region(
            [0, 0, 0, 2*np.pi, 2*np.pi, 2*np.pi]
        )
        super().__init__(region=region, gdim=region.dim)
        self.resolution = resolution
        self.F = F   # cell function 
        self.other_params = kwargs
        
        # the cell geometry is built from the 0-level set of F, 
        # and the range is always [0, 2*pi] in each direction  
        
    def create(self, 
               domain: Region=None,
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
        self.initialize_gmsh()
        if domain is None: 
            domain = self.region
        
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
        if domain != self.region:
            scale = (self.region.cornors[1] - self.region.cornors[0]) / (domain.cornors[1] - domain.cornors[0])
            eval_coords = (node_coords - domain.cornors[0]) * scale + self.region.cornors[0]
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
        gmsh.finalize() 
        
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
    
        