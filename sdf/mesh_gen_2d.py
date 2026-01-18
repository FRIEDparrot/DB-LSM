import gmsh   
from gmsh import occ 

class StrutCell2d:
    def __init__(self, points, grid):
        self.points = points
        self.grid = grid
    
    def create_model_beam(self, offset: tuple=(0. ,0. ), filename: str="cell2d.msh", mesh_size: float=0.02):
        """
        Create 2D beam lattice geometry and mesh it using gmsh using beam element 
        """
        points = self.points
        grid = self.grid
        gmsh.model.add("2D_cell_connection")
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        points_list = []
        for i, p in enumerate(points):
            pnt = occ.addPoint(p[0] + offset[0], p[1]+offset[1], 0, mesh_size)
            points_list.append(pnt)
            
        line_list = []
        for i, line in enumerate(grid):
            # create lines between points
            l = occ.addLine(int(line[0]+1), int(line[1]+1))
            line_list.append(l)
            
        # mesh the geometry
        occ.synchronize()
        
        gmsh.model.addPhysicalGroup(0, points_list, 1)
        gmsh.model.addPhysicalGroup(1, line_list, 2)
        gmsh.model.mesh.generate(2) 
        
        print("Curve entities:", gmsh.model.getEntities(1))
        gmsh.write(filename) 