import os 
import sys
import gmsh
import numpy as np 
import firedrake as fd
from firedrake import (
    VTKFile, 
    FunctionSpace,
)
import firedrake.adjoint  as fa
from cellgen.core.material import MaterialProperty
from cellgen.core.mechanical import (
    strain, strain_energy, stress, mises_stress, mises_strain
)
os.chdir(os.path.dirname(os.path.abspath(__file__)))

r"""
Simple FEM analysis example using Firedrake.
"""

EPS = 1e-5

def bottom_face(bnd_box):
    # [xmin, ymin, zmin, xmax, ymax, zmax]
    return np.isclose(0, bnd_box[2], atol=EPS) and np.isclose(0, bnd_box[5], atol=EPS)

def top_face(bnd_box, zmax=1.0):
    return np.isclose(zmax, bnd_box[2], atol=EPS) and np.isclose(zmax, bnd_box[5], atol=EPS)

def build_mesh(save_path=None) -> tuple[str, dict]:
    width, height, depth = 0.1, 0.3, 1.0  # Dimensions of the block  
    elx, ely, elz = 5, 10, 25  # Number of elements in each direction
    
    gmsh.initialize()
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    model = gmsh.model
    mesh = model.mesh
    occ = gmsh.model.occ  
    
    model.add("CanteverBeam") 
    vol = occ.add_box(0, 0, 0, width, height, depth, tag=1)
    occ.synchronize() 
    
    surfaces = model.getEntities(dim=2)
    faces_set = {
        "bottom": [],
        "top": [],
        "side": [],
    }
    face_phys = {}
    # locate the faces 
    for dim, tag in surfaces:
        bnd_box = model.getBoundingBox(dim, tag)
        if bottom_face(bnd_box):
            faces_set["bottom"].append((dim, tag))
        elif top_face(bnd_box, depth):
            faces_set["top"].append((dim, tag))
        else:
            faces_set["side"].append((dim, tag)) 
    
    # use transfinite meshing to transfinite the edges 
    for dim, tag in model.getEntities(1):
        xmin, ymin, zmin, xmax, ymax, zmax = model.getBoundingBox(dim, tag)
        if np.isclose(xmax - xmin, width):
            mesh.setTransfiniteCurve(tag, elx + 1)
        elif np.isclose(ymax - ymin, height):
            mesh.setTransfiniteCurve(tag, ely + 1)
        elif np.isclose(zmax - zmin, depth):
            mesh.setTransfiniteCurve(tag, elz + 1) 
            
    # -------------------------------
    # Transfinite surfaces
    # -------------------------------
    for dim, tag in model.getEntities(2):
        mesh.setTransfiniteSurface(tag)
        mesh.setRecombine(2, tag) 
        mesh.setSmoothing(2, tag, 10)
        
    # -------------------------------
    # Transfinite volume
    # -------------------------------
    mesh.setTransfiniteVolume(vol)
    mesh.setRecombine(3, vol)
    
    volume_phys = model.addPhysicalGroup(3, [vol], -1, name="volume")
    
    for name, faces in faces_set.items():
        tags = [t for (_, t) in faces]
        if tags:
            face_phys[name] = model.addPhysicalGroup(2, tags, -1, name=name)
    
    # Generate the mesh  
    mesh.generate(3)
    saved_path = os.path.abspath(save_path or "cantilever_beam.msh")
    gmsh.write(saved_path)
    gmsh.finalize()
    return os.path.abspath(saved_path), face_phys

def solve_cantever_beam():
    E, nu = 200e9, 0.3   # Steel properties
    mat = MaterialProperty(E=E, nu=nu)
    elastic_props = mat.get_elastic_properties()
    mu, lmbda = elastic_props["mu"], elastic_props["lambda_"] 

    # create the mesh and function space
    mesh_path, face_phys = build_mesh()
    mesh = fd.Mesh(mesh_path)
    VS = FunctionSpace(mesh, "CG", 1)    # create a scalar function space 
    VU = fd.VectorFunctionSpace(mesh, "CG", 2)
    
    # Fix the displcement at z=0 face using the extruded mesh marker
    bottom_marker = face_phys.get("bottom")
    top_marker = face_phys.get("top")
    bc = fd.DirichletBC(VU, fd.Constant((0.0, 0.0, 0.0)), bottom_marker)
    
    # downward traction in -y direction (now also consider it's a body force) 
    F_s = fd.as_vector((0.0, -1000, 0.0))     # this becomes an acceleration (\rho g)
    traction = fd.Constant(F_s, name="body force")
        
    u = fd.TrialFunction(VU)  # Displacement field
    v = fd.TestFunction(VU)  # Test function 
    
    sigma = stress(mu=mu, lmbda=lmbda, u=u)  # Stress tensor 
    
    # nabla \cdot v = eps = sym(\nabla(v)) 
    a = fd.inner(sigma, fd.grad(v)) * fd.dx
    L = fd.dot(traction, v) * fd.ds(top_marker)  # Traction applied on the top face 
    
    u_sol = fd.Function(VU, name="Displacement") 
    
    # the elastic problem is a linear problem, 
    fd.solve(a == L, u_sol, bcs=[bc])
    
    # Calculate stress tensor from solution
    sigma_sol = stress(mu, lmbda, u_sol)
    
    # ================ Save results to VTK files ==================  
    # Save displacement to one VTK file
    vtkfile_disp = VTKFile("results_displacement.pvd")
    vtkfile_disp.write(u_sol)
    
    # Save stress and strain fields to another VTK file
    vtkfile_stress = VTKFile("results_stress.pvd")
    vtkfile_strain = VTKFile("results_strain.pvd")
    
    # Project von Mises stress and strain to Function objects
    von_mises_stress_expr = mises_stress(sigma_sol)
    von_mises_strain_expr = mises_strain(strain(u_sol))
    
    von_mises_stress_func = fd.Function(VS, name="Stress(Mises)")
    von_mises_strain_func = fd.Function(VS, name="Strain(Mises)")
    
    von_mises_stress_func.interpolate(von_mises_stress_expr)
    von_mises_strain_func.interpolate(von_mises_strain_expr)
    
    vtkfile_stress.write(von_mises_stress_func)
    vtkfile_strain.write(von_mises_strain_func)
    
    print("FEM analysis completed. Results saved to results_displacement.pvd and results_stress_strain.pvd")
    
    TS = fd.TensorFunctionSpace(mesh, "CG", 1)
    sigma_func = fd.Function(TS, name="Stress")

    sigma_func.interpolate(sigma_sol)

    vtkfile = fd.VTKFile("stress_tensor.pvd")
    vtkfile.write(sigma_func)
    

def main():
    solve_cantever_beam()    

if __name__ == "__main__":
    main()
