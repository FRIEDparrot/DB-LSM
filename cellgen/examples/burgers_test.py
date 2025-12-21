from firedrake import (
    FunctionSpace, IntervalMesh, SpatialCoordinate,
    VectorFunctionSpace, UnitSquareMesh, 
    TrialFunction, TestFunction, Function, as_vector, dot,
    grad, dx, inner, solve, exp, Constant, project, pi, sin, nabla_grad,
)
from firedrake.output import VTKFile


def main():
    n = 50
    mesh = UnitSquareMesh(n, n)
    x, y = SpatialCoordinate(mesh)
    V = VectorFunctionSpace(mesh, "CG", 2)  # 2nd order continuous Galerkin space
        
    nu = 0.0001  # viscosity
    u = Function(V, name="u")
    v = TestFunction(V)
    
    # create named Functions and reuse the solution Function across time steps 
    u_old = Function(V, name="u")
    u_old.interpolate(as_vector([sin(pi * x), 0]))
    u.assign(u_old)
    
    # solve by time stamp 
    t = 0.0
    dt = 0.03
    t_end = 0.5
    
    outfile = VTKFile("burgers_solu.pvd")
    outfile.write(u)
    
    # variational forms (linearised / semi-implicit scheme) 
    F = inner((u -u_old)/dt, v) * dx + inner(dot(u, nabla_grad(u)), v) * dx + nu * inner(grad(u), grad(v)) * dx  
    
    while t < t_end :
        print("solving step for time", t)
        solve(F==0, u)
        u_old.assign(u)
        t = t + dt
        outfile.write(u)
        
    print("Simulation Complete")
    
if __name__ == "__main__":
    main()
