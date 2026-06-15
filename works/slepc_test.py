import sys
import petsc4py
import slepc4py
petsc4py.init(sys.argv)
slepc4py.init(sys.argv)

from petsc4py import PETSc
from slepc4py import SLEPc

# Build a matrix and solve an eigenproblem
opts = PETSc.Options()
n = opts.getInt("n", 30)
print(n)

A = PETSc.Mat().create()
A.setSizes([n, n])
A.setFromOptions()

# set a tridiagonal matrix with 2 on the diagonal and -1 on the off-diagonals
start, end = A.getOwnershipRange()
if start == 0:
    A.setValue(0, 0, 2.0)
    A.setValue(0, 1, -1.0)  
    A.setValue(0, end-1, -1.0)
    
    A.setValue(end-1, end-1, 2.0)
    A.setValue(end-1, end-2, -1.0)
    A.setValue(end-1, 0, -1.0)

    for i in range(max(1, start), min(end, n-1)):
        A.setValue(i, i-1, -1.0)
        A.setValue(i, i, 2.0)
        A.setValue(i, i+1, -1.0)

A.assemble() 
E = SLEPc.EPS().create()
E.setOperators(A)
E.setProblemType(SLEPc.EPS.ProblemType.HEP) # Hermitian eigenvalue problem 
# history = []
# def monitor(eps, its, nconv, eig, err):
#     if nconv<len(err): history.append(err[nconv])
E.setFromOptions()
E.solve()

its = E.getIterationNumber()
print("Number of iterations: ", its)

eps_type = E.getType()
print("Solution method: ", eps_type)  

nev, ncv, mpd = E.getDimensions()
print( "Number of requested eigenvalues: ",  nev )

tol, maxit = E.getTolerances()
print(f"Stopping condition: tol={tol}, maxit={maxit}")

nconv = E.getConverged() 
print("Number of converged eigenpairs: ", nconv) 

v, _ = A.getVecs() 
for i in range(nconv):
    k = E.getEigenpair(i, v)
    err = E.computeError(i)
    print(f"Eigenvalue {i}: {k}, error: {err}") 