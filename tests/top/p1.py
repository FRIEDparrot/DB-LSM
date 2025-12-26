# -*- coding: utf-8 -*-
from firedrake import *
from petsc4py import PETSc
from mpi4py import MPI
import numpy as np
from firedrake import Function 

class SmecticProblem(object):
    def mesh(self):

        baseN = 30
        base = UnitSquareMesh(3*baseN, baseN, quadrilateral=True)
        base.coordinates.dat.data[:,0] -= 0.5

        return base

    def function_space(self, mesh):
        U = FunctionSpace(mesh, "CG", 3)
        V = VectorFunctionSpace(mesh, "CG", 2, dim=2)
        Z  = MixedFunctionSpace([U, V])

        print("Z.dim(): %s %s" % (Z.dim(), [Z.sub(i).dim() for i in range(2)]))

        # Data for enforcing periodic boundary conditions
        # Function to track relation: negative to indicate slave, positive to indicate master
        masterslave = Function(Z)
        DirichletBC(Z.sub(0), -1, 1).apply(masterslave)
        DirichletBC(Z.sub(1), Constant((-1, -1)), 1).apply(masterslave)
        DirichletBC(Z.sub(0), +1, 2).apply(masterslave)
        DirichletBC(Z.sub(1), Constant((+1, +1)), 2).apply(masterslave)

        # Sign of the linear combination to take: if the value at slave dof is
        # alpha, equation to be enforced there is X[slave] + alpha * X[master] = 0
        sign = Function(Z)
        DirichletBC(Z.sub(0), -1, 1).apply(sign)  # periodic in density
        DirichletBC(Z.sub(1).sub(0), -1, 1).apply(sign)  # periodic in q1
        DirichletBC(Z.sub(1).sub(1), +1, 1).apply(sign)  # antiperiodic in q2

        # Key function. This takes in a _local mixed index_
        # and returns (relevant coordinates) + (index in bs)
        # This is used to match up master and slave dofs.
        
        # the number of locally‑owned dofs in the first block of the mixed global vector. 
        num_density = Z._ises[0].getLocalSize()   # _ises gives local sizes of subspaces
        bs = V.value_size
        coordU  = VectorFunctionSpace(mesh, "CG", 3, dim=2)
        coordV  = VectorFunctionSpace(mesh, "CG", 2, dim=2)
        X = SpatialCoordinate(mesh)
        XU = Function(coordU).interpolate(X)
        XV = Function(coordV).interpolate(X)
        def key(i):
            if i < num_density:
                # i refers to a density dof
                return (XU.dat.data_ro[i, 1], -1)
            else:
                # i refers to a director dof
                return (XV.dat.data_ro[(i - num_density) // bs, 1], (i - num_density) % bs)

        # Do allgather to swap data
        sendobj = {"master": [], "slave": []} 
        
        # get shape range of a DOF vector
        (lo, hi) = Z.dof_dset.layout_vec.getOwnershipRange()
        with masterslave.dat.vec_ro as msv:
            msarray = msv.array
            for local_mixed_idx in range(hi - lo):
                ms = msarray[local_mixed_idx]
                if ms == 0:
                    continue

                global_mixed_idx = lo + local_mixed_idx
                keydata = key(local_mixed_idx)
                if ms < 0:
                    sendobj["slave"].append((global_mixed_idx, keydata))
                else:
                    sendobj["master"].append((global_mixed_idx, keydata))

        recvobj = mesh.comm.allgather(sendobj)

        unifyobj = {}
        for entry in recvobj:
            for label in entry:
                unifyobj[label] = unifyobj.get(label, []) + entry[label]

        for label in unifyobj:
            unifyobj[label] = sorted(unifyobj[label], key=lambda x: x[1])


        for (x, y) in zip(unifyobj["slave"], unifyobj["master"]):
            #print("%s: global dofs %s %s: coordinates %s %s" % (comm.rank, x[0], y[0], x[1], y[1]), flush=True)
            assert x[1] == y[1]

        all_slave_global_mixed_indices = [x[0] for x in unifyobj["slave"]]
        all_master_global_mixed_indices = [x[0] for x in unifyobj["master"]]

        matching_indices = [(slave, master) for (slave, master) in zip(all_slave_global_mixed_indices, all_master_global_mixed_indices) if lo <= slave < hi]
        if len(matching_indices) > 0:
            my_slave_global_mixed_indices, my_master_global_mixed_indices = zip(*matching_indices)
        else:
            my_slave_global_mixed_indices, my_master_global_mixed_indices = [], []

        # Now set up the scatter from master -> slave
        Xscat = Z.dof_dset.layout_vec.duplicate()
        slaveis = PETSc.IS().createGeneral(my_slave_global_mixed_indices)
        masteris = PETSc.IS().createGeneral(my_master_global_mixed_indices)

        Xtmp = Xscat.duplicate()
        scatter = PETSc.Scatter().create(Xtmp, masteris, Xscat, slaveis)

        # Store stuff necessary for assembly
        self.sign = sign
        self.my_slave = my_slave_global_mixed_indices
        self.my_master = my_master_global_mixed_indices
        self.scatter = scatter
        self.Xscat = Xscat

        return Z

    def energy(self, z, params):
        q = params[0]
        W = params[1]
        r = params[2]
        a = Constant(-5*2)
        b = Constant(0)
        c = Constant(5*2)
        B = Constant(1e-5)
        K = Constant(0.3)
        l = Constant(30)

        s = FacetNormal(z.function_space().mesh())

        (u, d) = split(z)
        Q = as_tensor([[d[0], d[1]],
                       [d[1], -d[0]]])
        Q_bottom = as_tensor([[1/2, 0], [0, -1/2]])
        Q_vertical = as_tensor([[-1/2, 0], [0, 1/2]])
        I = as_matrix([[1,0],[0,1]])
        mat = grad(grad(u)) + q**2 * (Q+I/2) * u
        E = (
            + a/2 * u**2 * dx
            + b/3 * u**3 * dx
            + c/4 * u**4 * dx
            + B   * inner(mat, mat) * dx
            + K/2 * inner(grad(Q), grad(Q)) * dx
            - l * tr(Q*Q) * dx
            + l * dot(tr(Q*Q), tr(Q*Q)) * dx
            + W/2 * inner(Q-Q_bottom, Q-Q_bottom) * ds(3)
            + W/2 * inner(Q-Q_vertical, Q-Q_vertical) * ds(4)
            )

        return E

    def lagrangian(self, z, params):
        E = self.energy(z, params)
        return E

    def residual(self, z, params, w):
        L = self.lagrangian(z, params)
        h = avg(CellDiameter(z.function_space().mesh()))
        s = FacetNormal(z.function_space().mesh())
        (u,_) = split(z)
        (v,_) = split(w)
        F = derivative(L, z, w) + h**(-3)*inner(jump(grad(u),s), jump(grad(v),s))*dS
        return F

    def boundary_conditions(self, Z, params):
        return []

    def initial_guess(self, Z, params, n):
        # Tim's form for TFCD
        (x, y) = SpatialCoordinate(Z.mesh())
        R = Constant(1.5)
        denomy = sqrt(R**2+x**2-2*R*sqrt(x**2)+y**2)+Constant(1e-10)
        denomx = (sqrt(x**2)+Constant(1e-10)) * denomy
        nx = x*(sqrt(x**2)-R)/denomy
        ny = y/denomy
        q0 = conditional(x**2>R**2, as_vector([-1/2, 0]),
                as_vector([nx**2-1/2, nx*ny]))

        lu = {"ksp_type": "preonly",
              "pc_type": "lu",
              "mat_type": "aij"}

        z = Function(Z)
        z.sub(0).project(Constant(1.0), solver_parameters=lu)
        z.sub(1).interpolate(q0)

        return z

    def solver_parameters(self, params, task, **kwargs):
        params = {
            "snes_max_it": 1000,
            "snes_atol": 1.0e-8,
            "snes_rtol": 1.0e-8,
            "snes_monitor": None,
            "snes_linesearch_type": "l2",
            "snes_linesearch_monitor": None,
            "snes_linesearch_maxstep": 1.0,
            "snes_linesearch_damping": 1,
            "snes_converged_reason": None,
            "mat_type": "aij",
            "ksp_type": "preonly",
            "pc_type": "lu",
        }
        return params

    def save_pvd(self, z, pvd, params):
        mesh = z.function_space().mesh()
        r = params[2]

        (u, d) = z.split()
        u.rename("Density")

        #visualize the director
        d0 = d[0]
        d1 = d[1]
        Q = interpolate(as_tensor([[d0, d1], [d1, -d0]]), TensorFunctionSpace(mesh, "CG", 1))
        eigs, eigv = np.linalg.eigh(np.array(Q.vector()))
        s = Function(FunctionSpace(mesh, "CG", 1)).interpolate(2*sqrt(dot(d,d)))
        s.rename("order-parameter")
        s_eig = Function(FunctionSpace(mesh, "CG", 1))
        s_eig.vector()[:] = 2*eigs[:,1]
        s_eig.rename("order-parameter-via-eig")
        n = Function(VectorFunctionSpace(mesh, "CG", 1))
        n.vector()[:,:] = eigv[:,:,1]
        n.rename("Director")

        pvd.write(u, n, s, s_eig)


    def solver(self, problem, params, solver_params, prefix="", **kwargs):
        Z = problem.u.function_space()
        Xscat = self.Xscat
        sign = self.sign
        scatter = self.scatter

        def post_function_callback(X, F):
            # Basic idea: set residual to be value of slave dof + sign * value of master dof

            self.scatter(X, Xscat, addv=PETSc.InsertMode.INSERT_VALUES, mode=PETSc.ScatterMode.FORWARD)
            with sign.dat.vec_ro as signv:
                for slave_dof in self.my_slave:
                    #print(f"{Z.mesh().comm.rank}: setting value of {slave_dof} to be {X.getValue(slave_dof)} + {signv.getValue(slave_dof)} * {Xscat.getValue(slave_dof)} = {X.getValue(slave_dof) + signv.getValue(slave_dof) * Xscat.getValue(slave_dof)}", flush=True)
                    F.setValue(slave_dof, X.getValue(slave_dof) + signv.getValue(slave_dof) * Xscat.getValue(slave_dof))

            F.assemble()


        def post_jacobian_callback(X, J):
            # Trust me. I know what I'm doing!
            J.setOption(PETSc.Mat.Option.NEW_NONZERO_LOCATION_ERR, False)
            J.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
            J.setOption(PETSc.Mat.Option.NEW_NONZERO_LOCATIONS, True)
            J.setOption(PETSc.Mat.Option.UNUSED_NONZERO_LOCATION_ERR, False)

            # First, zero all rows associated with slave dofs
            J.zeroRows(self.my_slave, diag=1)

            # Now set the off-diagonal entries
            with sign.dat.vec_ro as signv:
                for (slave_dof, master_dof) in zip(self.my_slave, self.my_master):
                    row = slave_dof
                    col = master_dof
                    val = signv.getValue(slave_dof)
                    J.setValues([row], [col], [val])

            J.assemble()

        solv = NonlinearVariationalSolver(problem, options_prefix=prefix,
                solver_parameters=solver_params,
                post_function_callback=post_function_callback,
                post_jacobian_callback=post_jacobian_callback,
                **kwargs)
        return solv

if __name__ == "__main__":
    problem = SmecticProblem()
    mesh = problem.mesh()
    Z = problem.function_space(mesh)
    params = [Constant(30), Constant(10), Constant(1)] # q, W, ratio
    z = problem.initial_guess(Z, params, 0)

    v = TestFunction(Z)
    w = TrialFunction(Z)
    F = problem.residual(z, params, v)
    J = derivative(F, z, w)
    bcs = problem.boundary_conditions(Z, params)

    sp = problem.solver_parameters(params, None)
    nproblem = NonlinearVariationalProblem(F, z, bcs=bcs, J=J)
    solver = problem.solver(nproblem, params, sp)

    solver.solve()
    pvd = File("oilystreaks.pvd")
    problem.save_pvd(z, pvd, params)