import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def top58(nelx, nely, volfrac):
    # Algorithm parameters
    penal = 3
    n_loop = 100
    n_relax = 50    #  number of iterations used for volume relaxation
    dt = 0.01
    reg = 0.1
    n_reg = 4

    # Material properties
    E = 210e9
    E0 = 210e9
    Emin = 1e-8
    nu = 0.3

    A11 = np.array([
        [12, 3, -6, -3],
        [3, 12, 3, 0],
        [-6, 3, 12, -3],
        [-3, 0, -3, 12],
    ], dtype=float)

    A12 = np.array([
        [-6, -3, 0, 3],
        [-3, -6, -3, -6],
        [0, -3, -6, 3],
        [3, -6, 3, -6],
    ], dtype=float)

    B11 = np.array([
        [-4, 3, -2, 9],
        [3, -4, -9, 4],
        [-2, -9, -4, -3],
        [9, 4, -3, -4],
    ], dtype=float)

    B12 = np.array([
        [2, -3, 4, -9],
        [-3, 2, 9, -2],
        [4, 9, 2, 3],
        [-9, -2, 3, 2],
    ], dtype=float)

    KE = (
        E / (1 - nu**2) / 24
        * (
            np.block([[A11, A12], [A12.T, A11]])
            + nu * np.block([[B11, B12], [B12.T, B11]])
        )
    )

    # Element/node numbering, translated from MATLAB column-major indexing
    eleN1 = (
        np.arange(nely)[:, None]
        + np.arange(nelx)[None, :] * (nely + 1)
    )   # numbering matrix 
    # eNodeMap : mapping from the  element to the following node
    eleNode = (
        eleN1.ravel(order="F")[:, None]
        + np.array([0, nely + 1, nely + 2, 1])[None, :]
    )
    # edofMap : 2dofs each node
    edofMat = np.repeat(2 * eleNode, 2, axis=1) + np.tile([0, 1], 4)

    nele = nelx * nely
    ndof = 2 * (nely + 1) * (nelx + 1)

    iK = np.tile(edofMat, (1, 8)).ravel()
    jK = np.repeat(edofMat, 8, axis=1).ravel()

    # Boundary condition: cantilever beam
    F = np.zeros(ndof)
    load_node = (nely + 1) * nelx + int(np.ceil(nely / 2))
    F[2 * load_node + 1] = -1.5 * 10 ** 6

    U = np.zeros(ndof)

    fixed_dofs = np.arange(2 * (nely + 1))
    free_dofs = np.setdiff1d(np.arange(ndof), fixed_dofs)

    # Initial level-set and design variables
    phi = 0.1 * np.ones((nely + 1, nelx + 1))   # all > 0
    x = np.ones(nele)

    obj = np.zeros(n_loop)

    plt.ion()

    for it in range(1, n_loop + 1):
        # Structural response analysis
        stiffness = Emin + x**penal * (E0 - Emin)
        sK = (KE.ravel(order="F")[None, :] * stiffness[:, None]).ravel()

        K = coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
        K = (K + K.T) * 0.5

        U[free_dofs] = spsolve(K[free_dofs[:, None], free_dofs], F[free_dofs])

        Ue = U[edofMat]
        ce = np.sum((Ue @ KE) * Ue, axis=1)

        obj[it - 1] = np.sum(stiffness * ce)

        # Sensitivity analysis
        sen = (
            -penal
            * (E0 - 1e-3 * E0)
            * x ** (penal - 1)
            * ce
        ).reshape((nely, nelx), order="F") 
        # filter the sensitivity to the nodes 
        senLR = np.hstack([sen[:, [0]], sen]) + np.hstack([sen, sen[:, [-1]]])
        
        # made a negative of the node sensitivity to be consistent with the level-set evolution, which is based on the gradient descent of the objective function.
        nodeSen = -(
            np.vstack([senLR, senLR[[-1], :]])
            + np.vstack([senLR[[0], :], senLR])
        ) / 4.0  # average the sensitivity to the nodes 

        # Display results
        current_vol = np.sum(x) / nelx / nely
        print(
            f"No.: {it:4d}, Obj.: {obj[it - 1]:10.4f}, "
            f"Vol.: {current_vol:6.3f}"
        )

        plt.figure(1)
        plt.clf()
        plt.contourf(phi, levels=[0, np.max(phi)], colors=[(0, 0, 0.6)])
        plt.axis("equal")
        plt.axis("off")
        plt.title("Topology")

        plt.figure(2)
        plt.clf()
        ax = plt.axes(projection="3d")
        yy, xx = np.meshgrid(np.arange(nely + 1), np.arange(nelx + 1), indexing="ij")
        ax.plot_surface(xx, yy, phi, cmap="viridis")
        ax.set_box_aspect((nelx / nely, 1, 1))
        ax.set_title("Level-set function") 

        # Level-set function evolution
        Gmax = volfrac + (1 - volfrac) * max(0.0, 1 - it / n_relax)

        l1 = -1000.0
        l2 = 1000.0
        i_bisec = 0

        while i_bisec < 100:
            Lag = 0.5 * (l1 + l2)
            phi0 = phi + dt * (nodeSen - Lag)

            vol = np.sum(phi0 >= 0) / ((nely + 1) * (nelx + 1))

            if abs((vol - Gmax) / Gmax) <= 1e-3:
                break

            if (vol - Gmax) / Gmax > 0:
                l1 = Lag
            else:
                l2 = Lag

            i_bisec += 1

        if it > n_relax and it % n_reg == 0:
            phi = reg * phi0
            print(f"max phi: {np.max(phi):.4e}, min phi: {np.min(phi):.4e}")
        else:
            phi = phi0
            print(f"max phi: {np.max(phi):.4e}, min phi: {np.min(phi):.4e}")

        # ========== filter the phi by a distance-based regularization ======= 
        # Design variable update
        s, t = np.meshgrid(
            np.arange(-1, 1.0001, 0.2),
            np.arange(-1, 1.0001, 0.2),
        )

        s = s.ravel(order="F")[:, None]
        t = t.ravel(order="F")[:, None]

        phi_flat = phi.ravel(order="F")

        tmpPhi = (
            (1 - s) * (1 - t) / 4 * phi_flat[eleNode[:, 0]][None, :]
            + (1 + s) * (1 - t) / 4 * phi_flat[eleNode[:, 1]][None, :]
            + (1 + s) * (1 + t) / 4 * phi_flat[eleNode[:, 2]][None, :]
            + (1 - s) * (1 + t) / 4 * phi_flat[eleNode[:, 3]][None, :]
        )

        x = np.sum(tmpPhi >= 0, axis=0) / s.size

        # Convergence check
        if it > n_relax:
            recent = obj[it - 6:it - 1]
            if np.all(np.abs(obj[it - 1] - recent) / obj[it - 1] < 1e-4):
                break

    plt.ioff()
    plt.show()

    return phi, x, obj[:it]


if __name__ == "__main__":
    # Example matching common cantilever tests
    top58(nelx=150, nely=50, volfrac=0.5)
