"""Warp finite elements for periodic, Cartesian Q1 hexahedral elasticity.

The GPU assembles the weak form from eight Gauss points and assembles a
27-neighbour block stencil. No PETSc matrix or CPU global assembly is used.
Storage is O(N), rather than an elementwise 24 by 24 matrix for every cell.
The core deliberately has no dependency on DOLFINx or homogenization problems.
"""
from dataclasses import dataclass
import time
import numpy as np

try:
    import warp as wp
    from warp.optim.linear import LinearOperator, cg
except ImportError:
    wp = None


@dataclass(frozen=True)
class CartesianHexGrid:
    """Periodic box geometry; x is the fastest varying node/cell index.

    :param counts: Number of cells [nx, ny, nz], each at least two.
    :param lengths: Positive box lengths [Lx, Ly, Lz].
    :param anchor: Periodic node index used to fix the translation gauge.
    """
    counts: tuple[int, int, int]
    lengths: tuple[float, float, float]
    anchor: int


if wp is not None:
    # Sensitivities are analytic; generating AD kernels would needlessly enlarge
    # compiler work and device code for the quadrature loops.
    wp.set_module_options({"enable_backward": False, "max_unroll": 1})
    vec6d = wp.types.vector(length=6, dtype=wp.float64)

    @wp.func
    def periodic_index(x: int, y: int, z: int, nx: int, ny: int, nz: int):
        return ((x + nx) % nx) + nx * (((y + ny) % ny) + ny * ((z + nz) % nz))

    @wp.func
    def strain_column(g: wp.vec3d, component: int):
        b = vec6d(wp.float64(0.0))
        if component == 0:
            b[0] = g[0]
            b[3] = g[1]
            b[4] = g[2]
        elif component == 1:
            b[1] = g[1]
            b[3] = g[0]
            b[5] = g[2]
        else:
            b[2] = g[2]
            b[4] = g[0]
            b[5] = g[1]
        return b

    @wp.func
    def elastic_stress(e: vec6d, mu: wp.float64, lam: wp.float64):
        s = e * mu
        trace = e[0] + e[1] + e[2]
        for i in range(3):
            s[i] = wp.float64(2.0) * mu * e[i] + lam * trace
        return s

    @wp.kernel
    def integrate_element(grad: wp.array2d(dtype=wp.vec3d), weight: wp.float64,
                          mu: wp.float64, lam: wp.float64,
                          stiffness: wp.array2d(dtype=wp.float64),
                          force: wp.array2d(dtype=wp.float64)):
        i, j = wp.tid()
        value = wp.float64(0.0)
        for q in range(8):
            bi = strain_column(grad[q, i // 3], i % 3)
            bj = strain_column(grad[q, j // 3], j % 3)
            value += wp.dot(bi, elastic_stress(bj, mu, lam)) * weight
        stiffness[i, j] = value
        if j < 6:
            f = wp.float64(0.0)
            basis = vec6d(wp.float64(0.0))
            basis[j] = wp.float64(1.0)
            stress = elastic_stress(basis, mu, lam)
            for q in range(8):
                f += wp.dot(strain_column(grad[q, i // 3], i % 3), stress) * weight
            force[i, j] = f

    @wp.kernel
    def assemble_stencil(scale: wp.array(dtype=wp.float64),
                         ke: wp.array2d(dtype=wp.float64),
                         fe: wp.array2d(dtype=wp.float64),
                         nx: int, ny: int, nz: int, anchor: int,
                         blocks: wp.array3d(dtype=wp.float64),
                         loads: wp.array2d(dtype=wp.vec3d),
                         inverse_diagonal: wp.array(dtype=wp.mat33d)):
        node, slot = wp.tid()
        x = node % nx
        y = (node // nx) % ny
        z = node // (nx * ny)
        dx = slot % 3 - 1
        dy = (slot // 3) % 3 - 1
        dz = slot // 9 - 1
        neighbour = periodic_index(x+dx, y+dy, z+dz, nx, ny, nz)
        block = wp.mat33d(wp.float64(0.0))
        for a in range(8):
            ax = a % 2
            ay = (a // 2) % 2
            az = a // 4
            bx = ax+dx
            by = ay+dy
            bz = az+dz
            if bx >= 0 and bx <= 1 and by >= 0 and by <= 1 and bz >= 0 and bz <= 1:
                b = bx + 2*by + 4*bz
                cell = periodic_index(x-ax, y-ay, z-az, nx, ny, nz)
                factor = scale[cell]
                for i in range(3):
                    for j in range(3):
                        block[i, j] += factor * ke[3*a+i, 3*b+j]
        if node == anchor or neighbour == anchor:
            block = wp.mat33d(wp.float64(0.0))
            if slot == 13 and node == anchor:
                block = wp.identity(n=3, dtype=wp.float64)
        # [27, 9, N]: adjacent GPU lanes read adjacent nodal coefficients.
        for i in range(3):
            for j in range(3):
                blocks[slot, 3*i+j, node] = block[i, j]
        if slot == 13:
            inverse_diagonal[node] = wp.inverse(block)
            for case in range(6):
                f = wp.vec3d(wp.float64(0.0))
                for a in range(8):
                    cell = periodic_index(x-a%2, y-(a//2)%2, z-a//4, nx, ny, nz)
                    for i in range(3):
                        f[i] += scale[cell] * fe[3*a+i, case]
                if node == anchor:
                    f = wp.vec3d(wp.float64(0.0))
                loads[case, node] = f

    @wp.kernel
    def stencil_mv(blocks: wp.array3d(dtype=wp.float64), nx: int, ny: int, nz: int,
                   x: wp.array(dtype=wp.vec3d), y: wp.array(dtype=wp.vec3d),
                   out: wp.array(dtype=wp.vec3d), alpha: wp.float64, beta: wp.float64):
        node = wp.tid()
        ix = node % nx
        iy = (node // nx) % ny
        iz = node // (nx * ny)
        value = wp.vec3d(wp.float64(0.0))
        for slot in range(27):
            other = periodic_index(ix+slot%3-1, iy+(slot//3)%3-1, iz+slot//9-1, nx, ny, nz)
            displacement = x[other]
            for i in range(3):
                for j in range(3):
                    value[i] += blocks[slot, 3*i+j, node] * displacement[j]
        out[node] = alpha * value + beta * y[node]

    @wp.kernel
    def diagonal_mv(diagonal: wp.array(dtype=wp.mat33d), x: wp.array(dtype=wp.vec3d),
                    y: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.vec3d),
                    alpha: wp.float64, beta: wp.float64):
        i = wp.tid()
        out[i] = alpha * diagonal[i] * x[i] + beta * y[i]

    @wp.kernel
    def jacobi_update(diagonal: wp.array(dtype=wp.mat33d), rhs: wp.array(dtype=wp.vec3d),
                      product: wp.array(dtype=wp.vec3d), solution: wp.array(dtype=wp.vec3d)):
        i = wp.tid()
        solution[i] += wp.float64(0.5) * diagonal[i] * (rhs[i]-product[i])

    @wp.kernel
    def restrict_residual(rhs: wp.array(dtype=wp.vec3d), product: wp.array(dtype=wp.vec3d),
                          coarse: wp.array(dtype=wp.vec3d), nx: int, ny: int, nz: int,
                          fine_anchor: int, coarse_anchor: int):
        i = wp.tid()
        x = i % nx
        y = (i // nx) % ny
        z = i // (nx*ny)
        value = wp.vec3d(wp.float64(0.0))
        for slot in range(27):
            dx = slot%3-1
            dy = (slot//3)%3-1
            dz = slot//9-1
            node = periodic_index(2*x+dx, 2*y+dy, 2*z+dz, 2*nx, 2*ny, 2*nz)
            weight = wp.float64(1.0)
            if dx != 0:
                weight *= wp.float64(0.5)
            if dy != 0:
                weight *= wp.float64(0.5)
            if dz != 0:
                weight *= wp.float64(0.5)
            if node != fine_anchor:
                value += weight*(rhs[node]-product[node])
        if i == coarse_anchor:
            value = wp.vec3d(wp.float64(0.0))
        coarse[i] = value

    @wp.kernel
    def prolongate(coarse: wp.array(dtype=wp.vec3d), fine: wp.array(dtype=wp.vec3d),
                   nx: int, ny: int, nz: int, anchor: int):
        i = wp.tid()
        x = i % (2*nx)
        y = (i // (2*nx)) % (2*ny)
        z = i // (4*nx*ny)
        value = wp.vec3d(wp.float64(0.0))
        for a in range(8):
            ax = a%2
            ay = (a//2)%2
            az = a//4
            weight = wp.float64(1.0)
            if x%2 == 1:
                weight *= wp.float64(0.5)
            elif ax == 1:
                weight = wp.float64(0.0)
            if y%2 == 1:
                weight *= wp.float64(0.5)
            elif ay == 1:
                weight = wp.float64(0.0)
            if z%2 == 1:
                weight *= wp.float64(0.5)
            elif az == 1:
                weight = wp.float64(0.0)
            value += weight*coarse[periodic_index(x//2+ax, y//2+ay, z//2+az, nx, ny, nz)]
        if i != anchor:
            fine[i] += value

    @wp.kernel
    def average_cells(fine: wp.array(dtype=wp.float64), coarse: wp.array(dtype=wp.float64),
                      nx: int, ny: int, nz: int):
        i = wp.tid()
        x = i%nx
        y = (i//nx)%ny
        z = i//(nx*ny)
        value = wp.float64(0.0)
        for a in range(8):
            value += fine[periodic_index(2*x+a%2, 2*y+(a//2)%2, 2*z+a//4, 2*nx, 2*ny, 2*nz)]
        coarse[i] = value/wp.float64(8.0)

    @wp.kernel
    def combine_vectors(x: wp.array(dtype=wp.vec3d), y: wp.array(dtype=wp.vec3d),
                        out: wp.array(dtype=wp.vec3d), alpha: wp.float64, beta: wp.float64):
        i = wp.tid()
        out[i] = alpha*x[i]+beta*y[i]

    @wp.kernel
    def element_energy(grad: wp.array2d(dtype=wp.vec3d), weight: wp.float64,
                       mu: wp.float64, lam: wp.float64, nx: int, ny: int, nz: int,
                       correctors: wp.array2d(dtype=wp.vec3d),
                       scale: wp.array(dtype=wp.float64), derivative: wp.array(dtype=wp.float64),
                       volume: wp.float64, gradient: wp.array3d(dtype=wp.float64),
                       effective: wp.array2d(dtype=wp.float64)):
        cell, i, j = wp.tid()
        if j >= i:
            x = cell % nx
            y = (cell // nx) % ny
            z = cell // (nx * ny)
            energy = wp.float64(0.0)
            for q in range(8):
                ei = vec6d(wp.float64(0.0))
                ej = vec6d(wp.float64(0.0))
                ei[i] = wp.float64(1.0)
                ej[j] = wp.float64(1.0)
                for a in range(8):
                    node = periodic_index(x+a%2, y+(a//2)%2, z+a//4, nx, ny, nz)
                    ui = correctors[i, node]
                    uj = correctors[j, node]
                    for component in range(3):
                        b = strain_column(grad[q, a], component)
                        ei -= b * ui[component]
                        ej -= b * uj[component]
                energy += wp.dot(ei, elastic_stress(ej, mu, lam)) * weight / volume
            gradient[i, j, cell] = derivative[cell] * energy
            gradient[j, i, cell] = derivative[cell] * energy
            wp.atomic_add(effective, i, j, scale[cell] * energy)


class PeriodicWarpElasticity:
    """Reusable FE assembly/solve core for structured isotropic elasticity.

    :param grid: Cartesian periodic Q1 grid geometry.
    :param mu: Solid shear modulus.
    :param lmbda: Solid first Lamé parameter.
    :param device: Explicit Warp device, e.g. ``cuda:0`` or ``cpu``.
    :param rtol: Relative true-residual tolerance.
    :param maxiter: Maximum CG iterations per corrector.
    """

    def __init__(self, grid, mu, lmbda, device="cuda:0", rtol=1e-8, maxiter=2000,
                 _build_multigrid=True):
        if wp is None:
            raise ImportError("backend='warp' requires the optional warp-lang package.")
        wp.init()
        self.device = wp.get_device(device)
        self.grid = grid
        self.mu, self.lmbda = float(mu), float(lmbda)
        self.rtol, self.maxiter = float(rtol), int(maxiter)
        if self.rtol <= 0 or self.maxiter < 1:
            raise ValueError("solver_rtol and solver_maxiter must be positive.")
        self.n = int(np.prod(grid.counts))
        h = np.asarray(grid.lengths) / grid.counts
        self.volume = float(np.prod(grid.lengths))
        self.weight = float(np.prod(h) / 8)
        signs = np.array([[2*(a%2)-1, 2*((a//2)%2)-1, 2*(a//4)-1] for a in range(8)])
        points = signs / np.sqrt(3.)
        gradients = np.empty((8, 8, 3))
        for q, point in enumerate(points):
            for a, sign in enumerate(signs):
                for d in range(3):
                    other = [k for k in range(3) if k != d]
                    gradients[q, a, d] = sign[d] * np.prod(1+sign[other]*point[other]) / (4*h[d])
        self.gradients = wp.array(gradients, dtype=wp.vec3d, device=self.device)
        self.ke = wp.empty((24, 24), dtype=wp.float64, device=self.device)
        self.fe = wp.empty((24, 6), dtype=wp.float64, device=self.device)
        wp.launch(integrate_element, (24, 24), [self.gradients, self.weight, self.mu, self.lmbda, self.ke, self.fe], device=self.device)
        self.blocks = wp.empty((27, 9, self.n), dtype=wp.float64, device=self.device)
        self.inverse_diagonal = wp.empty(self.n, dtype=wp.mat33d, device=self.device)
        self.loads = wp.empty((6, self.n), dtype=wp.vec3d, device=self.device)
        self.correctors = wp.zeros((6, self.n), dtype=wp.vec3d, device=self.device)
        self.operator = LinearOperator((3*self.n, 3*self.n), wp.vec3d, self.device, self._matvec)
        self.preconditioner = LinearOperator((3*self.n, 3*self.n), wp.vec3d, self.device, self._precondition)
        self.stats = {}
        self.levels = [self]
        if _build_multigrid:
            counts = grid.counts
            anchor_ijk = np.array([grid.anchor%counts[0], (grid.anchor//counts[0])%counts[1], grid.anchor//(counts[0]*counts[1])])
            while all(c%2 == 0 and c >= 4 for c in counts) and np.all(anchor_ijk%2 == 0):
                counts = tuple(c//2 for c in counts)
                anchor_ijk //= 2
                anchor = int(anchor_ijk[0]+counts[0]*(anchor_ijk[1]+counts[1]*anchor_ijk[2]))
                coarse_grid = CartesianHexGrid(counts, grid.lengths, anchor)
                self.levels.append(PeriodicWarpElasticity(coarse_grid, mu, lmbda, device, rtol, maxiter, False))
            for level in self.levels:
                level.mg_rhs = wp.empty(level.n, dtype=wp.vec3d, device=self.device)
                level.mg_solution = wp.empty(level.n, dtype=wp.vec3d, device=self.device)
                level.mg_product = wp.empty(level.n, dtype=wp.vec3d, device=self.device)

    def _matvec(self, x, y, z, alpha, beta):
        wp.launch(stencil_mv, self.n, [self.blocks, *self.grid.counts, x, y, z, alpha, beta], device=self.device)

    def _precondition(self, x, y, z, alpha, beta):
        if len(self.levels) == 1:
            wp.launch(diagonal_mv, self.n, [self.inverse_diagonal, x, y, z, alpha, beta], device=self.device)
            return
        wp.copy(self.mg_rhs, x)
        self._v_cycle(0)
        wp.launch(combine_vectors, self.n, [self.mg_solution, y, z, alpha, beta], device=self.device)

    def _smooth(self, level, iterations):
        for _ in range(iterations):
            level._matvec(level.mg_solution, level.mg_solution, level.mg_product, wp.float64(1.), wp.float64(0.))
            wp.launch(jacobi_update, level.n, [level.inverse_diagonal, level.mg_rhs, level.mg_product, level.mg_solution], device=self.device)

    def _v_cycle(self, index):
        level = self.levels[index]
        level.mg_solution.zero_()
        if index == len(self.levels)-1:
            self._smooth(level, 32)
            return
        self._smooth(level, 3)
        level._matvec(level.mg_solution, level.mg_solution, level.mg_product, wp.float64(1.), wp.float64(0.))
        coarse = self.levels[index+1]
        wp.launch(restrict_residual, coarse.n, [level.mg_rhs, level.mg_product, coarse.mg_rhs,
                  *coarse.grid.counts, level.grid.anchor, coarse.grid.anchor], device=self.device)
        self._v_cycle(index+1)
        wp.launch(prolongate, level.n, [coarse.mg_solution, level.mg_solution, *coarse.grid.counts, level.grid.anchor], device=self.device)
        self._smooth(level, 3)

    def solve(self, density, penalty, rho_min, rho_max):
        """Return C_H [6, 6], dC/drho [6, 6, N], correctors [6, N, 3].

        :param density: Cell density [N] in x-fastest Cartesian order.
        :param penalty: SIMP power.
        :param rho_min: Additive relative stiffness floor.
        :param rho_max: Relative stiffness at unit density.
        """
        start = time.perf_counter()
        rho = np.asarray(density, dtype=float)
        if rho.shape != (self.n,) or not np.all(np.isfinite(rho)) or np.any(rho < 0):
            raise ValueError("Warp density must be finite, nonnegative, and contain one value per cell.")
        scale = wp.array(rho_min+(rho_max-rho_min)*rho**penalty, dtype=wp.float64, device=self.device)
        derivative = wp.array(penalty*(rho_max-rho_min)*rho**(penalty-1), dtype=wp.float64, device=self.device)
        wp.launch(assemble_stencil, (self.n, 27), [scale, self.ke, self.fe, *self.grid.counts, self.grid.anchor,
                  self.blocks, self.loads, self.inverse_diagonal], device=self.device)
        previous_scale = scale
        for level in self.levels[1:]:
            coarse_scale = wp.empty(level.n, dtype=wp.float64, device=self.device)
            wp.launch(average_cells, level.n, [previous_scale, coarse_scale, *level.grid.counts], device=self.device)
            wp.launch(assemble_stencil, (level.n, 27), [coarse_scale, level.ke, level.fe, *level.grid.counts, level.grid.anchor,
                      level.blocks, level.loads, level.inverse_diagonal], device=self.device)
            previous_scale = coarse_scale
        wp.synchronize_device(self.device)
        assembly_time = time.perf_counter()-start
        iterations, residuals = [], []
        self.correctors.zero_()
        for case in range(6):
            rhs, solution = self.loads[case], self.correctors[case]
            norm = float(np.linalg.norm(rhs.numpy()))
            if norm < 1e-14 * max(self.mu, self.lmbda, 1.):
                iterations.append(0)
                residuals.append(0.)
                continue
            # Graph replay includes the V-cycle. Check every iteration rather
            # than spending additional V-cycles after reaching the tolerance.
            count, residual, tolerance = cg(self.operator, rhs, solution, tol=self.rtol, atol=0.,
                                            maxiter=self.maxiter, M=self.preconditioner, check_every=1)
            true_residual = wp.empty_like(rhs)
            self._matvec(solution, rhs, true_residual, wp.float64(-1.), wp.float64(1.))
            relative = float(np.linalg.norm(true_residual.numpy()) / norm)
            iterations.append(int(count))
            residuals.append(relative)
            if not np.isfinite(relative) or relative > max(1.1*self.rtol, 1e-12):
                raise RuntimeError(f"Warp corrector {case} failed: true relative residual {relative:.3e}, iterations {count}.")
        solve_time = time.perf_counter()-start-assembly_time
        gradient = wp.empty((6, 6, self.n), dtype=wp.float64, device=self.device)
        effective = wp.zeros((6, 6), dtype=wp.float64, device=self.device)
        wp.launch(element_energy, (self.n, 6, 6), [self.gradients, self.weight, self.mu, self.lmbda,
                  *self.grid.counts, self.correctors, scale, derivative, self.volume, gradient, effective], device=self.device)
        matrix = effective.numpy()
        matrix = np.triu(matrix) + np.triu(matrix, 1).T
        self.stats = {"backend": "warp", "device": str(self.device), "iterations": iterations,
                      "relative_residuals": residuals, "assembly_seconds": assembly_time,
                      "solve_seconds": solve_time, "total_seconds": time.perf_counter()-start,
                      "preconditioner": "geometric_multigrid" if len(self.levels)>1 else "block_jacobi", "cells": self.n,
                      "multigrid_levels": len(self.levels),
                      "stencil_bytes": self.n*27*9*8}
        return matrix, gradient.numpy(), self.correctors.numpy()
