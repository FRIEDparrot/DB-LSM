from dolfinx import fem, io
import numpy as np
import ufl
from mpi4py import MPI
from cellgen.mechanics import strain, stress_e

from nullspace_optimizer import nlspace_solve, EuclideanOptimizable


class NullSpaceSIMPOptimizer(EuclideanOptimizable):
    """
    Nullspace-method backend for SIMP topology optimization.

    Wraps a :class:`SIMPOptimProblem` instance and exposes the
    :class:`~nullspace_optimizer.EuclideanOptimizable` interface so that
    ``nlspace_solve`` can drive the optimization loop.

    The design variable *x* passed around by the nullspace solver is a **plain
    NumPy array** that lives only on the design DOFs (``design_mask == True``).
    All FEniCSx ``fem.Function`` objects are kept inside this class and are
    only updated when the solver calls ``J``/``dJ``/``G``/``dG``.

    Problem statement handed to the nullspace solver
    -------------------------------------------------
    Minimize   J(x)  = compliance  =  f · u
    subject to G(x)  = vol_frac_current - vol_frac_target = 0   (equality)
               rho_min ≤ x ≤ rho_max                             (bounds via ``retract``)

    Bound constraints are enforced by clipping inside ``retract`` rather than
    using the ``@bound_constraints_optimizable`` decorator, because we also
    need to keep the non-design DOFs fixed.

    Parameters
    ----------
    problem : SIMPOptimProblem
        A concrete subclass that implements ``compute_displacement``.
    params : dict, optional
        Parameters forwarded to ``nlspace_solve``.  Sensible defaults are
        provided; any key can be overridden.
    filename : str
        Output XDMF file written in ``accept``.
    """

    # ------------------------------------------------------------------
    # Default solver parameters (can be overridden via ``params`` arg)
    # ------------------------------------------------------------------
    DEFAULT_PARAMS: dict = {
        "dt": 0.5,  # pseudo-time step (controls move limit implicitly)
        "alphaJ": 1.0,  # scaling for objective gradient
        "alphaC": 1.0,  # scaling for constraint gradient
        "maxit": 200,
        "maxtrials": 3,
        "itnormalisation": 30,
        "normalize_tol": -1,
        "save_only_N_iterations": 1,
        "save_only_Q_constraints": 5,
        "qp_solver": "qpalm",
        "tol_qp": 1e-9,
        "show_progress_qp": 0,
        "tol_finite_diff": 1e8,  # disable finite-diff derivative check
    }

    def __init__(
            self,
            problem: "SIMPOptimProblem",
            params: dict | None = None,
            filename: str = "simp_nlspace_result.xdmf",
    ):
        super().__init__()
        self.problem = problem
        self.filename = filename

        # Solver params (merge defaults with user overrides)
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}

        # Resolve design mask once (boolean, shape = (n_elem,))
        _, design_mask = problem.initialize_density()
        self._design_mask: np.ndarray = (
            design_mask
            if design_mask is not None
            else np.ones(len(problem.elem_vols), dtype=bool)
        )

        # Full density array (all elements, including non-design)
        rho_init, _ = problem.initialize_density()
        self._rho_full: np.ndarray = rho_init.x.array.copy()

        # Element volumes restricted to design domain
        self._vols_design: np.ndarray = problem.elem_vols[self._design_mask].copy()
        self._design_vol_total: float = float(self._vols_design.sum())

        # Scalar sensitivity constants (pre-computed from parent)
        self._penalty_factor: float = problem.penalty_factor  # negative
        self._penalty_exp: float = problem.penalty_exp

        # FEniCSx helpers: reuse function objects from parent to avoid realloc
        self._rho_fn: fem.Function = rho_init  # kept in sync with _rho_full
        self._lmbda_eff: fem.Function = problem.lmbda_eff
        self._mu_eff: fem.Function = problem.mu_eff

        # XDMF output (opened lazily in accept)
        self._xdmf = None
        self._xdmf_it: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sync_fem_function(self, x: np.ndarray) -> None:
        """Write the design-domain array *x* back into the full FEniCSx function."""
        self._rho_full[self._design_mask] = x
        self._rho_fn.x.array[:] = self._rho_full

    def _compute_sensitivity_array(self, x: np.ndarray) -> np.ndarray:
        """
        Return dc/dρ as a **NumPy array** restricted to the design domain.

        Steps
        -----
        1. Sync density → FEniCSx function.
        2. Update effective Lamé parameters (SIMP interpolation).
        3. Solve the state problem (linear elasticity).
        4. Assemble element-wise strain energy.
        5. Apply chain rule:  dc/dρ_e = −p (1 − ρ_min) ρ_e^{p−1} ∫_e σ:ε dΩ
        6. Apply sensitivity filter (in-place on the Function, return array).
        """
        self._sync_fem_function(x)

        # Step 2: SIMP Lamé update
        self.problem.update_lame_parameters(self._rho_fn)

        # Step 3: solve state
        u = self.problem.compute_displacement(self._lmbda_eff, self._mu_eff)

        # Step 4: element-wise strain energy  ∫_e σ_0 : ε dΩ
        #   We use the *base* (unpenalised) stress so the SIMP chain-rule
        #   factor below is correct.
        epsilon = strain(u)
        sigma = stress_e(self.problem.mu, self.problem.lmbda, epsilon)
        energy_density = ufl.inner(sigma, epsilon)
        v_test = ufl.TestFunction(self.problem.V0)
        form = fem.form(energy_density * v_test * ufl.dx)
        energy_vec = fem.assemble_vector(form).array  # shape (n_elem,)

        # Step 5: sensitivity  dc/dρ  (all elements)
        rho_all = self._rho_full  # shape (n_elem,)
        dc_all = self._penalty_factor * rho_all ** self._penalty_exp * energy_vec

        # Step 6: apply filter (operates on a fem.Function internally)
        dc_fn = fem.Function(self.problem.V0)
        dc_fn.x.array[:] = dc_all
        dc_fn = self.problem.filter.apply_to_function(dc_fn, design_mask=self._design_mask)

        # Return only the design-domain entries
        return dc_fn.x.array[self._design_mask].copy()

    # ------------------------------------------------------------------
    # EuclideanOptimizable interface
    # ------------------------------------------------------------------

    def x0(self) -> np.ndarray:
        """Initial design variable: density on design DOFs only."""
        return self._rho_full[self._design_mask].copy()

    def J(self, x: np.ndarray) -> float:
        """
        Compliance objective.

        C(ρ) = ∫ f·u dΩ  ≡  assembled from the state solve residual.
        We approximate it via the strain energy:
            C = Σ_e  E_eff(ρ_e) · (∫_e σ:ε dΩ)
        which equals the external work for a self-adjoint linear problem.
        """
        self._sync_fem_function(x)
        self.problem.update_lame_parameters(self._rho_fn)
        u = self.problem.compute_displacement(self._lmbda_eff, self._mu_eff)

        # Penalised element compliance: E_eff · σ_0:ε  integrated per element
        epsilon = strain(u)
        sigma_eff = stress_e(self._mu_eff, self._lmbda_eff, epsilon)
        energy_density = ufl.inner(sigma_eff, epsilon)
        v_test = ufl.TestFunction(self.problem.V0)
        form = fem.form(energy_density * v_test * ufl.dx)
        energy_vec = fem.assemble_vector(form).array  # (n_elem,)
        return float(energy_vec.sum())

    def dJ(self, x: np.ndarray) -> np.ndarray:
        """Gradient of the compliance w.r.t. design-domain densities."""
        return self._compute_sensitivity_array(x)

    def G(self, x: np.ndarray) -> list[float]:
        """
        Equality constraint: volume fraction − target = 0.

        g(ρ) = (Σ_e ρ_e · v_e) / V_design − vol_frac
        """
        vol_current = float(np.dot(x, self._vols_design)) / self._design_vol_total
        return [vol_current - self.problem.vol_frac]

    def dG(self, x: np.ndarray) -> np.ndarray:
        """Gradient of the volume constraint (row vector, shape (1, n_design))."""
        # d/dρ_e [ Σ_e ρ_e v_e / V ] = v_e / V
        return (self._vols_design / self._design_vol_total).reshape(1, -1)

    def retract(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """
        Euclidean retraction with density bound enforcement.

        Projects ρ + δρ onto [ρ_min, ρ_max] for every design element.
        """
        return np.clip(
            x + dx,
            self.problem.rho_min,
            self.problem.rho_max,
        )

    def accept(self, params: dict, results: dict) -> None:
        """
        Called by ``nlspace_solve`` after every accepted iterate.

        Writes the density field to XDMF and prints a progress line.
        """
        x = results["x"][-1]
        it = results["it"][-1]
        J = results["J"][-1]

        # Sync and scatter before file I/O
        self._sync_fem_function(x)
        self._rho_fn.x.scatter_forward()

        # Lazy-open XDMF
        if self._xdmf is None:
            self._xdmf = io.XDMFFile(MPI.COMM_WORLD, self.filename, "w")
            self._xdmf.write_mesh(self.problem.msh)

        self._xdmf.write_function(self._rho_fn, it)
        self._xdmf_it = it

        # Metrics (all array ops)
        vol = float(np.dot(x, self._vols_design)) / self._design_vol_total
        rho_norm = (x - self.problem.rho_min) / (self.problem.rho_max - self.problem.rho_min)
        mnd_val = float(np.mean(4.0 * rho_norm * (1.0 - rho_norm)))

        print(
            f"  [nlspace] it={it:4d} | J={J:.6e} | Vol={vol:.4f} | MND={mnd_val:.4f}"
        )

    def close(self) -> None:
        """Close the XDMF file if open.  Call after ``nlspace_solve`` returns."""
        if self._xdmf is not None:
            self._xdmf.close()
            self._xdmf = None

    def solve(self) -> tuple[fem.Function, dict]:
        """
        Convenience wrapper: run ``nlspace_solve`` and return the optimised
        density :class:`~dolfinx.fem.Function` together with the raw results dict.

        Usage
        -----
        ::
        optimizer = NullSpaceSIMPOptimizer(my_problem, filename="out.xdmf")
        rho_opt, results = optimizer.solve()
        """
        try:
            results = nlspace_solve(self, self.params)
        finally:
            self.close()

        # Write optimised density back into the fem.Function
        x_opt = results["x"][-1]
        self._sync_fem_function(x_opt)
        self._rho_fn.x.scatter_forward()
        return self._rho_fn, results
