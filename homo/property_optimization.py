"""Independent bulk and shear objectives using the existing C_H pipeline."""

from cellgen.homo.optimization import UnitCellObjectiveResult, UnitCellOptimProblem
from cellgen.mechanics.homogenized import bulk_modulus, shear_modulus


class BulkModulusOptimizationProblem(UnitCellOptimProblem):
    """Maximize the hydrostatic bulk response K of the homogenized cell.

    :param args: Positional arguments of UnitCellOptimProblem.
    :param kwargs: Keyword arguments of UnitCellOptimProblem.
    """

    def __init__(self, *args, **kwargs):
        self.property_history = []
        super().__init__(*args, **kwargs)

    def compute_objective(self, effective_stiffness, stiffness_gradient, iteration):
        """Minimize -K and its element sensitivities, contracted identically.

        :param effective_stiffness: C_H [3, 3] in 2D or [6, 6] in 3D.
        :param stiffness_gradient: dC_H/drho [M, M, N_cells].
        :param iteration: One-based optimization iteration.
        :return: UnitCellObjectiveResult with -K and [N_cells] gradient -dK.
        """
        bulk = bulk_modulus(effective_stiffness)
        gradient = bulk_modulus(stiffness_gradient)
        self.property_history.append({"iteration": iteration, "bulk_modulus": bulk})
        return UnitCellObjectiveResult(-bulk, -gradient, {"bulk_modulus": bulk})


class ShearModulusOptimizationProblem(UnitCellOptimProblem):
    """Maximize xy shear in 2D or the mean xy/xz/yz shear response in 3D.

    :param args: Positional arguments of UnitCellOptimProblem.
    :param kwargs: Keyword arguments of UnitCellOptimProblem.
    """

    def __init__(self, *args, **kwargs):
        self.property_history = []
        super().__init__(*args, **kwargs)

    def compute_objective(self, effective_stiffness, stiffness_gradient, iteration):
        """Minimize -G and its element sensitivities, contracted identically.

        :param effective_stiffness: C_H [3, 3] in 2D or [6, 6] in 3D.
        :param stiffness_gradient: dC_H/drho [M, M, N_cells].
        :param iteration: One-based optimization iteration.
        :return: UnitCellObjectiveResult with -G and [N_cells] gradient -dG.
        """
        shear = shear_modulus(effective_stiffness)
        gradient = shear_modulus(stiffness_gradient)
        self.property_history.append({"iteration": iteration, "shear_modulus": shear})
        return UnitCellObjectiveResult(-shear, -gradient, {"shear_modulus": shear})
