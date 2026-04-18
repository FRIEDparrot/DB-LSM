#region nucleation control
if False:
    do_nucleate = (
            not self.config.nucleation_on_reinit_only
            or self.reinitialize_current_step
    )
    if do_nucleate:
        nuc_result = self._generate_hole_nucleation(
            boundary_coef=boundary_coef,
            dJ_drho=dJ_drho,
            drho_dphi=drho_dphi,
            phi_cells=phi_cells,
        )
        if nuc_result.n_nucleated > 0:
            delta_phi = delta_phi + nuc_result.delta_nuc
            print(
                f"  [nucleation] {nuc_result.n_nucleated} holes created | "
                f"ref={nuc_result.ref_sensitivity:.4e}, "
                f"thresh={nuc_result.threshold:.4e}"
            )
#endregion