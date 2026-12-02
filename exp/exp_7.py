"""exp_7: exact linearity of the quadratic-hedging MFE strategy (Proposition 5.3).

The zero-generator BSDE (3.48), Y_t = E^Q[kappa | F_t], is linear (affine,
with the origin as fixed point) in its terminal condition, and the T^{-1}
mapping (Corollary 3.18) is linear (Lemma 3.3); hence the QH-MFG(xi) MFE
strategy is exactly linear in xi: theta_tilde^{L2,xi+eps*B} = theta_tilde
^{L2,xi} + eps*theta_tilde^{L2,B}, for every eps, not just as an eps -> 0
asymptotic statement (page 42).
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from data.generate_synthetic import simulate_paths
from src import claims, config, mfg, norms, reporting


def run(n_paths: int = config.N_PATHS_RUN, n_steps: int = config.N_STEPS_RUN) -> dict:
    """Run the exact-linearity verification and save artifacts."""
    paths_q = simulate_paths(n_paths, n_steps, measure="Q")
    rho = config.RHO

    qh_xi = mfg.solve_qh_mfg(paths_q, claims.baseline_claim, rho=rho)
    qh_b = mfg.solve_qh_mfg(paths_q, claims.perturbation_nonreplicable, rho=rho)
    theta_xi = qh_xi["theta_tilde"]
    theta_b = qh_b["theta_tilde"]

    epsilons = list(config.EPSILON_SEQUENCE_EXP7)
    residual_h2bmo = []
    residual_l1 = []
    theta_eps_norm = []

    for eps in epsilons:
        combined_claim = claims.combine(claims.baseline_claim, claims.perturbation_nonreplicable, weight_b=eps)
        qh_combined = mfg.solve_qh_mfg(paths_q, combined_claim, rho=rho)
        theta_eps = qh_combined["theta_tilde"]
        residual = theta_eps - theta_xi - eps * theta_b
        residual_h2bmo.append(norms.h2_bmo_norm(residual, paths_q))
        residual_l1.append(norms.lp_p_dt_norm(residual, paths_q["dt"], 1.0))
        theta_eps_norm.append(norms.lp_p_dt_norm(theta_eps, paths_q["dt"], 1.0))

    reference_scale = max(norms.lp_p_dt_norm(theta_xi, paths_q["dt"], 1.0), 1e-8)
    relative_residual = [r / reference_scale for r in residual_l1]

    results = {
        "experiment": "exp_7",
        "description": "Exact linearity of the QH-MFG strategy in the liability (Proposition 5.3)",
        "n_paths": n_paths,
        "n_steps": n_steps,
        "rho": rho,
        "epsilon_sequence": epsilons,
        "residual_H2_BMO_norm": residual_h2bmo,
        "residual_L1_Pxdt_norm": residual_l1,
        "residual_relative_to_theta_xi": relative_residual,
        "theta_eps_L1_Pxdt_norm": theta_eps_norm,
        "max_relative_residual": max(relative_residual),
        "linearity_holds_within_1pct": bool(max(relative_residual) < 0.01),
    }
    reporting.save_json("exp7_metrics", results)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(epsilons, residual_l1, "o-")
    ax.set_xlabel("epsilon")
    ax.set_ylabel("||theta(xi+eB) - theta(xi) - e*theta(B)||_{L^1(Pxdt)}")
    ax.set_title("Exact linearity residual of the QH-MFG strategy")
    reporting.save_figure("exp7_linearity")

    return results


if __name__ == "__main__":
    print(run())
