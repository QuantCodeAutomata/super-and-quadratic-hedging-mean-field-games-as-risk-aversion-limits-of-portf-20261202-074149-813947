"""exp_5: vanishing risk-aversion limit ExpMFG -> QH-MFG with O(alpha) rate
(Theorem 2.12, page 9; methodology/implementation notes, page 31).

For a decreasing deterministic sequence alpha -> 0, the compensating
capital process pi_tilde^alpha and strategy adjustment psi_tilde^alpha of
ExpMFG(xi, alpha) converge to the mean-field quadratic-hedging price
X_tilde^{L2} and strategy theta_tilde^{L2} of QH-MFG(xi) at a linear O(alpha)
rate (Proposition 4.6, page 31): both (pi_tilde^alpha, psi_tilde^alpha) =
T^{-1}(Y^alpha, Z^alpha) (BSDE (4.1)) and (X_tilde^{L2}, theta_tilde^{L2}) =
T^{-1}(Y^{L2}, Z^{L2}) (zero-generator BSDE (3.48)) are obtained by applying
the same linear, bounded T^{-1} mapping (Lemma 3.3), so the O(alpha) bound on
the underlying BSDE solutions transfers to the mean-field quantities.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from data.generate_synthetic import simulate_paths
from src import claims, config, mfg, norms, reporting


def run(n_paths: int = config.N_PATHS_RUN, n_steps: int = config.N_STEPS_RUN) -> dict:
    """Run the vanishing risk-aversion rate check and save artifacts."""
    paths_q = simulate_paths(n_paths, n_steps, measure="Q")
    dt = paths_q["dt"]

    qh = mfg.solve_qh_mfg(paths_q, claims.baseline_claim, rho=config.RHO)
    theta_l2 = qh["theta_tilde"]
    x_l2 = qh["X_tilde"]

    alphas = []
    err_z_h2bmo = []
    err_pi_sp = {p: [] for p in (1.0, 2.0)}
    err_psi_lp = []
    ratio_z = []
    ratio_pi = []

    for alpha in config.ALPHA_SEQUENCE_EXP5:
        # clip_to_range=False: alpha is small here, so the quadratic
        # generator cannot blow up, and the comparison target
        # qh["bsde"] is itself computed without clipping (see
        # mfg.solve_quadratic_building_block's docstring).
        block = mfg.solve_quadratic_building_block(
            paths_q, claims.baseline_claim(paths_q), alpha, clip_to_range=False,
        )
        t_inv = mfg.apply_t_inverse(block["Z"], paths_q, config.RHO, y_bar=block["Y"], delta=0.0)
        psi = t_inv["theta_tilde"]
        pi = t_inv["X_tilde"]

        z_err = norms.h2_bmo_norm(block["Z"] - qh["bsde"]["Z"], paths_q)
        pi_errs = {p: norms.s_p_norm(pi - x_l2, p) for p in err_pi_sp}
        psi_err = norms.lp_p_dt_norm(psi - theta_l2, dt, 1.0)

        alphas.append(alpha)
        err_z_h2bmo.append(z_err)
        for p in err_pi_sp:
            err_pi_sp[p].append(pi_errs[p])
        err_psi_lp.append(psi_err)
        ratio_z.append(z_err / alpha)
        ratio_pi.append(pi_errs[1.0] / alpha)

    results = {
        "experiment": "exp_5",
        "description": "Vanishing risk-aversion limit: ExpMFG -> QH-MFG, O(alpha) rate (Theorem 2.12)",
        "n_paths": n_paths,
        "n_steps": n_steps,
        "rho": config.RHO,
        "alpha_sequence": list(alphas),
        "Z_minus_ZL2_H2BMO": err_z_h2bmo,
        "pi_minus_XL2_Sp": {str(p): v for p, v in err_pi_sp.items()},
        "psi_minus_thetaL2_L1_dt": err_psi_lp,
        "error_over_alpha_ratio_Z": ratio_z,
        "error_over_alpha_ratio_pi": ratio_pi,
        "ratio_Z_bounded": bool(np.max(ratio_z) / max(np.min(ratio_z), 1e-12) < 10.0),
        "ratio_pi_bounded": bool(np.max(ratio_pi) / max(np.min(ratio_pi), 1e-12) < 10.0),
        "errors_decrease_as_alpha_to_0": bool(err_z_h2bmo[-1] < err_z_h2bmo[0]),
    }
    reporting.save_json("exp5_metrics", results)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].loglog(alphas, err_z_h2bmo, "o-", label="||Z^alpha - Z^L2||_H2BMO")
    axes[0].loglog(alphas, alphas, "k--", label="O(alpha) reference slope")
    axes[0].set_xlabel("alpha")
    axes[0].set_ylabel("error")
    axes[0].set_title("Linear O(alpha) convergence of the strategy")
    axes[0].legend()

    axes[1].plot(alphas, ratio_z, "o-", label="error/alpha (Z)")
    axes[1].plot(alphas, ratio_pi, "s--", label="error/alpha (pi)")
    axes[1].set_xlabel("alpha")
    axes[1].set_ylabel("error / alpha")
    axes[1].set_title("Boundedness of the O(alpha) ratio")
    axes[1].legend()
    reporting.save_figure("exp5_convergence")

    return results


if __name__ == "__main__":
    print(run())
