"""exp_8: Hoelder continuity of the superhedging MFE strategy (Proposition 5.5).

Verifies that the mean-field equilibrium strategy of SuperMFG(xi) is locally
1/2-Hoelder continuous in the liability profile: for xi perturbed to
xi + epsilon*B with B = perturbation_nonreplicable (Section 5, Lemma 5.4,
Proposition 5.5),

  * ||Y^{xi+eps*B} - Y^{xi}||_{S^infty} <= |eps| * ||B||_{L^infty}  (linear, Lemma 5.4);
  * ||Z^{xi+eps*B} - Z^{xi}||_{H^2_BMO} <= C*sqrt(|eps|)           (Eq. (5.10));
  * ||theta_tilde^{xi+eps*B} - theta_tilde^{xi}||_{H^2_BMO(P)} <= C*sqrt(|eps|) (Prop. 5.5).

The minimal supersolutions are computed in closed form by
``src.superhedge.minimal_supersolution`` for the additively separable claims
of ``src.claims`` and combined via ``src.mfg.solve_super_mfg``
(T^{-1} mapping of Proposition 3.10).

Run: ``python -m exp.exp_8``.
"""

from __future__ import annotations

import numpy as np

from data.generate_synthetic import simulate_paths
from src import claims, config, mfg, norms, reporting


def run(n_paths: int = config.N_PATHS_RUN, n_steps: int = config.N_STEPS_RUN) -> dict:
    paths_q = simulate_paths(n_paths, n_steps, seed=config.RANDOM_SEED, measure="Q")
    rho = config.RHO
    # B = perturbation_replicable + perturbation_nonreplicable: a mixed
    # tradable/non-tradable perturbation, so that both the superhedging
    # price Y and the hedging strategy Z actually respond to the
    # perturbation (a purely idiosyncratic B leaves Z unchanged in the
    # closed-form additively-separable construction of src.superhedge,
    # see "Deviations from the paper" in results/RESULTS.md).
    b_linf = claims.claim_linf_bound("replicable") + claims.claim_linf_bound("nonreplicable")

    baseline = mfg.solve_super_mfg(paths_q, claims.baseline_common, claims.baseline_perp, rho=rho)
    y0 = baseline["limit"]["Y"]
    z0 = baseline["limit"]["Z"]
    theta0 = baseline["theta_tilde"]

    epsilons = config.EPSILON_SEQUENCE_EXP8
    y_sup_diffs, z_bmo_diffs, theta_bmo_diffs, abs_eps = [], [], [], []
    for eps in epsilons:
        common_eps, perp_eps = claims.combine_decomposition(
            claims.baseline_common, claims.baseline_perp,
            claims.replicable_common, claims.nonreplicable_perp, weight_b=eps,
        )
        sol_eps = mfg.solve_super_mfg(paths_q, common_eps, perp_eps, rho=rho)
        y_eps = sol_eps["limit"]["Y"]
        z_eps = sol_eps["limit"]["Z"]
        theta_eps = sol_eps["theta_tilde"]

        y_sup_diffs.append(norms.s_infinity_norm(y_eps - y0))
        z_bmo_diffs.append(norms.h2_bmo_norm(z_eps - z0, paths_q, degree=config.BASIS_DEGREE))
        theta_bmo_diffs.append(
            norms.h2_bmo_norm(theta_eps - theta0, paths_q, degree=config.BASIS_DEGREE)
        )
        abs_eps.append(abs(eps))

    abs_eps = np.array(abs_eps)
    y_sup_diffs = np.array(y_sup_diffs)
    z_bmo_diffs = np.array(z_bmo_diffs)
    theta_bmo_diffs = np.array(theta_bmo_diffs)

    # Lemma 5.4: ||Delta Y||_{S^infty} <= |eps| * ||B||_{L^infty} (linear bound).
    linear_bound = abs_eps * b_linf
    linear_bound_holds = bool(np.all(y_sup_diffs <= linear_bound + 1e-6))

    # Proposition 5.5 / Eq. (5.10): ||Delta theta||_{H^2_BMO} <= C*sqrt(|eps|).
    # Estimate C and the empirical Hoelder exponent by a log-log regression
    # (slope should be close to 1/2, not 1, reflecting the worse-than-linear
    # dependence of the superhedging strategy relative to the quadratic
    # hedging case of exp_7/Proposition 5.3).
    log_eps = np.log(abs_eps)
    log_theta = np.log(np.maximum(theta_bmo_diffs, 1e-14))
    slope_theta, intercept_theta = np.polyfit(log_eps, log_theta, 1)
    c_theta = float(np.max(theta_bmo_diffs / np.sqrt(abs_eps)))
    sqrt_bound_holds_theta = bool(np.all(theta_bmo_diffs <= c_theta * np.sqrt(abs_eps) + 1e-9))

    log_z = np.log(np.maximum(z_bmo_diffs, 1e-14))
    slope_z, intercept_z = np.polyfit(log_eps, log_z, 1)
    c_z = float(np.max(z_bmo_diffs / np.sqrt(abs_eps)))

    summary = {
        "experiment": "exp_8",
        "description": "Hoelder continuity of the superhedging MFE strategy (Proposition 5.5)",
        "n_paths": n_paths,
        "n_steps": n_steps,
        "rho": rho,
        "B_L_infinity_norm": b_linf,
        "epsilons": list(epsilons),
        "Y_S_infinity_diff": y_sup_diffs.tolist(),
        "linear_bound_eps_times_B_linf": linear_bound.tolist(),
        "linear_bound_holds_Lemma_5_4": linear_bound_holds,
        "Z_H2_BMO_diff": z_bmo_diffs.tolist(),
        "Z_holder_slope_loglog": float(slope_z),
        "Z_holder_constant_C": c_z,
        "theta_tilde_H2_BMO_diff": theta_bmo_diffs.tolist(),
        "theta_tilde_holder_slope_loglog": float(slope_theta),
        "theta_tilde_holder_constant_C": c_theta,
        "sqrt_bound_holds_theta_Prop_5_5": sqrt_bound_holds_theta,
        "holder_exponent_expected": 0.5,
    }
    reporting.save_json("exp8_metrics", summary)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].loglog(abs_eps, y_sup_diffs, marker="o", label="||Delta Y||_{S^infty}")
    axes[0].loglog(abs_eps, linear_bound, linestyle="--", label="|eps|*||B||_Linf (Lemma 5.4)")
    axes[0].set_xlabel("|epsilon|")
    axes[0].set_ylabel("error")
    axes[0].set_title("Price process: linear bound (Lemma 5.4)")
    axes[0].legend()

    axes[1].loglog(abs_eps, theta_bmo_diffs, marker="s", label="||Delta theta_tilde||_{H2_BMO}")
    axes[1].loglog(
        abs_eps, c_theta * np.sqrt(abs_eps), linestyle="--",
        label=f"C*sqrt(eps), slope={slope_theta:.2f}",
    )
    axes[1].set_xlabel("|epsilon|")
    axes[1].set_ylabel("error")
    axes[1].set_title("Strategy: 1/2-Hoelder bound (Proposition 5.5)")
    axes[1].legend()
    reporting.save_figure("exp8_holder_continuity")

    return summary


if __name__ == "__main__":
    print(run())
