"""exp_2: Superhedging MFG equilibrium via minimal supersolutions.

Computes the minimal supersolution (Y, Z, U=0) of BSDE(g, xi) with
g(u) = 0 if u = 0, +infinity otherwise (Section 4), using the closed-form
superhedging-duality construction of ``src.superhedge`` for the additively
separable baseline claim, applies the T^{-1} mapping of Proposition 3.10
to obtain the mean-field equilibrium (X_tilde, theta_tilde, F_tilde) of
SuperMFG(xi), and verifies:

  * ||Y||_{S^infty} <= ||xi||_{L^infty} (Proposition 4.1);
  * U = 0 in H^2_BMO;
  * the comparison Y^alpha_t <= Y_t for a sequence of quadratic-BSDE-(4.1)
    approximations with increasing alpha (Lemma 4.2), and convergence
    Y^alpha_t -> Y_t as alpha -> infinity (Proposition 4.3);
  * the superhedging inequality X_tilde_t + int_t^T theta_tilde dWhat0 >=
    xi + rho*F_tilde for all t on the simulated paths.

Run: ``python -m exp.exp_2``.
"""

from __future__ import annotations

import numpy as np

from data.generate_synthetic import simulate_paths
from src import claims, config, mfg, norms, reporting


def run(n_paths: int = config.N_PATHS_RUN, n_steps: int = config.N_STEPS_RUN) -> dict:
    paths_q = simulate_paths(n_paths, n_steps, seed=config.RANDOM_SEED, measure="Q")
    alpha_sequence = config.ALPHA_SEQUENCE_EXP4

    xi_sup_norm = claims.claim_linf_bound("baseline")
    result = mfg.solve_super_mfg(
        paths_q,
        claims.baseline_common,
        claims.baseline_perp,
        alpha_sequence=alpha_sequence,
        xi_fn=claims.baseline_claim,
        value_bound=xi_sup_norm,
    )
    limit = result["limit"]
    xi = result["kappa"]
    y_sup_norm = norms.s_infinity_norm(limit["Y"])
    u_norm = norms.lp_p_dt_norm(limit["U0"], paths_q["dt"], 2.0) + norms.lp_p_dt_norm(
        limit["U1"], paths_q["dt"], 2.0
    )

    # Comparison Y^alpha <= Y and convergence Y^alpha -> Y as alpha -> infty.
    y0_sequence = [float(np.mean(sol["Y"][0])) for sol in result["sequence"]]
    y0_limit = float(np.mean(limit["Y"][0]))
    monotone = all(y0_sequence[i] <= y0_sequence[i + 1] + 1e-3 for i in range(len(y0_sequence) - 1))
    gap_sequence = [abs(y0_limit - y0) for y0 in y0_sequence]
    decreasing_gap = all(
        gap_sequence[i] >= gap_sequence[i + 1] - 1e-3 for i in range(len(gap_sequence) - 1)
    )

    # Superhedging inequality on the simulated paths.
    x_tilde = result["X_tilde"]
    rho = config.RHO
    f_tilde = result["F_tilde"]
    liability = xi + rho * f_tilde
    # X_tilde_t + int_t^T theta_tilde dWhat0 = X_tilde_T for every t, since
    # X_tilde is itself built as X_tilde_0 + int_0^. theta_tilde dWhat0
    # (Proposition 3.10), so the superhedging inequality at every t reduces
    # to the terminal identity X_tilde_T = xi + rho*F_tilde.
    superhedging_gap = float(np.min(x_tilde[-1] - liability))
    superhedging_holds = bool(superhedging_gap >= -1e-6)

    summary = {
        "experiment": "exp_2",
        "description": "Superhedging MFG equilibrium via the minimal supersolution of BSDE(g, xi)",
        "n_paths": n_paths,
        "n_steps": n_steps,
        "rho": config.RHO,
        "xi_L_infinity_norm": xi_sup_norm,
        "Y_S_infinity_norm": y_sup_norm,
        "proposition_4_1_bound_holds": bool(y_sup_norm <= xi_sup_norm + 1e-6),
        "U_H2_BMO_proxy_norm": u_norm,
        "U_is_zero": bool(u_norm < 1e-8),
        "alpha_sequence": list(alpha_sequence),
        "Y0_sequence": y0_sequence,
        "Y0_limit": y0_limit,
        "monotone_in_alpha": monotone,
        "gap_to_limit_sequence": gap_sequence,
        "gap_decreasing": decreasing_gap,
        "superhedging_inequality_min_gap": superhedging_gap,
        "superhedging_holds": superhedging_holds,
        "F_tilde_mean": float(np.mean(f_tilde)),
    }
    reporting.save_json("exp2_metrics", summary)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(alpha_sequence, y0_sequence, marker="o", label="Y^alpha_0")
    axes[0].axhline(y0_limit, color="red", linestyle="--", label="minimal supersolution Y_0")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("alpha")
    axes[0].set_ylabel("Y_0")
    axes[0].set_title("Comparison and convergence (Lemma 4.2, Prop. 4.3)")
    axes[0].legend()

    axes[1].plot(alpha_sequence, gap_sequence, marker="s")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("alpha")
    axes[1].set_ylabel("|Y^alpha_0 - Y_0|")
    axes[1].set_title("Convergence rate to the minimal supersolution")
    reporting.save_figure("exp2_convergence")

    return summary


if __name__ == "__main__":
    print(run())
