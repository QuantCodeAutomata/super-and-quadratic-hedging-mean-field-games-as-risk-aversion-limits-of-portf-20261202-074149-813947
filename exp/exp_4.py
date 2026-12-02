"""exp_4: infinite risk-aversion limit ExpMFG -> SuperMFG (Theorem 2.10).

For an increasing deterministic sequence alpha_n -> infinity, the
compensating capital process pi_tilde^alpha_n and optimal strategy
adjustment psi_tilde^alpha_n of ExpMFG(xi, alpha_n) are shown to converge to
the mean-field superhedging price process X_tilde^infty and strategy
theta_tilde^infty of SuperMFG(xi) (page 9, pages 33-34).

By Lemma 4.9 / Proposition 4.7 (page 34), (pi_tilde^alpha, psi_tilde^alpha) =
T^{-1}(Y^alpha, Z^alpha) where (Y^alpha, Z^alpha, U^alpha) solves the
quadratic BSDE (4.1) with terminal condition xi, and (X_tilde^infty,
theta_tilde^infty) = T^{-1}(Y^infty, Z^infty) where (Y^infty, Z^infty, 0) is
the minimal supersolution of BSDE(g, xi) (Section 4). Since T^{-1} is linear
and bounded (Lemma 3.3), convergence of the BSDE solutions along alpha_n
transfers directly to convergence of the mean-field quantities; this
experiment solves BSDE (4.1) for each alpha_n and the minimal supersolution
once, applies the same T^{-1} mapping to both, and measures the resulting
errors (research_objectives of exp_4).
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from data.generate_synthetic import simulate_paths
from src import claims, config, mfg, norms, reporting


def _variance_penalization(alpha: float, u0: np.ndarray, u1: np.ndarray, dt: float) -> np.ndarray:
    """A^n_t = (alpha/2) * int_0^t (|U0_s|^2 + |U1_s|^2) ds (Theorem 2.10, item 5)."""
    squared = u0**2 + u1**2
    cumulative = np.cumsum(squared, axis=0) * dt
    out = np.zeros_like(squared)
    out[1:] = 0.5 * alpha * cumulative[:-1]
    return out


def run(n_paths: int = config.N_PATHS_RUN, n_steps: int = config.N_STEPS_RUN) -> dict:
    """Run the infinite risk-aversion convergence check and save artifacts."""
    paths_q = simulate_paths(n_paths, n_steps, measure="Q")
    dt = paths_q["dt"]
    xi_sup_norm = claims.claim_linf_bound("baseline")

    limit = mfg.solve_super_mfg(
        paths_q,
        claims.baseline_common,
        claims.baseline_perp,
        rho=config.RHO,
        alpha_sequence=config.ALPHA_SEQUENCE_EXP4,
        xi_fn=claims.baseline_claim,
        value_bound=xi_sup_norm,
    )
    theta_inf = limit["theta_tilde"]
    x_inf = limit["X_tilde"]
    k_inf = limit["B_process"] - x_inf  # cumulative consumption K_tilde^infty

    alphas = []
    err_psi_lp = {p: [] for p in (0.5, 1.0, 1.5)}
    err_pi_sp = {p: [] for p in (1.0, 2.0)}
    err_consumption = []
    u_bmo_norm = []
    monotonicity_violation_frac = []
    y_means = []
    prev_y_mean = None

    for entry in limit["sequence"]:
        alpha = entry["alpha"]
        t_inv = mfg.apply_t_inverse(entry["Z"], paths_q, config.RHO, y_bar=entry["Y"], delta=0.0)
        psi = t_inv["theta_tilde"]
        pi = t_inv["X_tilde"]
        a_n = _variance_penalization(alpha, entry["U0"], entry["U1"], dt)

        alphas.append(alpha)
        for p in err_psi_lp:
            err_psi_lp[p].append(norms.lp_p_dt_norm(psi - theta_inf, dt, p))
        for p in err_pi_sp:
            err_pi_sp[p].append(norms.s_p_norm(pi - x_inf, p))
        err_consumption.append(norms.s_p_norm(a_n - k_inf, 1.0))
        u_bmo_norm.append(norms.h2_bmo_norm(np.sqrt(entry["U0"] ** 2 + entry["U1"] ** 2), paths_q))

        y_mean_t = entry["Y"].mean(axis=1)
        y_means.append(float(y_mean_t[0]))
        if prev_y_mean is not None:
            monotonicity_violation_frac.append(float(np.mean(y_mean_t < prev_y_mean - 1e-6)))
        prev_y_mean = y_mean_t

    y_inf_mean0 = float(limit["limit"]["Y"].mean(axis=1)[0])
    monotonic_to_limit = all(y <= y_inf_mean0 + 1e-3 for y in y_means)

    results = {
        "experiment": "exp_4",
        "description": "Infinite risk-aversion limit: ExpMFG -> SuperMFG (Theorem 2.10)",
        "n_paths": n_paths,
        "n_steps": n_steps,
        "rho": config.RHO,
        "alpha_sequence": list(alphas),
        "psi_minus_theta_inf_Lp_dt": {str(p): v for p, v in err_psi_lp.items()},
        "pi_minus_X_inf_Sp": {str(p): v for p, v in err_pi_sp.items()},
        "variance_penalization_minus_consumption_L1": err_consumption,
        "U_H2_BMO_norm": u_bmo_norm,
        "U_BMO_decays": bool(u_bmo_norm[-1] < u_bmo_norm[0]),
        "Y0_mean_sequence": y_means,
        "Y0_mean_limit": y_inf_mean0,
        "Y0_monotone_increasing_to_limit": monotonic_to_limit,
        "monotonicity_violation_fraction_consecutive": monotonicity_violation_frac,
        "errors_decrease_with_alpha": bool(err_psi_lp[1.0][-1] < err_psi_lp[1.0][0]),
    }
    reporting.save_json("exp4_metrics", results)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(alphas, err_psi_lp[1.0], "o-", label="L^1(Pxdt) error of psi")
    axes[0].plot(alphas, err_psi_lp[0.5], "s--", label="L^0.5(Pxdt) error of psi")
    axes[0].set_xlabel("alpha_n")
    axes[0].set_ylabel("||psi_tilde^alpha - theta_tilde^inf||")
    axes[0].set_title("Strategy convergence as alpha -> infinity")
    axes[0].legend()

    axes[1].plot(alphas, u_bmo_norm, "o-", color="darkred", label="||U^alpha||_H2BMO proxy")
    axes[1].set_xlabel("alpha_n")
    axes[1].set_ylabel("H2_BMO norm proxy")
    axes[1].set_title("Vanishing hedging residual U^alpha")
    axes[1].legend()
    reporting.save_figure("exp4_convergence")

    return results


if __name__ == "__main__":
    print(run())
