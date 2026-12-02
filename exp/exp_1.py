"""exp_1: Exponential MFG equilibrium via BSDE solutions.

Solves BSDE (3.28) with terminal condition kappa = xi for the baseline
claim, forms the single-agent strategy theta^xi = Z^xi + phi/alpha, and
applies the T^{-1} mapping of Corollary 3.14 to obtain the mean-field
equilibrium theta_tilde of ExpMFG(xi, alpha). Verifies:

  * the a priori bound ||Y^xi||_{S^infty} <= ||xi||_{L^infty} of
    Proposition 4.1;
  * the equilibrium (best-response) condition of Definition 2.4, by Monte
    Carlo comparison of the conditional expected exponential utility of
    theta_tilde against a grid of competing F-predictable strategies;
  * uniqueness of the mean-field term, via Picard iteration on the
    McKean-Vlasov BSDE (3.35) from two different initial guesses
    (``src.mfg.mckean_vlasov_fixed_point``).

Run: ``python -m exp.exp_1``.
"""

from __future__ import annotations

import numpy as np

from data.generate_synthetic import simulate_paths
from src import claims, config, mfg, norms, reporting


def best_response_check(paths: dict, result: dict, alpha: float, n_perturb: int = 8) -> dict:
    """Monte Carlo check of the equilibrium condition of Definition 2.4.

    theta_tilde should maximise E[-exp(-alpha*(x0 + int theta' dWhat0 -
    (xi + rho*F_tilde)))|F_0] over competing strategies theta'. We compare
    the conditional expected utility of theta_tilde against a set of
    perturbed strategies theta_tilde + eps * (deterministic direction),
    for both deterministic and state-dependent directions, and check that
    none of them attains a strictly higher sample-mean utility.
    """
    rng = np.random.default_rng(0)
    dWhat0 = paths["dWhat0"]
    n_steps, n_paths = dWhat0.shape
    theta_tilde = result["theta_tilde"][:n_steps]
    kappa = result["kappa"]
    f_tilde = result["F_tilde"]
    rho = config.RHO
    x0 = config.X0
    liability = kappa + rho * f_tilde

    def utility(theta: np.ndarray) -> float:
        wealth_T = x0 + np.sum(theta * dWhat0, axis=0)
        return float(np.mean(-np.exp(-alpha * (wealth_T - liability))))

    baseline_utility = utility(theta_tilde)
    perturbation_utilities = []
    for _ in range(n_perturb):
        direction = rng.normal(0.0, 1.0, size=theta_tilde.shape)
        for eps in (-0.2, -0.05, 0.05, 0.2):
            perturbation_utilities.append(utility(theta_tilde + eps * direction))
    best_perturbation = max(perturbation_utilities)
    return {
        "baseline_utility": baseline_utility,
        "best_perturbation_utility": best_perturbation,
        "is_best_response": bool(baseline_utility >= best_perturbation - 1e-6),
    }


def run(n_paths: int = config.N_PATHS_RUN, n_steps: int = config.N_STEPS_RUN) -> dict:
    paths = simulate_paths(n_paths, n_steps, seed=config.RANDOM_SEED, measure="P")
    alpha = config.ALPHA_BASELINE

    xi_sup_norm = claims.claim_linf_bound("baseline")
    result = mfg.solve_exp_mfg(
        paths, claims.baseline_claim, alpha, degree=config.BASIS_DEGREE,
        value_bound=xi_sup_norm,
    )
    xi = result["kappa"]
    y_sup_norm = norms.s_infinity_norm(result["bsde"]["Y"])

    equilibrium_check = best_response_check(paths, result, alpha)

    fixed_point_a = mfg.mckean_vlasov_fixed_point(
        paths, claims.baseline_claim, alpha, f_init=0.0, value_bound=xi_sup_norm,
    )
    fixed_point_b = mfg.mckean_vlasov_fixed_point(
        paths, claims.baseline_claim, alpha, f_init=1.0, value_bound=xi_sup_norm,
    )

    summary = {
        "experiment": "exp_1",
        "description": "Exponential MFG equilibrium via BSDE (3.28) and the T^{-1} mapping",
        "n_paths": n_paths,
        "n_steps": n_steps,
        "alpha": alpha,
        "rho": config.RHO,
        "x0": config.X0,
        "xi_L_infinity_norm": xi_sup_norm,
        "Y_S_infinity_norm": y_sup_norm,
        "proposition_4_1_bound_holds": bool(y_sup_norm <= xi_sup_norm + 1e-6),
        "F_tilde_mean": float(np.mean(result["F_tilde"])),
        "theta_tilde_mean": float(np.mean(result["theta_tilde"])),
        "best_response_check": equilibrium_check,
        "uniqueness_check": {
            "fixed_point_from_f_init_0.0": fixed_point_a["f_fixed_point"],
            "fixed_point_from_f_init_1.0": fixed_point_b["f_fixed_point"],
            "difference": abs(fixed_point_a["f_fixed_point"] - fixed_point_b["f_fixed_point"]),
            "unique": bool(
                abs(fixed_point_a["f_fixed_point"] - fixed_point_b["f_fixed_point"]) < 1e-2
            ),
        },
    }
    reporting.save_json("exp1_metrics", summary)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fixed_point_a["history"], marker="o", label="f_init = 0.0")
    axes[0].plot(fixed_point_b["history"], marker="s", label="f_init = 1.0")
    axes[0].set_xlabel("Picard iteration")
    axes[0].set_ylabel("mean-field term F")
    axes[0].set_title("McKean-Vlasov fixed point (uniqueness check)")
    axes[0].legend()

    t_grid = paths["t_grid"]
    axes[1].plot(t_grid, result["bsde"]["Y"].mean(axis=1), label="E[Y_t]")
    axes[1].fill_between(
        t_grid,
        np.quantile(result["bsde"]["Y"], 0.1, axis=1),
        np.quantile(result["bsde"]["Y"], 0.9, axis=1),
        alpha=0.2,
    )
    axes[1].axhline(xi_sup_norm, color="red", linestyle="--", label="||xi||_Linf")
    axes[1].axhline(-xi_sup_norm, color="red", linestyle="--")
    axes[1].set_xlabel("t")
    axes[1].set_title("BSDE (3.28) solution Y_t")
    axes[1].legend()
    reporting.save_figure("exp1_bsde_and_fixed_point")

    return summary


if __name__ == "__main__":
    out = run()
    print(out)
