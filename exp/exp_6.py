"""exp_6: Gateaux expansion of the exponential MFE strategy (Proposition 5.2).

Verifies that the mean-field equilibrium strategy of ExpMFG(xi, alpha) admits
a first-order expansion in the perturbation size epsilon when the liability
is perturbed from xi to xi + epsilon*B (page 39-41; Section 5, Eq. (5.4)).
The first-order coefficient Z^(1) is the martingale representation of B
under the marginal utility-based pricing measure Q^xi (Eq. (5.1)), and the
derivative of the MFE strategy is Dtheta_tilde^xi[B] = Z^(1) +
(rho/(1-rho)) Pi^0(Z^(1)) (Corollary 3.14-style T^{-1} mapping with the
mean-field term evaluated under P, methodology item 4 of exp_6).
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from data.generate_synthetic import simulate_paths
from src import claims, config, mfg, norms, reporting
from src.bsde_regression import exponential_generator, solve_bsde
from src.measure_change import girsanov_weight_process, solve_linear_bsde_weighted
from src.projections import predictable_projection_pi0


def _gateaux_derivative(paths: dict, bsde_xi: dict, b_fn, alpha: float, rho: float) -> dict:
    """Dtheta_tilde^xi[B] via the linear BSDE (5.4) under Q^xi."""
    weight = girsanov_weight_process(paths, config.PHI, bsde_xi["U0"], bsde_xi["U1"], alpha)
    b_payoff = b_fn(paths)
    first_order = solve_linear_bsde_weighted(paths, b_payoff, weight, degree=config.BASIS_DEGREE)
    pi0_z1 = predictable_projection_pi0(first_order["Z"], paths, degree=config.BASIS_DEGREE)
    derivative = first_order["Z"] + (rho / (1.0 - rho)) * pi0_z1
    return {"first_order": first_order, "derivative": derivative, "weight": weight}


def run(n_paths: int = config.N_PATHS_RUN, n_steps: int = config.N_STEPS_RUN) -> dict:
    """Run the Gateaux-expansion verification and save artifacts."""
    paths = simulate_paths(n_paths, n_steps, measure="P")
    dt = paths["dt"]
    alpha = config.ALPHA_BASELINE
    rho = config.RHO

    base_bound = claims.claim_linf_bound("baseline")
    base = mfg.solve_exp_mfg(paths, claims.baseline_claim, alpha, rho=rho, value_bound=base_bound)
    theta_base = base["theta_tilde"]

    scenarios = {
        "replicable": claims.perturbation_replicable,
        "nonreplicable": claims.perturbation_nonreplicable,
    }

    results = {
        "experiment": "exp_6",
        "description": "Gateaux expansion of the exponential MFE strategy (Proposition 5.2)",
        "n_paths": n_paths,
        "n_steps": n_steps,
        "alpha": alpha,
        "rho": rho,
        "epsilon_sequence": list(config.EPSILON_SEQUENCE_EXP6),
        "scenarios": {},
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (label, b_fn) in zip(axes, scenarios.items()):
        gateaux = _gateaux_derivative(paths, base["bsde"], b_fn, alpha, rho)
        derivative = gateaux["derivative"]
        u1_norm = norms.lp_p_dt_norm(gateaux["first_order"]["U1"], dt, 2.0)
        u0_norm = norms.lp_p_dt_norm(gateaux["first_order"]["U0"], dt, 2.0)

        b_linf_for_bound = claims.claim_linf_bound(label)
        errors = []
        for eps in config.EPSILON_SEQUENCE_EXP6:
            perturbed_claim = claims.combine(claims.baseline_claim, b_fn, weight_b=eps)
            perturbed_bound = base_bound + abs(eps) * b_linf_for_bound
            perturbed = mfg.solve_exp_mfg(
                paths, perturbed_claim, alpha, rho=rho, value_bound=perturbed_bound,
            )
            finite_diff = (perturbed["theta_tilde"] - theta_base) / eps
            error = norms.lp_p_dt_norm(finite_diff - derivative, dt, 1.0)
            errors.append(error)

        c_bmo_proxy = norms.h2_bmo_norm(
            np.sqrt(alpha**2 * (base["bsde"]["U0"] ** 2 + base["bsde"]["U1"] ** 2)), paths
        )
        b_linf = claims.claim_linf_bound(label)
        radius_estimate = 1.0 / (8.0 * alpha * max(c_bmo_proxy, 1e-6) * b_linf)

        results["scenarios"][label] = {
            "U1_L2_Pxdt_norm_of_first_order": u1_norm,
            "U0_L2_Pxdt_norm_of_first_order": u0_norm,
            "finite_difference_error_L1_Pxdt": errors,
            "error_shrinks_with_epsilon": bool(errors[-1] < errors[0]),
            "error_ratio_to_epsilon": [e / eps for e, eps in zip(errors, config.EPSILON_SEQUENCE_EXP6)],
            "c_bmo_proxy_of_Qxi_kernel": c_bmo_proxy,
            "B_Linf_bound": b_linf,
            "convergence_radius_estimate_C_B": radius_estimate,
        }

        ax.loglog(config.EPSILON_SEQUENCE_EXP6, errors, "o-")
        ax.set_xlabel("epsilon")
        ax.set_ylabel("||(theta(xi+eB)-theta(xi))/e - Dtheta[B]||_{L^1(Pxdt)}")
        ax.set_title(f"First-order expansion error ({label} B)")

    reporting.save_figure("exp6_gateaux_expansion")
    reporting.save_json("exp6_metrics", results)
    return results


if __name__ == "__main__":
    print(run())
