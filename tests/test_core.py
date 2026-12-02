"""Unit tests of the shared BSDE / mean-field-game pipeline (src/).

These run on small synthetic Monte Carlo samples (see ``conftest.py``) and
check the paper's structural properties -- signs, bounds, absence of
look-ahead, basic equilibrium identities -- rather than reproducing exact
published numbers (the paper gives none: it is a purely theoretical article).
"""

from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic import simulate_paths
from src import claims, config, mfg, norms, projections, regression_basis, superhedge
from src.bsde_regression import exponential_generator, solve_bsde, zero_generator


def test_simulate_paths_shapes_and_martingale_moments(small_paths_p):
    paths = small_paths_p
    n_steps, n_paths = paths["dW0"].shape
    assert n_steps == 12
    assert n_paths == 400
    assert paths["W0"].shape == (13, 400)
    assert np.allclose(paths["W0"][0], 0.0)
    # Brownian increments have zero mean and variance dt (law of large numbers).
    assert abs(paths["dW0"].mean()) < 0.05
    assert abs(paths["dW0"].var() - paths["dt"]) < 0.05 * paths["dt"] + 1e-3


def test_simulate_paths_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        simulate_paths(0, 10)
    with pytest.raises(ValueError):
        simulate_paths(10, 0)
    with pytest.raises(ValueError):
        simulate_paths(10, 10, measure="R")


def test_baseline_claim_is_bounded(small_paths_p):
    xi = claims.baseline_claim(small_paths_p)
    bound = claims.claim_linf_bound("baseline")
    assert np.all(np.abs(xi) <= bound + 1e-9)


def test_regression_recovers_linear_function():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    y = rng.normal(size=2000)
    design = regression_basis.polynomial_design_matrix([x, y], degree=1)
    target = 2.0 + 3.0 * x - 1.5 * y
    fitted = regression_basis.regress(target, design)
    assert np.max(np.abs(fitted - target)) < 1e-8


def test_regress_with_gradient_matches_known_quadratic():
    rng = np.random.default_rng(1)
    x = rng.normal(size=3000)
    y = rng.normal(size=3000)
    design, gradients = regression_basis.polynomial_design_with_gradient([x, y], degree=2)
    target = 1.0 + 2.0 * x + 0.5 * x**2 + 3.0 * x * y
    fitted, (dfx, dfy) = regression_basis.regress_with_gradient(target, design, gradients)
    assert np.max(np.abs(fitted - target)) < 1e-6
    assert np.max(np.abs(dfx - (2.0 + x + 3.0 * y))) < 1e-6
    assert np.max(np.abs(dfy - (3.0 * x))) < 1e-6


def test_zero_generator_bsde_is_martingale_representation(small_paths_q):
    paths = small_paths_q
    xi = claims.perturbation_replicable(paths)
    bsde = solve_bsde(paths, xi, zero_generator(), degree=1)
    # Y is a martingale under the zero generator: E[Y_t] constant over t.
    means = bsde["Y"].mean(axis=1)
    assert np.max(np.abs(means - means[-1])) < 0.15
    assert np.allclose(bsde["Y"][-1], xi)


def test_exponential_bsde_satisfies_a_priori_bound(small_paths_p):
    paths = small_paths_p
    xi = claims.baseline_claim(paths)
    bound = claims.claim_linf_bound("baseline")
    bsde = solve_bsde(paths, xi, exponential_generator(alpha=2.0, phi=config.PHI), degree=1)
    assert norms.s_infinity_norm(bsde["Y"]) <= bound + 1e-6


def test_predictable_projection_removes_idiosyncratic_dependence(small_paths_p):
    paths = small_paths_p
    # z depends only on the idiosyncratic noise: Pi^0(z) should be ~ its mean.
    z = np.tanh(paths["Wperp1"])
    pi0_z = projections.predictable_projection_pi0(z, paths, degree=2)
    assert np.std(pi0_z[-1]) < np.std(z[-1])


def test_t_inverse_rejects_rho_equal_one(small_paths_p):
    paths = small_paths_p
    z = np.zeros_like(paths["What0"])
    with pytest.raises(ValueError):
        mfg.apply_t_inverse(z, paths, rho=1.0)


def test_solve_exp_mfg_f_tilde_matches_projected_integral(small_paths_p):
    paths = small_paths_p
    result = mfg.solve_exp_mfg(paths, claims.baseline_claim, alpha=2.0, degree=1)
    n_steps = paths["dWhat0"].shape[0]
    manual = config.X0 + np.sum(
        result["Pi0_theta_tilde"][:n_steps] * paths["dWhat0"], axis=0
    )
    assert np.max(np.abs(manual - result["F_tilde"])) < 1e-8


def test_minimal_supersolution_bounded_and_u_zero(small_paths_q):
    paths = small_paths_q
    sol = superhedge.minimal_supersolution(paths, claims.baseline_common, claims.baseline_perp)
    bound = claims.claim_linf_bound("baseline")
    assert norms.s_infinity_norm(sol["Y"]) <= bound + 1e-6
    assert np.all(sol["U0"] == 0.0)
    assert np.all(sol["U1"] == 0.0)


def test_minimal_supersolution_dominates_claim_at_maturity(small_paths_q):
    paths = small_paths_q
    xi = claims.baseline_common(paths["S"][-1]) + claims.baseline_perp(
        paths["Wperp0"][-1], paths["Wperp1"][-1]
    )
    sol = superhedge.minimal_supersolution(paths, claims.baseline_common, claims.baseline_perp)
    assert np.all(sol["Y"][-1] >= xi - 1e-6)


def test_solve_qh_mfg_y_is_q_martingale(small_paths_q):
    result = mfg.solve_qh_mfg(small_paths_q, claims.perturbation_replicable, degree=1)
    means = result["bsde"]["Y"].mean(axis=1)
    assert np.max(np.abs(means - means[-1])) < 0.2


def test_s_p_and_lp_norms_nonnegative_and_monotone_in_scale(small_paths_p):
    z = small_paths_p["Wperp0"]
    n1 = norms.s_p_norm(z, 1.0)
    n2 = norms.s_p_norm(2.0 * z, 1.0)
    assert n1 >= 0.0
    assert n2 == pytest.approx(2.0 * n1, rel=1e-6)
