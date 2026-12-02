"""The marginal utility-based pricing measure Q^xi of Section 5, Eq. (5.1).

Custom implementation (paper Eq. (5.1), (5.4)): Q^xi is defined by the
Girsanov density

    dQ^xi/dP|_{F_t} = E(-int_0^. phi_s dW^0_s + alpha int_0^. U^xi_s . dWperp_s)_t,

where (Y^xi, Z^xi, U^xi) solves BSDE (3.28) with kappa = xi. Rather than
resimulating a new SDE under Q^xi (which would require solving the
path-dependent forward SDE with drift alpha*U^xi, itself only known as a
regression fit on the original paths), Q^xi-conditional expectations are
computed on the *same* P-simulated paths by a Bayes/importance-weighted
regression: for an F_i-measurable candidate state and an F_{i+1}-measurable
target Y_{i+1},

    E^{Q^xi}[Y_{i+1} | F_i] = E^P[Y_{i+1} w_{i+1} | F_i] / E^P[w_{i+1} | F_i],

both conditional expectations on the right being estimated by polynomial
least-squares regression on the Markov state (What0_i, Wperp0_i, Wperp1_i),
since w (the Girsanov density process) is itself a P-martingale so that
E^P[w_{i+1} | F_i] = w_i. This is the standard importance-weighted
Longstaff-Schwartz technique for pricing under a measure change without
resimulating the state process.
"""

from __future__ import annotations

import numpy as np

from src import config
from src.regression_basis import polynomial_design_with_gradient, regress_with_gradient

Generator = None  # unused, kept for symmetry with bsde_regression


def girsanov_weight_process(
    paths: dict, phi: float, u0_xi: np.ndarray, u1_xi: np.ndarray, alpha: float
) -> np.ndarray:
    """F_i-measurable density w_i = dQ^xi/dP|_{F_i}, i = 0, ..., n_steps (Eq. 5.1).

    ``u0_xi``, ``u1_xi`` are the (n_steps+1, n_paths) U-components of the
    BSDE (3.28) solution for xi (last row unused, as returned by
    ``src.bsde_regression.solve_bsde``). Computed via the exact exponential
    martingale formula for the stochastic exponential E(M)_t = exp(M_t -
    0.5*[M,M]_t) with M_t = -int phi dW^0 + alpha int U^xi . dWperp.
    """
    dt = paths["dt"]
    dW0 = paths["dW0"]
    dWperp0 = paths["dWperp0"]
    dWperp1 = paths["dWperp1"]
    n_steps, n_paths = dW0.shape

    martingale_increment = (
        -phi * dW0 + alpha * u0_xi[:n_steps] * dWperp0 + alpha * u1_xi[:n_steps] * dWperp1
    )
    quad_var_increment = (
        phi**2 * dt + alpha**2 * (u0_xi[:n_steps] ** 2 + u1_xi[:n_steps] ** 2) * dt
    )
    log_w = np.zeros((n_steps + 1, n_paths))
    log_w[1:] = np.cumsum(martingale_increment - 0.5 * quad_var_increment, axis=0)
    return np.exp(log_w)


def solve_linear_bsde_weighted(
    paths: dict,
    terminal_payoff: np.ndarray,
    weight_process: np.ndarray,
    *,
    degree: int = config.BASIS_DEGREE,
) -> dict:
    """Zero-generator BSDE (5.4) under Q^xi: Y^(1)_t = E^{Q^xi}[B | F_t].

    Returns Y, Z, U0, U1 (shape (n_steps+1, n_paths)), the Q^xi-martingale
    representation of B with respect to (What0, Wperp0, Wperp1).
    """
    n_steps = paths["dW0"].shape[0]
    n_paths = paths["dW0"].shape[1]
    what0_grid = paths["What0"]
    wperp0_grid = paths["Wperp0"]
    wperp1_grid = paths["Wperp1"]

    Y = np.zeros((n_steps + 1, n_paths))
    Z = np.zeros((n_steps + 1, n_paths))
    U0 = np.zeros((n_steps + 1, n_paths))
    U1 = np.zeros((n_steps + 1, n_paths))
    Y[-1] = terminal_payoff

    for i in range(n_steps - 1, -1, -1):
        state = [what0_grid[i], wperp0_grid[i], wperp1_grid[i]]
        design, gradients = polynomial_design_with_gradient(state, degree=degree)
        w_next = weight_process[i + 1]
        numerator_target = Y[i + 1] * w_next

        num_fit, num_partials = regress_with_gradient(numerator_target, design, gradients)
        den_fit, den_partials = regress_with_gradient(w_next, design, gradients)
        den_fit = np.clip(den_fit, 1e-6, None)

        m_i = num_fit / den_fit
        m_i = np.clip(m_i, Y[i + 1].min(), Y[i + 1].max())

        partials = []
        for num_p, den_p in zip(num_partials, den_partials):
            partials.append((num_p * den_fit - num_fit * den_p) / den_fit**2)
        z_i, u0_i, u1_i = (np.clip(p, -config.Z_U_CLIP, config.Z_U_CLIP) for p in partials)

        Y[i] = m_i
        Z[i] = z_i
        U0[i] = u0_i
        U1[i] = u1_i

    return {"t_grid": paths["t_grid"], "Y": Y, "Z": Z, "U0": U0, "U1": U1}
