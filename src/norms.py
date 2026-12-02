"""Monte Carlo estimators of the function-space norms used throughout the paper.

Custom implementations (no quantitative library computes BMO or S^p norms of
BSDE solutions): S^infty, S^p(P), and a practical H^2_BMO proxy used to check
the a priori bounds of Proposition 4.1 and the convergence rates of Section 4.
"""

from __future__ import annotations

import numpy as np

from src.projections import predictable_projection_pi0
from src.regression_basis import polynomial_design_matrix, regress


def s_infinity_norm(y: np.ndarray) -> float:
    """||Y||_{S^infty} = ess sup_{t,omega} |Y_t(omega)|, estimated by the sample max."""
    return float(np.max(np.abs(y)))


def s_p_norm(y: np.ndarray, p: float) -> float:
    """||Y||_{S^p(P)} = E[sup_t |Y_t|^p]^{1/p}, estimated by Monte Carlo."""
    running_sup = np.max(np.abs(y), axis=0)
    return float(np.mean(running_sup**p) ** (1.0 / p))


def lp_p_dt_norm(z: np.ndarray, dt: float, p: float) -> float:
    """||Z||_{L^p(P x dt)} = E[int_0^T |Z_s|^p ds]^{1/p}, estimated by Monte Carlo."""
    time_integral = np.sum(np.abs(z) ** p, axis=0) * dt
    return float(np.mean(time_integral) ** (1.0 / p))


def h2_bmo_norm(z: np.ndarray, paths: dict, degree: int = 2) -> float:
    """Practical proxy for ||Z||_{H^2_BMO(P)}.

    ||Z||^2_{H^2_BMO} = sup_t || E[int_t^T |Z_s|^2 ds | F_t] ||_{L^infty}.
    For each t_i we estimate the conditional expectation of the remaining
    quadratic variation by regressing the path-wise forward sum
    sum_{j>=i} Z_j^2 dt onto a polynomial basis of the full Markov state
    (S_i, Wperp0_i, Wperp1_i), and approximate the essential supremum over
    omega by the sample maximum of the fitted values. The BMO norm is the
    square root of the maximum over i of this quantity.
    """
    n_rows = z.shape[0]
    dt = paths["dt"]
    squared = z**2
    # Forward (remaining) cumulative sum of dt * Z_j^2 for j >= i.
    reversed_cumsum = np.cumsum(squared[::-1], axis=0)[::-1] * dt
    what0_grid = paths["What0"][:n_rows]
    wperp0_grid = paths["Wperp0"][:n_rows]
    wperp1_grid = paths["Wperp1"][:n_rows]
    worst = 0.0
    for i in range(n_rows):
        design = polynomial_design_matrix(
            [what0_grid[i], wperp0_grid[i], wperp1_grid[i]], degree=degree
        )
        fitted = regress(reversed_cumsum[i], design)
        worst = max(worst, float(np.max(fitted)))
    return float(np.sqrt(max(worst, 0.0)))


def pi0_strategy(z: np.ndarray, paths: dict, degree: int = 2) -> np.ndarray:
    """Convenience wrapper around ``predictable_projection_pi0``."""
    return predictable_projection_pi0(z, paths, degree=degree)
