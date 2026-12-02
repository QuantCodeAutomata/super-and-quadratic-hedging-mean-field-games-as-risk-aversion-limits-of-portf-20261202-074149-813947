"""Regression Monte Carlo solver for the quadratic BSDEs of Section 3.

Custom implementation (paper Eqs. (3.4), (3.28), (4.1), (3.48)): a
Gobet-Lemor-Warin style backward regression scheme. Confirmed by a library
search (Context7) that no quantitative library in use here solves coupled
quadratic BSDEs; this is implemented from scratch.

All of these BSDEs share the generic form

    dY_t = f(t, Z_t, U_t) dt + Z_t dW^0_t + U_t . dW^perp_t,   Y_T = kappa,

where U = (U^0, U^1) are the common-perp and idiosyncratic-perp components.
Given the terminal condition and the generator f, the backward Euler
conditional-expectation recursion is

    Y_i = E[Y_{i+1} | F_i] - f(t_i, Z_i, U_i) * dt,

with Z_i, U^0_i, U^1_i estimated via the standard martingale-representation
regression estimators Z_i ~ E[Y_{i+1} dW^0_i | F_i] / dt (and analogously for
U^0_i, U^1_i), which are exact to leading order in dt by the Ito isometry.
Both conditional expectations are estimated at each step by ordinary least
squares regression of the path-wise quantities onto a polynomial basis of
the Markov state (S_i, Wperp0_i, Wperp1_i).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src import config
from src.regression_basis import polynomial_design_with_gradient, regress_with_gradient

Generator = Callable[[float, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def exponential_generator(alpha: float, phi: float) -> Generator:
    """Generator of BSDE (3.28): z*phi + phi^2/(2 alpha) - (alpha/2)(u0^2+u1^2)."""
    def _f(t: float, z: np.ndarray, u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
        return z * phi + (phi**2) / (2.0 * alpha) - 0.5 * alpha * (u0**2 + u1**2)
    return _f


def quadratic_only_generator(alpha: float) -> Generator:
    """Generator used to solve BSDE (4.1) by the same P-driftless-W^0 recursion
    as ``exponential_generator``.

    BSDE (4.1) is stated in the paper driven by the P-non-driftless process
    Ŵ^0_t = W^0_t + phi*t: dY^a = -(alpha/2)|U^a|^2 dt + Z^a dŴ^0 + U^a dWperp.
    The backward regression recursion of ``solve_bsde`` always treats its
    driving process as a P-martingale (it sets Y_i = E[Y_{i+1}|F_i] -
    f_i*dt with no drift correction), which only holds for the dW^0-driven
    representation obtained by substituting dŴ^0 = dW^0 + phi*dt:

        dY^a = (Z^a*phi - (alpha/2)|U^a|^2) dt + Z^a dW^0 + U^a dWperp.

    This generator is exactly ``exponential_generator`` without its
    deterministic phi^2/(2*alpha) term, so (Z^a, U^a) coincide with (Z^xi,
    U^xi) of BSDE (3.28) and Y^xi = Y^a - phi^2*(T-t)/(2*alpha).
    """
    def _f(t: float, z: np.ndarray, u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
        return z * config.PHI - 0.5 * alpha * (u0**2 + u1**2)
    return _f


def zero_generator() -> Generator:
    """The zero generator of BSDE (3.48) under the measure Q."""
    def _f(t: float, z: np.ndarray, u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
        return np.zeros_like(z)
    return _f


def solve_bsde(
    paths: dict,
    terminal_payoff: np.ndarray,
    generator: Generator,
    *,
    degree: int = config.BASIS_DEGREE,
    driver_increment_key: str = "dWhat0",
) -> dict:
    """Solve a quadratic BSDE by backward regression Monte Carlo.

    The Markov state used for every regression is the triple of driving
    Brownian motions themselves, (What0_i, Wperp0_i, Wperp1_i) (What0 is
    Ŵ^0 under P, or the Q-Brownian motion when ``paths`` was simulated under
    Q). At each backward step i we fit the continuation value
    m_i(w0, p0, p1) = E[Y_{i+1} | state_i = (w0, p0, p1)] by polynomial
    least squares and read off the martingale-representation triple as the
    partial derivatives of the fitted polynomial, evaluated at each
    sample's own state:

        Z_i   = d m_i / d w0,   U^0_i = d m_i / d p0,   U^1_i = d m_i / d p1.

    This is the stable analogue of the naive increment-regression estimator
    Z_i ~ regress(Y_{i+1} dW_i / dt, basis), whose variance scales like
    1/dt and explodes when fed back through the quadratic generator.

    Parameters
    ----------
    paths: path dictionary from ``data.generate_synthetic.simulate_paths``.
    terminal_payoff: (n_paths,) array, the terminal condition kappa.
    generator: callable f(t, z, u0, u1) -> array, the BSDE driver.
    degree: polynomial regression degree.
    driver_increment_key: which W^0-increment array drives Y (``dWhat0`` for
        BSDEs expressed through Ŵ^0 under P or Q).

    Returns a dict with Y, Z, U0, U1 arrays of shape (n_steps+1, n_paths)
    (Z, U0, U1 have an unused zero last row, kept for shape alignment) and
    the time grid.
    """
    n_steps = paths["dW0"].shape[0]
    n_paths = paths["dW0"].shape[1]
    dt = paths["dt"]
    what0_grid = paths["What0"]
    wperp0_grid = paths["Wperp0"]
    wperp1_grid = paths["Wperp1"]
    del driver_increment_key  # kept for API stability; the driver is always What0

    Y = np.zeros((n_steps + 1, n_paths))
    Z = np.zeros((n_steps + 1, n_paths))
    U0 = np.zeros((n_steps + 1, n_paths))
    U1 = np.zeros((n_steps + 1, n_paths))

    Y[-1] = terminal_payoff

    for i in range(n_steps - 1, -1, -1):
        state = [what0_grid[i], wperp0_grid[i], wperp1_grid[i]]
        design, gradients = polynomial_design_with_gradient(state, degree=degree)
        y_next = Y[i + 1]
        m_i, (z_i, u0_i, u1_i) = regress_with_gradient(y_next, design, gradients)
        # m_i estimates E[Y_{i+1} | F_i], a true conditional expectation that
        # must lie within the empirical range of Y_{i+1} (the maximum
        # principle underlying Proposition 4.1's ||Y||_{S^infty} <=
        # ||xi||_{L^infty} bound). A least-squares polynomial fit is not
        # itself a conditional-expectation operator and can extrapolate
        # beyond that range; clipping to [min, max] removes this
        # regression-overshoot artefact without altering the generator.
        m_i = np.clip(m_i, y_next.min(), y_next.max())
        # A quadratic polynomial's gradient is an unbounded linear function of
        # the state, so a handful of tail paths can produce wildly inflated
        # curvature-driven Z/U estimates that explode once squared by the
        # generator. Z, U are BMO martingale integrands whose true size is set
        # by the Lipschitz constant of the (bounded, smooth) terminal
        # condition, so clipping the regression estimate to a generous
        # multiple of that constant removes the extrapolation artefact
        # without biasing the bulk of the (well-estimated, non-extreme) paths.
        z_i = np.clip(z_i, -config.Z_U_CLIP, config.Z_U_CLIP)
        u0_i = np.clip(u0_i, -config.Z_U_CLIP, config.Z_U_CLIP)
        u1_i = np.clip(u1_i, -config.Z_U_CLIP, config.Z_U_CLIP)

        f_i = generator(paths["t_grid"][i], z_i, u0_i, u1_i)
        Y[i] = m_i - f_i * dt
        Z[i] = z_i
        U0[i] = u0_i
        U1[i] = u1_i

    return {"t_grid": paths["t_grid"], "Y": Y, "Z": Z, "U0": U0, "U1": U1}
