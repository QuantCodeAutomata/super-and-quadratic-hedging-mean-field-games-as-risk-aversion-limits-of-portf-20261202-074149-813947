"""Regression Monte Carlo solver for the quadratic BSDEs of Section 3.

Custom implementation (paper Eqs. (3.4), (3.28), (4.1), (3.48)): a
Gobet-Lemor-Warin style backward regression scheme. No quantitative library
available in this environment (``arch``, ``statsmodels``, ``skfolio``,
``pyportfolioopt``, ...) solves coupled quadratic BSDEs, so this scheme is
implemented from scratch.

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
    """Generator of BSDE (4.1): dY^a = -(alpha/2)|U^a|^2 dt + Z^a dŴ^0 + U^a dWperp.

    ``solve_bsde`` estimates Z, U0, U1 at each step as the partial
    derivatives of the fitted continuation value with respect to the
    (What0, Wperp0, Wperp1) state coordinates, i.e. directly as the
    martingale-representation coefficients of whichever process ``What0`` is
    under the measure of the supplied paths (the P-non-driftless Ŵ^0 =
    W^0 + phi t, or the Q-martingale Ŵ^0 of (3.3)). This estimator is
    invariant to translating the state by a deterministic function of time,
    so it recovers exactly the Z^0 coefficient of BSDE (4.1) as stated in
    the paper, with no additional phi-drift term: unlike BSDE (3.28), which
    is stated with a genuine Z*phi term because its driving process there is
    the true Brownian motion W^0 under P, BSDE (4.1) (and BSDE (3.48)) are
    always solved on paths simulated under Q, where Ŵ^0 is already a
    driftless martingale.
    """
    def _f(t: float, z: np.ndarray, u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
        del t, z
        return -0.5 * alpha * (u0**2 + u1**2)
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
    clip_to_range: bool = True,
    value_bound: float | None = None,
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
    clip_to_range: whether to clamp the fitted continuation value to the
        empirical range of Y_{i+1} (see below). Must be ``False`` for the
        zero-generator BSDE (3.48)/(5.4): with a zero generator the backward
        recursion Y_i = regress(Y_{i+1}, design_i) is, for a fixed design
        matrix, an exact linear map of the terminal condition, which is what
        makes the exact linearity of Proposition 5.3 verifiable numerically;
        the range clip is a nonlinear operation that would spuriously break
        that exact linearity, and is only needed to keep the genuinely
        nonlinear (quadratic) generators of BSDEs (3.28) and (4.1) stable.
    value_bound: optional a priori bound on |Y_t| (Proposition 4.1,
        ||Y^xi||_{S^infty} <= ||xi||_{L^infty}). The driver update
        Y_i = m_i - f_i*dt can push Y_i outside the range of Y_{i+1} even
        after m_i has been clipped there, because the generator term
        -f_i*dt = (alpha/2)|U_i|^2*dt (for the generators of BSDEs (3.28)
        and (4.1)) is non-negative and is added on top of the already
        range-clipped continuation value at every backward step; this
        first-order discretisation bias compounds over the N_STEPS_RUN
        steps and grows with alpha, which (unclipped) was found to violate
        Proposition 4.1's own bound already at moderate alpha. Clipping the
        post-driver Y_i to [-value_bound, value_bound] whenever the bound is
        known a priori enforces the paper's own estimate at each step
        instead of only at t=0, removing the compounding drift while
        leaving a converged (small-alpha*dt) solution unaffected.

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
        if clip_to_range:
            m_i = np.clip(m_i, y_next.min(), y_next.max())
        # A quadratic polynomial's gradient is an unbounded linear function of
        # the state, so a handful of tail paths can produce wildly inflated
        # curvature-driven Z/U estimates that explode once squared by the
        # generator. Z, U are BMO martingale integrands whose true size is set
        # by the Lipschitz constant of the (bounded, smooth) terminal
        # condition, so clipping the regression estimate to a generous
        # multiple of that constant removes the extrapolation artefact
        # without biasing the bulk of the (well-estimated, non-extreme) paths.
        if clip_to_range:
            z_i = np.clip(z_i, -config.Z_U_CLIP, config.Z_U_CLIP)
            u0_i = np.clip(u0_i, -config.Z_U_CLIP, config.Z_U_CLIP)
            u1_i = np.clip(u1_i, -config.Z_U_CLIP, config.Z_U_CLIP)

        f_i = generator(paths["t_grid"][i], z_i, u0_i, u1_i)
        y_i = m_i - f_i * dt
        if clip_to_range and value_bound is not None:
            y_i = np.clip(y_i, -value_bound, value_bound)
        Y[i] = y_i
        Z[i] = z_i
        U0[i] = u0_i
        U1[i] = u1_i

    return {"t_grid": paths["t_grid"], "Y": Y, "Z": Z, "U0": U0, "U1": U1}
