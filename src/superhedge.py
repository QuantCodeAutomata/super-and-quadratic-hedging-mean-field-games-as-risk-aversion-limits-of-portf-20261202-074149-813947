"""Minimal supersolution of BSDE(g, xi) with g(u) = 0 if u = 0, +infinity
otherwise (Section 4, before Proposition 4.1; this is BSDE(g, xi) of
Definition 2.6's SuperMFG).

Custom implementation (paper Section 4, superhedging duality under an
unspanned/non-traded risk factor; no quantitative library computes minimal
supersolutions of singular BSDEs). Confirmed via a Context7 library search
that neither ``arch``, ``statsmodels`` nor any portfolio-optimisation library
in the allowed list solves this problem.

Because g forces U == 0 (any nonzero U has infinite running cost, so a
minimal supersolution must use U = 0 a.e.), the superhedging condition
collapses to: find the smallest F_0-capital Y_0 and an F-predictable Z such
that

    Y_0 + int_0^T Z_s dWhat0_s >= xi   a.s.

i.e. a superhedging price in a market where only Ŵ^0 (and, dynamically, the
information carried by the idiosyncratic/common-perp paths) can be traded,
while Wperp itself cannot be used as a hedging instrument. Changing the law
of Wperp alone (leaving Ŵ^0 a Q-Brownian motion, since the auxiliary BSDE
(3.4) used to define Q has U^0 = 0, see ``data.generate_synthetic``) is an
admissible equivalent change of measure, and such changes can concentrate
arbitrarily close to any deterministic path of Wperp. By the classical
superhedging duality for claims with an unspanned risk factor, the minimal
supersolution is therefore the conditional essential supremum of the claim
over all deterministic substitutes for the future Wperp path:

    Y_t = ess sup_{p in R^{d_perp0+d_perp1}} E^Q[ xi(Ŵ^0_{[0,T]}, p) | F_t ].

For every claim used in this replication, xi = common_part(S_T) +
perp_part(Wperp0_T, Wperp1_T) is additively separable in the tradable and
non-tradable terminal risk, so the supremum over p and the Q-conditional
expectation over the future Ŵ^0-increment decouple:

    Y_t = E^Q[common_part(S_T) | F_t] + sup_p perp_part(p).

The first term is a European-option-style conditional expectation of a
function of Ŵ^0_T, computed by Gauss-Hermite quadrature over the Gaussian
future increment; the second term is a one-off supremum over a bounded grid
(perp_part is bounded and saturating -- see ``src.claims``).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src import config

TermFn = Callable[[np.ndarray], np.ndarray]


def _gauss_hermite_nodes(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes/weights for E[f(Z)], Z ~ N(0,1), via physicists' Gauss-Hermite rule."""
    nodes, weights = np.polynomial.hermite.hermgauss(n)
    z = nodes * np.sqrt(2.0)
    w = weights / np.sqrt(np.pi)
    return z, w


def perp_supremum(perp_part_fn: TermFn, *, bound: float = 8.0, grid_size: int = 4001) -> float:
    """sup_{p0, p1} perp_part_fn(p0, p1) over a bounded grid (perp_part saturates)."""
    grid = np.linspace(-bound, bound, grid_size)
    p0, p1 = np.meshgrid(grid, grid)
    values = perp_part_fn(p0.ravel(), p1.ravel())
    return float(np.max(values))


def common_conditional_expectation(
    common_part_fn: TermFn,
    what0_t: np.ndarray,
    time_to_maturity: np.ndarray,
    *,
    sigma: float = config.SIGMA,
    s0: float = config.S0,
    t_horizon: float = config.T_HORIZON,
    quad_points: int = 25,
) -> np.ndarray:
    """E^Q[common_part_fn(S_T) | Ŵ^0_t = what0_t] for each (what0_t, time_to_maturity).

    Under Q (``data.generate_synthetic.simulate_paths(measure="Q")``), Ŵ^0 is
    a driftless Q-Brownian motion and S_T = s0 * exp(sigma * Ŵ^0_T -
    0.5*sigma^2*T), so Ŵ^0_T | Ŵ^0_t = what0_t + sqrt(T-t) * Z with Z ~
    N(0,1); the expectation is evaluated by Gauss-Hermite quadrature.
    """
    z_nodes, weights = _gauss_hermite_nodes(quad_points)
    tau = np.maximum(time_to_maturity, 0.0)
    # Shape (n_samples, quad_points) via broadcasting.
    what0_T = what0_t[:, None] + np.sqrt(tau)[:, None] * z_nodes[None, :]
    log_s = np.log(s0) + sigma * what0_T - 0.5 * sigma**2 * t_horizon
    s_t = np.exp(log_s)
    payoff = common_part_fn(s_t.ravel()).reshape(s_t.shape)
    return payoff @ weights


def minimal_supersolution(
    paths_q: dict,
    common_part_fn: TermFn,
    perp_part_fn: TermFn,
    *,
    quad_points: int = 25,
    perp_bound: float = 8.0,
    perp_grid_size: int = 4001,
    fd_eps: float = 1e-3,
) -> dict:
    """Minimal supersolution (Y, Z, U=0) of BSDE(g, xi), xi = common + perp.

    ``paths_q`` must be simulated under the measure Q (``measure="Q"``), so
    that ``paths_q["What0"]`` is a driftless Q-Brownian motion. Returns a
    dict with Y, Z (shape (n_steps+1, n_paths), Z's last row is zero/unused),
    U0, U1 (identically zero, since the generator forces U = 0), and the
    time grid.
    """
    t_grid = paths_q["t_grid"]
    what0 = paths_q["What0"]
    n_steps_p1, n_paths = what0.shape

    perp_sup = perp_supremum(perp_part_fn, bound=perp_bound, grid_size=perp_grid_size)

    Y = np.zeros((n_steps_p1, n_paths))
    Z = np.zeros((n_steps_p1, n_paths))
    for i in range(n_steps_p1):
        tau = np.full(n_paths, t_grid[-1] - t_grid[i])
        base = common_conditional_expectation(
            common_part_fn, what0[i], tau, quad_points=quad_points
        )
        Y[i] = base + perp_sup
        if i < n_steps_p1 - 1:
            up = common_conditional_expectation(
                common_part_fn, what0[i] + fd_eps, tau, quad_points=quad_points
            )
            down = common_conditional_expectation(
                common_part_fn, what0[i] - fd_eps, tau, quad_points=quad_points
            )
            Z[i] = (up - down) / (2.0 * fd_eps)

    return {
        "t_grid": t_grid,
        "Y": Y,
        "Z": Z,
        "U0": np.zeros_like(Y),
        "U1": np.zeros_like(Y),
        "perp_supremum": perp_sup,
    }
