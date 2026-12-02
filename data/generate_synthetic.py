"""Simulated Brownian-motion paths for the financial market of Section 2.1.

The paper studies a mean-field game on an abstract filtered probability
space carrying independent Brownian motions W^0 (common, traded), W^perp,0
(common, non-traded) and W^perp,1 (idiosyncratic); see paper_pipeline's
``data_requirements``. There is no real-world market data in this paper: its
results are theorems about BSDEs on a simulated probability space, so the
only "data" an experiment needs is a Monte Carlo sample of these driving
Brownian motions and the induced risky-asset path. This module is the single
place that draws such samples.
"""

from __future__ import annotations

import numpy as np

from src import config


def simulate_paths(
    n_paths: int,
    n_steps: int,
    *,
    t_horizon: float = config.T_HORIZON,
    sigma: float = config.SIGMA,
    phi: float = config.PHI,
    s0: float = config.S0,
    seed: int = config.RANDOM_SEED,
    measure: str = "P",
) -> dict:
    """Simulate independent Brownian motions and the risky-asset path.

    Parameters
    ----------
    n_paths: number of Monte Carlo paths.
    n_steps: number of time steps on [0, T] (grid has n_steps + 1 points).
    t_horizon, sigma, phi, s0: market parameters (``src.config``).
    seed: base seed for the random generator.
    measure: ``"P"`` simulates under the physical measure (drift ``phi`` in
        W^0, so ``dS = diag(S) sigma (phi dt + dW^0)``). ``"Q"`` simulates
        under the equivalent martingale measure of (3.3): since the market
        price of risk ``phi`` is deterministic and the auxiliary BSDE (3.4)
        with terminal value 0 has the deterministic solution U^0 = 0 (its
        generator at z = u = 0 already matches the deterministic ODE
        Y'_t = -phi^2/2, so this constant pair solves it by uniqueness),
        the perpendicular Brownian motions are unaffected by the measure
        change and only the drift of W^0 is removed, i.e. S is a driftless
        geometric Brownian motion under Q driven by the Q-Brownian motion
        What0.

    Returns a dict with:
        t_grid: (n_steps+1,) time grid.
        dt: scalar step size.
        dW0, dWperp0, dWperp1: (n_steps, n_paths) Brownian increments.
        W0, Wperp0, Wperp1: (n_steps+1, n_paths) Brownian paths (W_0 = 0).
        What0: (n_steps+1, n_paths) path of Ŵ^0_t = W^0_t + phi t (a
            Q-Brownian motion; under P it is the drift-shifted process that
            drives the wealth equation dX = theta dŴ^0).
        dWhat0: (n_steps, n_paths) increments of What0.
        S: (n_steps+1, n_paths) risky-asset path.
    """
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be positive integers")
    if measure not in ("P", "Q"):
        raise ValueError("measure must be 'P' or 'Q'")

    rng = np.random.default_rng(seed)
    dt = t_horizon / n_steps
    t_grid = np.linspace(0.0, t_horizon, n_steps + 1)

    shape = (n_steps, n_paths)
    dW0 = rng.normal(0.0, np.sqrt(dt), size=shape)
    dWperp0 = rng.normal(0.0, np.sqrt(dt), size=shape)
    dWperp1 = rng.normal(0.0, np.sqrt(dt), size=shape)

    def _cumulate(increments: np.ndarray) -> np.ndarray:
        path = np.zeros((n_steps + 1, n_paths))
        path[1:] = np.cumsum(increments, axis=0)
        return path

    W0 = _cumulate(dW0)
    Wperp0 = _cumulate(dWperp0)
    Wperp1 = _cumulate(dWperp1)

    if measure == "P":
        # Ŵ^0_t = W^0_t + phi t is the drift-shifted driver of the wealth
        # equation under the physical measure P.
        What0 = W0 + phi * t_grid[:, None]
        log_increments = sigma * dW0 - 0.5 * sigma**2 * dt + sigma * phi * dt
    else:
        # Under Q the driver What0 is itself a driftless Q-Brownian motion
        # (dW0 here already represents dŴ^0 under Q), and S is a driftless
        # geometric Brownian motion.
        What0 = W0.copy()
        log_increments = sigma * dW0 - 0.5 * sigma**2 * dt

    dWhat0 = np.diff(What0, axis=0)
    log_S = np.log(s0) + _cumulate(log_increments)
    S = np.exp(log_S)

    return {
        "t_grid": t_grid,
        "dt": dt,
        "dW0": dW0,
        "dWperp0": dWperp0,
        "dWperp1": dWperp1,
        "W0": W0,
        "Wperp0": Wperp0,
        "Wperp1": Wperp1,
        "What0": What0,
        "dWhat0": dWhat0,
        "S": S,
        "measure": measure,
    }
