"""Bounded contingent claims (Section 2.2: xi in L^infty(F_T)).

Each claim is a function of a simulated path dictionary (``data.
generate_synthetic.simulate_paths``) returning the terminal payoff on every
Monte Carlo path. All claims below are bounded functions of bounded or
capped underlyings, hence genuinely in L^infty(F_T) as the paper requires.
"""

from __future__ import annotations

import numpy as np

from src import config


def capped_call_payoff(paths: dict, strike: float = config.STRIKE,
                        cap: float = config.CAP_LEVEL,
                        smoothing: float = config.PAYOFF_SMOOTHING) -> np.ndarray:
    """A bounded, smoothed European call payoff: cap * sigmoid((S_T-K)/smoothing).

    The exact collar min(max(S_T-K,0),cap) is kinked at S_T=K and S_T=K+cap;
    a kinked terminal condition is poorly approximated by the low-degree
    global polynomial regression used by the backward scheme of
    ``src.bsde_regression`` (overshoot/Gibbs-type bias near the kinks that
    compounds backward in time). This logistic collar has the same bounded
    ("capped call") shape required by the implementation notes while being
    everywhere differentiable, which the regression basis can track
    accurately; it is not a value specified by the paper.
    """
    s_t = paths["S"][-1]
    return cap / (1.0 + np.exp(-(s_t - strike) / smoothing))


def baseline_claim(paths: dict) -> np.ndarray:
    """xi = smoothed_call(S_T, K) + kappa_common*tanh(Wperp0_T) + kappa_idio*tanh(Wperp1_T).

    Bounded F_T-measurable claim depending on the tradable price S_T, the
    common non-traded factor Wperp0_T, and the idiosyncratic factor
    Wperp1_T, so that the hedging residual U and the predictable projection
    Pi^0 (Remark/Notation 3.2) are both non-trivial. Not specified in the
    paper as a concrete numerical example; chosen to instantiate the general
    assumptions of Section 2.2.
    """
    call = capped_call_payoff(paths)
    common = config.KAPPA_COMMON * np.tanh(paths["Wperp0"][-1])
    idio = config.KAPPA_IDIO * np.tanh(paths["Wperp1"][-1])
    return call + common + idio


def claim_linf_bound(kind: str = "baseline") -> float:
    """Analytic ess-sup |.|_{L^infty(F_T)} bound for the named claim.

    These saturating payoffs (logistic collar, tanh) approach their bounds
    only as the underlying Gaussian/driftless-lognormal state tends to
    +-infinity, so a finite Monte Carlo sample never attains the true
    essential supremum; the analytic bound is used instead to check the a
    priori bound ||Y||_{S^infty} <= ||xi||_{L^infty} of Proposition 4.1.
    """
    if kind == "baseline":
        return config.CAP_LEVEL + config.KAPPA_COMMON + config.KAPPA_IDIO
    if kind == "replicable":
        return 1.0
    if kind == "nonreplicable":
        return config.B_NONREPLICABLE_SCALE
    raise ValueError(f"unknown claim kind: {kind}")


def zero_claim(paths: dict) -> np.ndarray:
    """The deterministic terminal condition kappa = 0 used in BSDE (3.4)."""
    return np.zeros(paths["S"].shape[1])


def perturbation_replicable(paths: dict, strike: float = config.B_REPLICABLE_STRIKE) -> np.ndarray:
    """B = tanh(S_T - K_B): depends only on the tradable asset (replicable)."""
    return np.tanh(paths["S"][-1] - strike)


def perturbation_nonreplicable(paths: dict, scale: float = config.B_NONREPLICABLE_SCALE) -> np.ndarray:
    """B = scale*tanh(Wperp1_T): depends only on idiosyncratic noise (non-replicable)."""
    return scale * np.tanh(paths["Wperp1"][-1])


def combine(claim_a, claim_b, weight_b: float = 1.0):
    """Return the claim ``xi + weight_b * B`` as a callable on path dicts."""
    def _combined(paths: dict) -> np.ndarray:
        return claim_a(paths) + weight_b * claim_b(paths)
    return _combined


# ---------------------------------------------------------------------------
# Additive (common, perp) decompositions xi = common_part(S_T) +
# perp_part(Wperp0_T, Wperp1_T), used by ``src.superhedge.minimal_supersolution``
# to compute the minimal supersolution of BSDE(g, xi) in closed form (the
# generator g forces U = 0, so only this additive split -- not a general
# feature of the paper's model -- is needed for the claims used here).
# ---------------------------------------------------------------------------

def baseline_common(s_t: np.ndarray) -> np.ndarray:
    """Tradable component of ``baseline_claim``: the smoothed capped call on S_T."""
    strike, cap, smoothing = config.STRIKE, config.CAP_LEVEL, config.PAYOFF_SMOOTHING
    return cap / (1.0 + np.exp(-(s_t - strike) / smoothing))


def baseline_perp(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Non-traded component of ``baseline_claim``: kappa_common*tanh(p0)+kappa_idio*tanh(p1)."""
    return config.KAPPA_COMMON * np.tanh(p0) + config.KAPPA_IDIO * np.tanh(p1)


def zero_common(s_t: np.ndarray) -> np.ndarray:
    return np.zeros_like(s_t)


def zero_perp(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    return np.zeros_like(p0)


def replicable_common(s_t: np.ndarray, strike: float = config.B_REPLICABLE_STRIKE) -> np.ndarray:
    """Tradable component of ``perturbation_replicable``: tanh(S_T - K_B)."""
    return np.tanh(s_t - strike)


def nonreplicable_perp(p0: np.ndarray, p1: np.ndarray, scale: float = config.B_NONREPLICABLE_SCALE) -> np.ndarray:
    """Non-traded component of ``perturbation_nonreplicable``: scale*tanh(p1)."""
    return scale * np.tanh(p1)


def combine_decomposition(common_a, perp_a, common_b, perp_b, weight_b: float = 1.0):
    """(common, perp) decomposition of ``combine(claim_a, claim_b, weight_b)``."""
    def _common(s_t: np.ndarray) -> np.ndarray:
        return common_a(s_t) + weight_b * common_b(s_t)

    def _perp(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        return perp_a(p0, p1) + weight_b * perp_b(p0, p1)

    return _common, _perp
