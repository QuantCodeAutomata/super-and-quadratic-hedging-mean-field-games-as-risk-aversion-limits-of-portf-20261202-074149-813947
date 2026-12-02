"""Mean-field equilibrium (MFE) construction via the T^{-1} mapping.

Implements Corollary 3.14 (ExpMFG), Proposition 3.10 (SuperMFG, with
delta=0, gamma=0) and Corollary 3.18 (QH-MFG, with delta=0, gamma=0) of the
inverse shifting Lemma 3.3. For all three games the explicit methodology of
exp_1/exp_2/exp_3 gives the mean-field term as

    F_tilde = E[delta + int_0^T theta_tilde_s dWhat0_s | F^0_T]
            = delta + int_0^T Pi^0(theta_tilde)_s dWhat0_s,

using that Pi^0 is the orthogonal L^2(P x dt) projection onto F^0-predictable
processes and that the idiosyncratic noise is independent of the common
noise (so a stochastic integral against the F^0-adapted driver Ŵ^0,
conditioned on F^0_T, equals the integral of the Pi^0-projected integrand;
Remark/Notation 3.2 and Lemma A.1 of the paper).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src import config
from src.bsde_regression import (
    exponential_generator,
    quadratic_only_generator,
    solve_bsde,
    zero_generator,
)
from src.projections import predictable_projection_pi0
from src.superhedge import minimal_supersolution


def apply_t_inverse(
    z_bar: np.ndarray,
    paths: dict,
    rho: float,
    *,
    y_bar: np.ndarray | None = None,
    delta: float = 0.0,
    degree: int = config.BASIS_DEGREE,
) -> dict:
    """Apply the T^{-1} mapping of Lemma 3.3 with gamma = 0.

    Parameters
    ----------
    z_bar: (n_steps+1, n_paths) strategy process fed into T^{-1} (theta^xi
        for ExpMFG, or the BSDE Z-component for SuperMFG/QH-MFG).
    paths: path dictionary (same measure under which z_bar was computed).
    rho: competition weight (deterministic in this replication, so
        E[rho] = rho and rho is never equal to 1 by construction).
    y_bar: optional (n_steps+1, n_paths) BSDE Y-component; when given, the
        wealth/price process X_tilde = y_bar + delta + int Phi dWhat0 is
        also returned (Proposition 3.10 / Corollary 3.18).
    delta: F_0-measurable initial capital (a float here, since F_0 is
        trivial in this replication).
    degree: polynomial regression degree used by Pi^0.

    Returns dict with theta_tilde, Phi, F_tilde_process, F_tilde (terminal
    value), and X_tilde (None if y_bar is None).
    """
    if abs(1.0 - rho) < 1e-8:
        raise ValueError("E[rho] must not equal 1 (Assumption 2.2)")
    pi0_z_bar = predictable_projection_pi0(z_bar, paths, degree=degree)
    phi_process = (rho / (1.0 - rho)) * pi0_z_bar
    theta_tilde = z_bar + phi_process

    n_steps = paths["dWhat0"].shape[0]
    n_paths = z_bar.shape[1]
    dWhat0 = paths["dWhat0"]

    capital_increment = np.zeros((n_steps + 1, n_paths))
    capital_increment[0] = delta
    capital_increment[1:] = delta + np.cumsum(phi_process[:n_steps] * dWhat0, axis=0)

    pi0_theta_tilde = predictable_projection_pi0(theta_tilde, paths, degree=degree)
    f_tilde_process = np.zeros((n_steps + 1, n_paths))
    f_tilde_process[0] = delta
    f_tilde_process[1:] = delta + np.cumsum(pi0_theta_tilde[:n_steps] * dWhat0, axis=0)

    x_tilde = None if y_bar is None else y_bar + capital_increment

    return {
        "theta_tilde": theta_tilde,
        "Phi": phi_process,
        "Pi0_z_bar": pi0_z_bar,
        "Pi0_theta_tilde": pi0_theta_tilde,
        "F_tilde_process": f_tilde_process,
        "F_tilde": f_tilde_process[-1],
        "X_tilde": x_tilde,
        "B_process": capital_increment,
    }


def solve_exp_mfg(
    paths: dict,
    xi_fn: Callable[[dict], np.ndarray],
    alpha: float,
    *,
    rho: float = config.RHO,
    x0: float = config.X0,
    phi: float = config.PHI,
    degree: int = config.BASIS_DEGREE,
    value_bound: float | None = None,
) -> dict:
    """Mean-field equilibrium of ExpMFG(xi, alpha) via Corollary 3.14.

    Solves BSDE (3.28) with terminal kappa = xi, forms the single-agent
    optimal strategy theta^xi = Z^xi + phi/alpha, and applies T^{-1}.
    ``value_bound``, when given (||xi||_{L^infty(F_T)}, Proposition 4.1), is
    forwarded to ``solve_bsde`` to clip the per-step Y against its own a
    priori bound and so curb the explicit scheme's drift (see
    ``solve_bsde``'s docstring).
    """
    kappa = xi_fn(paths)
    generator = exponential_generator(alpha, phi)
    bsde = solve_bsde(
        paths, kappa, generator, degree=degree, driver_increment_key="dWhat0",
        value_bound=value_bound,
    )
    theta_xi = bsde["Z"] + phi / alpha
    result = apply_t_inverse(theta_xi, paths, rho, delta=x0, degree=degree)
    result.update({"bsde": bsde, "theta_xi": theta_xi, "kappa": kappa, "alpha": alpha})
    return result


def solve_quadratic_building_block(
    paths: dict,
    kappa: np.ndarray,
    alpha: float,
    *,
    degree: int = config.BASIS_DEGREE,
    clip_to_range: bool = True,
    value_bound: float | None = None,
) -> dict:
    """Solve BSDE (4.1): dY^a = -(alpha/2)|U^a|^2 dt + Z^a dWhat0 + U^a dWperp.

    ``paths`` must be simulated under the measure Q, under which What0 is a
    driftless Q-Brownian motion and (4.1) is solved with no phi-drift term
    (``bsde_regression.quadratic_only_generator``). This is the building
    block used for the SuperMFG minimal supersolution (large alpha,
    Proposition 4.3) and for the infinite/vanishing risk aversion limit
    experiments (exp_4, exp_5).

    ``clip_to_range`` is passed through to ``solve_bsde``: it must stay
    ``True`` for the large-alpha regime of exp_2/exp_4, where the
    regression-overshoot safeguard is needed for stability (see
    ``solve_bsde``'s docstring), but should be set to ``False`` for the
    vanishing risk-aversion limit of exp_5, where alpha is small and the
    comparison target is the un-clipped zero-generator BSDE (3.48)
    (``solve_qh_mfg`` always uses ``clip_to_range=False``): leaving the clip
    on for small alpha introduces an alpha-independent regression bias that
    masks the O(alpha) rate of Proposition 4.6.
    """
    generator = quadratic_only_generator(alpha)
    return solve_bsde(
        paths, kappa, generator, degree=degree, driver_increment_key="dWhat0",
        clip_to_range=clip_to_range, value_bound=value_bound,
    )


def solve_super_mfg(
    paths_q: dict,
    common_part_fn: Callable[[np.ndarray], np.ndarray],
    perp_part_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    rho: float = config.RHO,
    degree: int = config.BASIS_DEGREE,
    alpha_sequence: tuple[float, ...] | None = None,
    xi_fn: Callable[[dict], np.ndarray] | None = None,
    value_bound: float | None = None,
) -> dict:
    """Mean-field equilibrium of SuperMFG(xi) via the minimal supersolution.

    ``xi = common_part_fn(S_T) + perp_part_fn(Wperp0_T, Wperp1_T)`` must be
    additively separable in the tradable/non-tradable terminal risk (true of
    every claim in ``src.claims``). ``paths_q`` must be simulated under the
    equivalent martingale measure Q. The minimal supersolution of BSDE(g,
    xi) (g(u)=0 if u=0, +infty otherwise, Section 4) is then available in
    closed form (``src.superhedge.minimal_supersolution``), since the
    generator forces U = 0 and the superhedging duality over the unspanned
    risk reduces to a supremum over deterministic substitutes (see
    ``src.superhedge`` module docstring). T^{-1} is applied with delta=0
    (Proposition 3.10).

    When ``alpha_sequence`` is given, also returns, purely as a numerical
    convergence diagnostic for exp_2/exp_4/exp_8 (not used for the MFE
    itself), the corresponding sequence of quadratic-BSDE-(4.1)
    approximations (``xi_fn`` must then be given too, evaluated on
    ``paths_q``, which the quadratic BSDE solver also treats as its
    reference path dictionary).
    """
    limit_sol = minimal_supersolution(paths_q, common_part_fn, perp_part_fn)
    kappa = common_part_fn(paths_q["S"][-1]) + perp_part_fn(
        paths_q["Wperp0"][-1], paths_q["Wperp1"][-1]
    )
    result = apply_t_inverse(
        limit_sol["Z"], paths_q, rho, y_bar=limit_sol["Y"], delta=0.0, degree=degree
    )
    sequence_solutions = []
    if alpha_sequence is not None:
        xi_kappa = kappa if xi_fn is None else xi_fn(paths_q)
        for alpha in alpha_sequence:
            sol = solve_quadratic_building_block(
                paths_q, xi_kappa, alpha, degree=degree, value_bound=value_bound,
            )
            sequence_solutions.append({"alpha": alpha, **sol})
    result.update({"kappa": kappa, "limit": limit_sol, "sequence": sequence_solutions})
    return result


def solve_qh_mfg(
    paths_q: dict,
    xi_fn: Callable[[dict], np.ndarray],
    *,
    rho: float = config.RHO,
    degree: int = config.BASIS_DEGREE,
) -> dict:
    """Mean-field equilibrium of QH-MFG(xi) via the zero-generator BSDE (3.48).

    ``paths_q`` must be simulated under the equivalent martingale measure Q
    (``data.generate_synthetic.simulate_paths(..., measure="Q")``), under
    which BSDE (3.48) is a pure martingale-representation problem
    (Y_t = E^Q[xi | F_t]). Applies T^{-1} with delta=0.
    """
    kappa = xi_fn(paths_q)
    generator = zero_generator()
    bsde = solve_bsde(
        paths_q, kappa, generator, degree=degree, driver_increment_key="dWhat0",
        clip_to_range=False,
    )
    result = apply_t_inverse(bsde["Z"], paths_q, rho, y_bar=bsde["Y"], delta=0.0, degree=degree)
    result.update({"bsde": bsde, "kappa": kappa})
    return result


def mckean_vlasov_fixed_point_qh(
    paths_q: dict,
    xi_fn: Callable[[dict], np.ndarray],
    *,
    rho: float = config.RHO,
    f_init: float = 0.0,
    max_iter: int = 15,
    tol: float = 1e-4,
    degree: int = config.BASIS_DEGREE,
) -> dict:
    """Picard iteration verifying uniqueness of the McKean-Vlasov BSDE (3.49).

    Same scheme as ``mckean_vlasov_fixed_point`` but for the zero-generator
    BSDE (3.48) under Q: at each step solve BSDE(0, xi + rho*F_k) and update
    F_{k+1} from the resulting strategy. Because the generator is zero
    (affine in the terminal condition), Z^{xi+rho*F} = Z^xi for every
    deterministic F (adding a deterministic constant to the terminal
    condition changes Y by that constant but leaves its martingale
    representation Z, U unchanged), so the update map F_k -> F_{k+1} does
    not depend on F_k at all here: the fixed point is reached after a single
    iteration from any starting guess, giving an explicit uniqueness check
    for this linear case (contrasting with the genuinely nonlinear Picard
    recursion of ``mckean_vlasov_fixed_point`` for ExpMFG).
    """
    xi = xi_fn(paths_q)
    f_k = f_init
    history = [f_k]
    for _ in range(max_iter):
        kappa = xi + rho * f_k
        generator = zero_generator()
        bsde = solve_bsde(
            paths_q, kappa, generator, degree=degree, driver_increment_key="dWhat0",
            clip_to_range=False,
        )
        pi0_z = predictable_projection_pi0(bsde["Z"], paths_q, degree=degree)
        n_steps = paths_q["dWhat0"].shape[0]
        theta_tilde = bsde["Z"] + (rho / (1.0 - rho)) * pi0_z
        pi0_theta = predictable_projection_pi0(theta_tilde, paths_q, degree=degree)
        f_next_process = np.cumsum(pi0_theta[:n_steps] * paths_q["dWhat0"], axis=0)
        f_next = float(np.mean(f_next_process[-1]))
        history.append(f_next)
        if abs(f_next - f_k) < tol:
            f_k = f_next
            break
        f_k = f_next
    return {"f_fixed_point": f_k, "history": history, "theta": theta_tilde, "bsde": bsde}


def mckean_vlasov_fixed_point(
    paths: dict,
    xi_fn: Callable[[dict], np.ndarray],
    alpha: float,
    *,
    rho: float = config.RHO,
    x0: float = config.X0,
    phi: float = config.PHI,
    f_init: float = 0.0,
    max_iter: int = 15,
    tol: float = 1e-4,
    degree: int = config.BASIS_DEGREE,
    value_bound: float | None = None,
) -> dict:
    """Picard iteration verifying uniqueness of the McKean-Vlasov BSDE (3.35).

    Starting from a mean-field guess F_0 = ``f_init`` (a deterministic
    number, since F_0 is trivial here), repeatedly: (1) solve the
    single-agent BSDE (3.28) with terminal kappa = xi + rho * F_k; (2) form
    the resulting strategy theta = Z + phi/alpha; (3) update
    F_{k+1} = x0 + int Pi^0(theta) dWhat0 (its common-noise-conditional
    terminal value, averaged over paths since F_0 is trivial here so the
    mean-field term is deterministic). Converging from two different
    initial guesses to the same fixed point is the numerical uniqueness
    check requested by exp_1.
    """
    xi = xi_fn(paths)
    f_k = f_init
    history = [f_k]
    for _ in range(max_iter):
        kappa = xi + rho * f_k
        generator = exponential_generator(alpha, phi)
        iter_bound = None if value_bound is None else value_bound + abs(rho * f_k)
        bsde = solve_bsde(
            paths, kappa, generator, degree=degree, driver_increment_key="dWhat0",
            value_bound=iter_bound,
        )
        theta = bsde["Z"] + phi / alpha
        pi0_theta = predictable_projection_pi0(theta, paths, degree=degree)
        n_steps = paths["dWhat0"].shape[0]
        f_next_process = x0 + np.cumsum(pi0_theta[:n_steps] * paths["dWhat0"], axis=0)
        f_next = float(np.mean(f_next_process[-1]))
        history.append(f_next)
        if abs(f_next - f_k) < tol:
            f_k = f_next
            break
        f_k = f_next
    return {"f_fixed_point": f_k, "history": history, "theta": theta, "bsde": bsde}
