"""Polynomial regression basis used by the regression Monte Carlo BSDE solver.

Custom implementation: conditional expectations are estimated by ordinary
least squares regression of path-wise quantities onto polynomial functions
of the Markov state, following the Gobet-Lemor-Warin regression scheme for
backward stochastic differential equations (no quantitative library in the
allowed list implements coupled quadratic BSDE regression schemes; confirmed
via a library search before implementation).
"""

from __future__ import annotations

import numpy as np


def polynomial_design_matrix(state_vars: list[np.ndarray], degree: int = 2) -> np.ndarray:
    """Build a total-degree polynomial design matrix from state variables.

    Parameters
    ----------
    state_vars: list of 1-D arrays of equal length (one per state variable).
    degree: maximum total polynomial degree (1 or 2 supported).

    Returns an (n_samples, n_features) design matrix including the constant
    (intercept) column.
    """
    if degree not in (1, 2):
        raise ValueError("only total degree 1 or 2 is supported")
    n = len(state_vars[0])
    columns = [np.ones(n)]
    for x in state_vars:
        columns.append(x)
    if degree == 2:
        k = len(state_vars)
        for i in range(k):
            for j in range(i, k):
                columns.append(state_vars[i] * state_vars[j])
    return np.column_stack(columns)


def regress(targets: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Fitted values of the OLS regression of ``targets`` on ``design``."""
    coeffs, *_ = np.linalg.lstsq(design, targets, rcond=None)
    return design @ coeffs


def polynomial_design_with_gradient(
    state_vars: list[np.ndarray], degree: int = 2
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Design matrix together with its partial-derivative ("gradient") matrices.

    Returns ``(design, gradients)`` where ``gradients[m]`` has the same shape
    as ``design`` and satisfies ``gradients[m] @ coeffs`` = the pathwise
    derivative, with respect to state variable ``m``, of the polynomial
    ``design @ coeffs`` evaluated at each sample's own state. Used to
    estimate the BSDE martingale-representation components (Z, U0, U1) as
    derivatives of the fitted continuation-value polynomial, which avoids
    the O(1/dt) variance blow-up of the naive increment-regression
    estimator Z_i ~ regress(Y_{i+1} * dW_i / dt, basis).
    """
    if degree not in (1, 2):
        raise ValueError("only total degree 1 or 2 is supported")
    k = len(state_vars)
    n = len(state_vars[0])
    zeros = np.zeros(n)
    ones = np.ones(n)

    columns = [ones]
    grad_columns = [[zeros.copy() for _ in range(k)]]  # d(constant)/dx_m = 0

    for i in range(k):
        columns.append(state_vars[i])
        grad = [zeros.copy() for _ in range(k)]
        grad[i] = ones.copy()
        grad_columns.append(grad)

    if degree == 2:
        for i in range(k):
            for j in range(i, k):
                columns.append(state_vars[i] * state_vars[j])
                grad = [zeros.copy() for _ in range(k)]
                if i == j:
                    grad[i] = 2.0 * state_vars[i]
                else:
                    grad[i] = state_vars[j].copy()
                    grad[j] = state_vars[i].copy()
                grad_columns.append(grad)

    design = np.column_stack(columns)
    gradients = [np.column_stack([col[m] for col in grad_columns]) for m in range(k)]
    return design, gradients


def regress_with_gradient(
    targets: np.ndarray, design: np.ndarray, gradients: list[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fit ``targets`` on ``design`` and evaluate the fitted function and its
    partial derivatives (via ``gradients``) at each sample's own state."""
    coeffs, *_ = np.linalg.lstsq(design, targets, rcond=None)
    fitted = design @ coeffs
    partials = [grad @ coeffs for grad in gradients]
    return fitted, partials
