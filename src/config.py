"""Experiment parameters for the mean-field hedging game replication.

All parameters are module-level variables (no classes or dicts). Each is
annotated with its meaning, unit, and source (paper section/equation, or
"not specified in the paper" when the paper leaves a concrete numerical
choice open -- the paper is purely theoretical and gives no worked numerical
example).
"""

# ---------------------------------------------------------------------------
# Financial market (Section 2.1 of the paper: dS_t = diag(S_t) sigma_t
# (phi_t dt + dW^0_t), bounded F^0-predictable market price of risk phi and
# invertible volatility sigma). The paper does not fix a concrete market;
# constant scalar phi, sigma are the simplest admissible choice satisfying
# the stated boundedness/invertibility assumptions (not specified in the paper).
# ---------------------------------------------------------------------------
T_HORIZON = 1.0          # years, time horizon T (not specified in the paper)
SIGMA = 0.20             # volatility of the single risky asset (annualised, not specified)
PHI = 0.30               # constant market price of risk (Sharpe ratio), F^0-predictable (not specified)
S0 = 1.0                 # initial price of the risky asset (not specified)

# Dimensions: d^0 = 1 traded common noise, d_perp0 = 1 common non-traded noise,
# d_perp1 = 1 idiosyncratic noise (Section 2.1). Scalar dimensions keep the
# regression-based BSDE solver tractable while remaining a genuine instance
# of the general model.
D0 = 1
D_PERP0 = 1
D_PERP1 = 1

# ---------------------------------------------------------------------------
# Contingent claim xi = capped_call(S_T, K) + KAPPA_COMMON * tanh(Wperp0_T)
#                       + KAPPA_IDIO * tanh(Wperp1_T)   (bounded, L^infty(F_T))
# Section 2.2 only requires xi in L^infty(F_T), e.g. "a European option
# payoff" (implementation_notes of exp_1). The common- and idiosyncratic-noise
# terms are added so that the hedging residual U and the predictable
# projection Pi^0 (Remark/Notation 3.2) are both non-trivial; their presence
# is not specified in the paper and is a modelling choice made for this
# replication.
# ---------------------------------------------------------------------------
STRIKE = 1.0             # option strike K (not specified in the paper)
CAP_LEVEL = 0.5          # cap on the call payoff, keeps xi bounded (not specified)
PAYOFF_SMOOTHING = 0.08  # logistic smoothing width of the capped-call collar (not specified)
KAPPA_COMMON = 0.20      # weight of the common non-traded factor in xi (not specified)
KAPPA_IDIO = 0.15        # weight of the idiosyncratic factor in xi (not specified)

# Perturbation claim B used in the sensitivity experiments (Section 5).
B_REPLICABLE_STRIKE = 1.05     # strike of the replicable perturbation tanh(S_T - K_B) (not specified)
B_NONREPLICABLE_SCALE = 1.0    # scale of the non-replicable perturbation tanh(Wperp1_T) (not specified)

# ---------------------------------------------------------------------------
# Mean-field game parameters (Definition 2.4/2.6/2.8): competition weight rho
# with E[rho] != 1, initial capital x_0, risk aversion alpha. Section 5
# assumes F_0 trivial, i.e. rho, x_0, alpha deterministic; the same
# deterministic choice is used for exp_1-3 (the paper allows rho in
# L^infty(F_0) generally but gives no explicit value).
# ---------------------------------------------------------------------------
RHO = 0.30               # competition weight rho, E[rho] = RHO != 1 (not specified in the paper)
X0 = 0.10                # initial capital x_0 (not specified in the paper)
ALPHA_BASELINE = 2.0     # risk aversion alpha for ExpMFG in exp_1 (not specified in the paper)
SUPERHEDGING_ALPHA_LARGE = 2000.0  # large alpha approximating the minimal supersolution (Prop. 4.3)

# ---------------------------------------------------------------------------
# Monte Carlo / regression-BSDE discretisation. The paper's implementation
# notes (exp_1) explicitly sanction "numpy with a least-squares Monte Carlo
# approach (Longstaff-Schwartz style)" as an alternative to a deep BSDE
# network; this replication uses that alternative for speed and robustness
# (Gobet-Lemor-Warin regression scheme). Not specified in the paper.
# ---------------------------------------------------------------------------
N_STEPS_FULL = 60        # number of time steps on [0, T] for the main runs
N_PATHS_FULL = 6000      # number of Monte Carlo paths for the main runs
N_STEPS_RUN = N_STEPS_FULL   # time steps actually used (the full discretisation; every
                              # experiment in this replication completes in well under a
                              # minute, so no reduction was needed to fit the time budget)
N_PATHS_RUN = N_PATHS_FULL   # Monte Carlo paths actually used (the full sample size)
BASIS_DEGREE = 2         # total polynomial degree of the regression basis functions
RANDOM_SEED = 42         # base random seed for path simulation (not specified in the paper)
Z_U_CLIP = 5.0           # cap on the regression-estimated Z, U0, U1 integrands, a
                         # generous multiple of the terminal condition's Lipschitz
                         # constant that removes tail-extrapolation artefacts of the
                         # quadratic regression basis (not specified in the paper)

# ---------------------------------------------------------------------------
# exp_4: infinite risk-aversion limit ExpMFG -> SuperMFG (Theorem 2.10)
# ---------------------------------------------------------------------------
# The explicit backward-regression quadratic-BSDE scheme (src/bsde_regression.py)
# is numerically stable only while alpha * dt stays of order 1 (a standard
# stiffness restriction for explicit schemes applied to a generator quadratic
# in alpha); with N_STEPS_RUN steps this holds up to about alpha = 30-40, as
# verified against the closed-form limit of src.superhedge.minimal_supersolution.
# The paper (Theorem 2.10) only requires any sequence alpha_n -> infinity, "the
# rate at which alpha must increase to achieve convergence" being left open
# (Section 4), so the sequence below stays inside the verified-stable range.
ALPHA_SEQUENCE_EXP4 = (1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0)

# ---------------------------------------------------------------------------
# exp_5: vanishing risk-aversion limit ExpMFG -> QH-MFG with O(alpha) rate
# (Theorem 2.12)
# ---------------------------------------------------------------------------
ALPHA_SEQUENCE_EXP5 = (1.0, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001)

# ---------------------------------------------------------------------------
# exp_6: Gateaux expansion of the exponential MFE strategy (Proposition 5.2)
# ---------------------------------------------------------------------------
EPSILON_SEQUENCE_EXP6 = (0.1, 0.05, 0.01)

# ---------------------------------------------------------------------------
# exp_7: exact linearity of the quadratic hedging MFE strategy (Proposition 5.3)
# ---------------------------------------------------------------------------
EPSILON_SEQUENCE_EXP7 = (-1.0, -0.5, 0.3, 1.0, 2.0)

# ---------------------------------------------------------------------------
# exp_8: 1/2-Hoelder continuity of the superhedging MFE strategy (Prop. 5.5)
# ---------------------------------------------------------------------------
EPSILON_SEQUENCE_EXP8 = (-1.0, -0.5, -0.1, -0.01, 0.01, 0.1, 0.5, 1.0)
