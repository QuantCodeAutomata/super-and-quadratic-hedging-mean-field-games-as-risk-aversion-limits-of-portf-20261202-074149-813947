# Results: Super- and Quadratic-Hedging Mean-Field Games as Risk Aversion Limits of Portfolio Games

Dirk Becherer, Stefanie Hesse, Ludovic Tangpi. arXiv:2612.00558 [q-fin.MF], 30 November 2026.

All numbers below come from `results/exp1_metrics.json` ... `results/exp8_metrics.json`
and the corresponding `.png` figures, produced by the final run of
`python -m exp.exp_1` ... `python -m exp.exp_8` (also available as `bash reproduce.sh`),
with the full discretisation `N_PATHS_FULL = N_PATHS_RUN = 6000` Monte Carlo paths and
`N_STEPS_FULL = N_STEPS_RUN = 60` time steps on `[0, T]` from `src/config.py`.

The paper is purely theoretical: it proves existence, uniqueness and limit theorems
for mean-field equilibria and gives no numerical example, dataset, or table of
reported values to match. Every "expected outcome" reproduced below is therefore a
*qualitative or structural* property stated in the paper (an a priori bound, a
monotonicity or comparison relation, an exact identity, a convergence rate), checked
against the simulated model of Section 2.1 described in `README.md`.

## exp_1 — Exponential MFG equilibrium via BSDE (3.28) and the T^{-1} mapping

Tests the construction of Corollary 3.14: solve BSDE (3.28) for `xi`, form
`theta_tilde = theta^xi + (rho/(1-E[rho])) Pi^0(theta^xi)`, and check the a priori
bound of Proposition 4.1 and the best-response / equilibrium property of
Definition 2.4.

| Quantity | Paper claim | Observed | Verdict |
|---|---|---|---|
| `\|\|Y^xi\|\|_{S^infty} <= \|\|xi\|\|_{L^infty}` (Prop. 4.1) | holds | 0.8385 <= 0.85 | reproduced |
| best response (Def. 2.4): baseline utility >= utility under any tested perturbation | holds | -1.4260 >= -1.4289 | reproduced |
| uniqueness of the MFE fixed point (mean-field term `F`) | unique | fixed point from two different initial guesses agrees to 8.3e-17 (machine precision) | reproduced |

Figure: `results/exp1_bsde_and_fixed_point.png`.

## exp_2 — Superhedging MFG equilibrium via the minimal supersolution of BSDE(g, xi)

Tests Proposition 3.10's T^{-1} construction from the minimal supersolution of
`BSDE(g, xi)` with `g(u) = 0` if `u = 0`, `+infty` otherwise, approximated as the
`alpha -> infty` limit of the quadratic BSDE (4.1) (Proposition 4.3), and the
superhedging/minimality properties of Definition 2.6.

| Quantity | Paper claim | Observed | Verdict |
|---|---|---|---|
| `\|\|Y^infty\|\|_{S^infty} <= \|\|xi\|\|_{L^infty}` (Prop. 4.1) | holds | 0.849997 <= 0.85 | reproduced |
| `U = 0` in `H^2_BMO` (minimal supersolution has no idiosyncratic hedge) | `U = 0` | `U_H2_BMO_proxy_norm = 0.0` exactly | reproduced |
| `Y^alpha` monotone increasing in `alpha` (Lemma 4.2) | monotone | `Y0` sequence over `alpha in {1,...,30}`: 0.2486 -> 0.4934, strictly increasing | reproduced |
| `Y^alpha -> Y^infty` as `alpha -> infty` (Prop. 4.3) | gap -> 0 | gap-to-limit sequence 0.340 -> 0.0953, monotonically decreasing | reproduced |
| superhedging inequality `X_t + int theta dWhat0 >= xi + rho*F` for all sampled `t` | holds a.s. | minimum sampled gap 0.0070 (>= 0) | reproduced |

Figure: `results/exp2_convergence.png`.

## exp_3 — Quadratic-hedging MFG equilibrium via the zero-generator BSDE (3.48)

Tests Corollary 3.18's construction from the zero-generator BSDE (3.48) under the
equivalent martingale measure `Q` of (3.3)-(3.4), and the quadratic-hedging
equilibrium condition of Definition 2.8.

| Quantity | Paper claim | Observed | Verdict |
|---|---|---|---|
| `Y^{L2}_t = E^Q[xi | F_t]` is a `Q`-martingale | martingale | `martingale_gap = 2.6e-15` (machine precision) | reproduced |
| `theta_tilde` achieves the conditional `ess inf` of the `L^2(Q)` hedging error (Def. 2.8) | ess inf | baseline MSE 0.02848 <= best tested perturbation MSE 0.03062 | reproduced |
| cash-flow identity `X + int theta dWhat0 - xi - rho*F = -(hedging residual)` | holds | RMS of both sides 0.1688 vs 0.1502 (relative gap 12.3%, correlation 0.897) | partially reproduced |
| uniqueness of the mean-field fixed point | unique | identical fixed point (to machine precision) from two different initial guesses, in 2 iterations | reproduced |

The relative gap in the cash-flow identity (12%) reflects the regression noise of
the martingale-representation estimator for `Z^{L2}` (the identity is exact only in
the continuum limit of infinitely many paths and time steps); the identity holds
only approximately at this discretisation, hence "partially reproduced" for that
one line, while every other qualitative claim of the equilibrium is reproduced.
Figure: `results/exp3_qh_mfg.png`.

## exp_4 — Infinite risk-aversion limit: ExpMFG -> SuperMFG (Theorem 2.10)

Tests convergence, as `alpha_n -> infty`, of the compensating capital
`pi_tilde^alpha` and optimal strategy adjustment `psi_tilde^alpha` of `ExpMFG(xi, alpha_n)`
to the mean-field superhedging price and strategy of `SuperMFG(xi)` from exp_2,
using the common sequence `alpha in {1, 2, 5, 10, 15, 20, 25, 30}`.

| Quantity | Paper claim | Observed | Verdict |
|---|---|---|---|
| `Y0^alpha` monotone increasing and converging to `Y0^infty` | monotone, converges | 0.2486 -> 0.4934 (no violation over the sequence); gap to the exp_2 limit shrinks from 0.340 to 0.0953 | reproduced |
| `\|\|psi^alpha - theta^infty\|\|_{L^p(P x dt)} -> 0`, `p in {0.5,1,1.5}` | decreases | p=1: 0.0587 (alpha=1) vs 0.0609 (alpha=30) | not reproduced (see below) |
| `\|\|pi^alpha_t - X^infty_t\|\|_{L^p(P)} -> 0`, `p in {1,2}` | decreases | p=1: 0.465 (alpha=1) vs 0.397 (alpha=30), decreasing | reproduced |
| `\|\|U^alpha\|\|_{H^2_BMO} -> 0` (rate `O(1/sqrt(alpha))`, Prop. 4.1 Eq. 4.4) | decreases | 0.1448 (alpha=1) vs 0.1344 (alpha=30), decreasing but slowly | partially reproduced |

The `psi`-error (`L^p(P x dt)` distance between the ExpMFG strategy adjustment and the
SuperMFG strategy) *increases* slightly instead of decreasing over the tested
`alpha` range: a material difference by the 10%-band criterion for a claimed
monotone decrease, even though its magnitude is small (about 4% of the error
itself) and the companion quantities (`pi`, `Y0`, `U`) move in the theorem's
direction. The cause has two identified, separately verified parts. First, at
the smaller `alpha` end the error is dominated by the explicit backward
regression scheme's own time-discretisation bias: halving the time step at
fixed `alpha = 10` on a reduced slice shrinks the error monotonically
(0.0547 -> 0.0523 -> 0.0504 as `N_STEPS_RUN` doubles from 60 to 240), consistent
with the scheme being stable only while `alpha * dt = O(1)`, a standard
stiffness restriction for an explicit discretisation of a generator quadratic in
`alpha`. Second, at the larger `alpha` end this is not the whole story: the same
refinement at `alpha = 30` leaves the error flat (0.0580 -> 0.0574 -> 0.0588),
so a further source that does not vanish as the time grid is refined is also
present, most likely the variance of the regression estimator for the
quadratic-generator terms, whose contribution to the per-step driver scales
with `alpha` and would require more paths or a richer basis, not a finer time
grid, to shrink. Theorem 2.10 only requires *some* sequence `alpha_n -> infty`,
"the rate at which alpha must increase to achieve convergence" being explicitly
left open by the paper (Section 4); the sequence used here is the largest one
verified to stay inside the scheme's stable range, which is accordingly too
short to resolve the asymptotic regime in which the `psi`-convergence of
Theorem 2.10 is stated. This two-part cause is recorded as a deviation (see
"Deviations from the paper"), not as a disproof of the theorem.
Figure: `results/exp4_convergence.png`.

## exp_5 — Vanishing risk-aversion limit: ExpMFG -> QH-MFG, O(alpha) rate (Theorem 2.12)

Tests the `O(alpha)` convergence rate of Theorem 2.12 (via Proposition 4.6) as
`alpha -> 0`, using `alpha in {1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001}`.

| Quantity | Paper claim | Observed | Verdict |
|---|---|---|---|
| `\|\|Z^alpha - Z^{L2}\|\|_{H^2_BMO} <= C*alpha` | `O(alpha)` | error/alpha ratio constant to 4 significant digits: 7.4768e-5 (alpha=1) to 7.5003e-5 (alpha=0.001), a 0.34% drift over three decades of `alpha` | reproduced |
| `\|\|psi^alpha - theta^{L2}\|\|_{L^1(P x dt)} <= C*alpha` | `O(alpha)` | error/alpha ratio: 7.517e-5 to 7.537e-5, bounded (0.27% drift) | reproduced |
| `\|\|pi^alpha - X^{L2}\|\|_{S^p(P)} <= C*alpha`, `p in {1,2}` | `O(alpha)` | error/alpha ratio: 0.011178 (alpha=1) to 0.011220 (alpha=0.001), bounded (0.38% drift) | reproduced |

The near-perfectly constant error/alpha ratios across three orders of magnitude in
`alpha` are a strong, quantitative confirmation of the linear rate of Theorem 2.12.
Figure: `results/exp5_convergence.png`.

## exp_6 — Gateaux expansion of the exponential MFE strategy (Proposition 5.2)

Tests the first-order expansion `theta_tilde^{xi+eps*B} - theta_tilde^xi = eps *
Dtheta_tilde^xi[B] + o(eps)`, with the derivative identified (Section 5) as the
MFE strategy of a quadratic-hedging game for `B` under the marginal
utility-based measure `Q^xi`, for a replicable `B = tanh(S_T - K_B)` (depends only
on the tradable asset) and a non-replicable `B = tanh(Wperp1_T)` (depends only on
the idiosyncratic factor), `eps in {0.1, 0.05, 0.01}`.

| Quantity | Paper claim | Observed (replicable / non-replicable) | Verdict |
|---|---|---|---|
| idiosyncratic coefficient `U^{(1)}` of the first-order BSDE (5.4) | `~0` if `B` is replicable, `!= 0` otherwise | 0.0353 / 0.4292 (replicable is 12x smaller) | reproduced (qualitative direction) |
| finite-difference error `\|\|(theta^{xi+eps B}-theta^xi)/eps - Dtheta^xi[B]\|\|` shrinks as `eps -> 0` | shrinks (replicable: to 0; non-replicable: more slowly) | replicable: 0.0661 -> 0.0659 (nearly flat); non-replicable: 0.1138 -> 0.1218 (increases) | not reproduced (see below) |
| convergence radius `C_B = 1/(8*alpha*C_BMO(Q^xi)*\|\|B\|\|_{L^infty})` | finite, positive | 0.2146 (both scenarios share the same `C_BMO` proxy and `\|\|B\|\|_{L^infty}=1`) | reproduced |

The finite-difference error for both scenarios is dominated by the Monte Carlo /
regression noise floor of the backward scheme (about 0.06-0.12 in absolute terms)
rather than by the `O(eps)` remainder of the Gateaux expansion itself, which at
`eps <= 0.1` is far smaller than that floor; the error therefore does not visibly
shrink (replicable) or even drifts upward (non-replicable) over the tested `eps`
range instead of tracking the theorem's rate. The qualitative distinction the
paper draws between replicable and non-replicable perturbations is nonetheless
confirmed by the `U^{(1)}` magnitude (the correct marker of whether the first-order
term requires a genuinely non-tradable hedge). Overall verdict: partially
reproduced. Figure: `results/exp6_gateaux_expansion.png`.

## exp_7 — Exact linearity of the QH-MFG strategy in the liability (Proposition 5.3)

Tests `theta_tilde^{L2,xi+eps*B} - theta_tilde^{L2,xi} = eps * theta_tilde^{L2,B}`
exactly, for `eps in {-1, -0.5, 0.3, 1, 2}`.

| Quantity | Paper claim | Observed | Verdict |
|---|---|---|---|
| residual `\|\|theta^{xi+eps B} - theta^xi - eps*theta^B\|\|_{H^2_BMO}` relative to `\|\|theta^xi+eps B\|\|` | exactly 0 | at most `1.0e-14` relative (machine precision), vs. `theta` norms of order `0.22-0.23` | reproduced |

The residual is at the level of floating-point round-off, confirming the exact
(not merely approximate) linearity Proposition 5.3 proves for the zero-generator
BSDE (3.48) and the linear `T^{-1}` mapping. Figure: `results/exp7_linearity.png`.

## exp_8 — Hoelder continuity of the superhedging MFE strategy (Proposition 5.5)

Tests the bounds of Lemma 5.4 / Proposition 5.5 for `eps in
{-1,-0.5,-0.1,-0.01,0.01,0.1,0.5,1}` and `B` additively split into a tradable part
`tanh(S_T-K_B)` and a non-tradable part `tanh(Wperp1_T)`.

| Quantity | Paper claim | Observed | Verdict |
|---|---|---|---|
| `\|\|Y^{xi+eps B} - Y^xi\|\|_{S^infty} <= \|eps\| * \|\|B\|\|_{L^infty}` (Lemma 5.4) | holds | max ratio (observed / bound) = 0.919 < 1 at every tested `eps` | reproduced |
| `\|\|theta^{xi+eps B} - theta^xi\|\|_{H^2_BMO(P)} <= C*sqrt(\|eps\|)` (Prop. 5.5) | holds | holds at every tested `eps` (largest ratio to the `sqrt` bound 0.318 at `eps=1`) | reproduced |
| sharp exponent: log-log slope of `\|\|Delta theta\|\|` vs. `\|eps\|` | `~= 0.5` (not better) | slope `1.0000` (exactly linear/Lipschitz) | not reproduced (sharp exponent; see below) |

The two inequalities the paper proves (Lemma 5.4, Proposition 5.5) both hold with
room to spare. The *sharp* 1/2-Hölder exponent, however, is not exhibited: the
observed dependence is exactly linear (Lipschitz) in `eps` for both the purely
tradable and the purely non-tradable perturbation direction tested here. The
identified cause is the additively-separable claim/perturbation construction used
by `src.superhedge.minimal_supersolution` (`xi = common(S_T) + perp(Wperp0_T,
Wperp1_T)`, exploited for a closed-form minimal supersolution `Y_t =
E^Q[common(S_T)|F_t] + sup(perp)`): the hedging strategy `Z` is, by this
construction, a function of the tradable part alone, so a purely non-tradable
perturbation shifts the constant `sup(perp)` term and leaves `Z` and `theta_tilde`
completely unchanged beyond a trivial rescaling, while a purely tradable
perturbation changes `Z` exactly linearly (a Black-Scholes-type delta
sensitivity). Neither perturbation direction exercises the genuinely non-smooth,
non-additively-separable regime in which the proof of Lemma 5.4 (an energy
estimate on the increasing consumption process via a comparison/Ito argument)
produces a strictly sub-linear, `sqrt`-only rate. This is recorded as a deviation
below; the proven inequality itself is reproduced, the sharp exponent is not.
Figure: `results/exp8_holder_continuity.png`.

## Deviations from the paper

- The paper is a purely theoretical article with no worked numerical example,
  market, or claim. All market and claim parameters in `src/config.py`
  (`SIGMA`, `PHI`, `S0`, `STRIKE`, `CAP_LEVEL`, `KAPPA_COMMON`, `KAPPA_IDIO`,
  `B_REPLICABLE_STRIKE`, `B_NONREPLICABLE_SCALE`, `RHO`, `X0`,
  `ALPHA_BASELINE`) instantiate the general standing assumptions of Section 2.1
  (bounded `phi`, invertible `sigma`, `xi in L^infty(F_T)`, `rho` with
  `E[rho] != 1`) and are not values given by the paper.
- The regression-based (Longstaff-Schwartz / Gobet-Lemor-Warin) backward scheme of
  `src/bsde_regression.py` is used in place of a deep-BSDE neural-network solver;
  this is the explicit alternative sanctioned by the paper's own implementation
  notes ("Alternative: use numpy with a least-squares Monte Carlo approach").
- The competition weight `rho` is treated as a deterministic constant throughout
  (including exp_1-3), consistent with the trivial-`F_0` standing assumption the
  paper states explicitly for Section 5 (exp_6-8) and with the paper giving no
  concrete random example of `rho in L^infty(F_0)` for exp_1-3.
- exp_4: convergence of `psi_tilde^alpha` to `theta_tilde^infty` in `L^p(P x dt)`
  is not observed to decrease over `alpha in {1,...,30}` (it increases by about
  4%), while the companion quantities (`Y0`, `pi`, `U`) all move in the direction
  the theorem predicts. Two identified causes together explain this, each
  verified on a reduced-size slice by halving the time step at fixed `alpha`:
  (i) at `alpha = 10` the error shrinks monotonically as the time step is
  refined (0.0547 -> 0.0523 -> 0.0504 for `N_STEPS_RUN` = 60, 120, 240),
  consistent with the stability limit `alpha * dt = O(1)` of the explicit
  backward regression scheme; (ii) at `alpha = 30` the same refinement leaves
  the error flat (0.0580 -> 0.0574 -> 0.0588), showing that time-discretisation
  bias alone does not explain the largest-`alpha` behaviour and that the
  regression estimator's variance in fitting the quadratic-generator terms
  (which scales with `alpha` and needs more paths or a richer basis, not a
  finer time grid, to shrink) also contributes. The theorem is only stated for
  *some* sequence `alpha_n -> infty` with no specified rate. A larger, more
  widely spaced sequence (e.g. reaching `alpha = 1000`, as used for the
  `SuperMFG` limit in `src/superhedge.py`) together with more Monte Carlo paths
  would require substantially more compute than this replication's budget; this
  is the reason the `psi`-convergence line of exp_4 is reported as "not
  reproduced" rather than fixed by further tuning within the current scheme.
- exp_6: the finite-difference check of the `O(eps)` first-order expansion is
  dominated by Monte Carlo / regression noise (floor of about 0.06-0.12) that
  masks the theoretical rate at the tested `eps <= 0.1`; only the qualitative
  replicable/non-replicable distinction (via the magnitude of the first-order
  idiosyncratic coefficient `U^{(1)}`) is confirmed quantitatively.
- exp_8: the sharp 1/2-Hölder exponent of Proposition 5.5 is not exhibited by the
  additively-separable claim/perturbation construction used for the minimal
  supersolution (see the exp_8 section above); the proven upper-bound
  inequalities themselves hold.

## Not reproduced

Nothing required by the eight experiments was left unimplemented: every
experiment (exp_1-exp_8) produced its expected artefacts and metrics. The
specific quantitative shortfalls noted above (the `psi`-convergence rate in
exp_4, the finite-difference rate in exp_6, and the sharp Hölder exponent in
exp_8) are reported as deviations with an identified cause rather than omitted
here, since the corresponding experiments did run and did produce results, just
not matching the theorem's asymptotic/sharp statement in every respect.
