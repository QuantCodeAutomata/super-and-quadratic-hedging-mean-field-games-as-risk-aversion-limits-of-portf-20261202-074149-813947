# Super- and Quadratic-Hedging Mean-Field Games as Risk Aversion Limits of Portfolio Games

Replication of selected numerical experiments from the paper *"Super- and
Quadratic-Hedging Mean-Field Games as Risk Aversion Limits of Portfolio
Games"*.

The paper is a purely theoretical article: it proves existence, uniqueness
and limit theorems for mean-field equilibria of exponential-utility,
superhedging and quadratic-hedging portfolio games via backward stochastic
differential equations (BSDEs), and gives no numerical example or dataset of
its own. This repository instantiates the paper's model on a simulated
probability space (Section 2.1: one traded risky asset driven by a common
Brownian motion W^0, a common non-traded Brownian motion W^perp,0, and an
idiosyncratic Brownian motion W^perp,1) and numerically verifies the
equilibrium constructions and limit theorems stated in the paper.

## What is implemented

| Experiment | Paper result | Script |
|---|---|---|
| exp_1 | Exponential-utility MFG equilibrium via BSDE (3.28) and the T^{-1} mapping (Corollary 3.14); a priori bound of Proposition 4.1 | `exp/exp_1.py` |
| exp_2 | Superhedging MFG equilibrium via the minimal supersolution of BSDE(g,ξ) and Proposition 3.10 | `exp/exp_2.py` |
| exp_3 | Quadratic-hedging MFG equilibrium via the zero-generator BSDE (3.48) under Q and Corollary 3.18 | `exp/exp_3.py` |
| exp_4 | Theorem 2.10: ExpMFG → SuperMFG as α → ∞ | `exp/exp_4.py` |
| exp_5 | Theorem 2.12: ExpMFG → QH-MFG as α → 0, with O(α) rate | `exp/exp_5.py` |
| exp_6 | Proposition 5.2: Gâteaux expansion of the exponential MFE strategy | `exp/exp_6.py` |
| exp_7 | Proposition 5.3: exact linearity of the quadratic-hedging MFE strategy | `exp/exp_7.py` |
| exp_8 | Proposition 5.5: 1/2-Hölder continuity of the superhedging MFE strategy | `exp/exp_8.py` |

All experiments share one data-generating process (`data/generate_synthetic.py`),
one set of bounded contingent claims (`src/claims.py`), one regression-based
quadratic-BSDE solver built on a common polynomial basis
(`src/bsde_regression.py`, `src/regression_basis.py`), one equivalent-martingale
-measure construction (`src/measure_change.py`), one minimal-supersolution
solver (`src/superhedge.py`), one predictable-projection operator onto the
common-noise filtration (`src/projections.py`), one T^{-1} / mean-field
-equilibrium construction and McKean-Vlasov fixed point (`src/mfg.py`), one set
of `S^p`/`H^2_BMO` norm estimators (`src/norms.py`), and one results-saving
helper (`src/reporting.py`). Parameters are centralised in `src/config.py`.

## Data

There is no market data in this replication: the paper's object of study is
an abstract filtered probability space, and `data/generate_synthetic.py` is
the one place that simulates it (independent Brownian increments for
`W^0`, `W^perp,0`, `W^perp,1`, the risky asset `S`, and the Girsanov-shifted
processes `What0`, `Whatperp` used by the equivalent martingale measure `Q`
of equation (3.3)-(3.4)). No API keys and no `.env` file are needed.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
python -m pytest
```

## Running the experiments

```bash
python -m exp.exp_1
python -m exp.exp_2
python -m exp.exp_3
python -m exp.exp_4
python -m exp.exp_5
python -m exp.exp_6
python -m exp.exp_7
python -m exp.exp_8
```

or, from the repository root:

```bash
bash reproduce.sh
```

Each run overwrites its tables/figures in `results/`. The reported numbers in
`results/RESULTS.md` must be re-checked against those files after a rerun.

## Repository layout

```
src/    shared library: market, BSDE solver, superhedging solver, projections,
        T^{-1} mapping / MFE construction, norm estimators, config
exp/    one script per experiment, calling only src/ functions
data/   generate_synthetic.py: the only place that simulates the model
tests/  pytest unit tests of src/ and the experiment pipelines
results/  RESULTS.md plus aggregate metrics (.json) and static figures (.png)
```

See `results/RESULTS.md` for the numerical results, their comparison against
the paper's qualitative/quantitative claims, and all deviations.
