# AGENTS.md

Guide for coding agents and contributors working in this repository.

## What this repository implements

A numerical replication of the mean-field-equilibrium constructions and limit
theorems of "Super- and Quadratic-Hedging Mean-Field Games as Risk Aversion
Limits of Portfolio Games" (Becherer, Hesse, Tangpi, arXiv:2612.00558). Eight
experiments (`exp_1` .. `exp_8`) solve backward stochastic differential
equations (BSDEs) by a regression-based (least-squares Monte Carlo, Gobet
-Lemor-Warin) backward scheme, construct the mean-field equilibria of the
exponential (`ExpMFG`), superhedging (`SuperMFG`) and quadratic-hedging
(`QH-MFG`) games via the paper's `T^{-1}` mapping, and check the qualitative
and quantitative properties (a priori bounds, uniqueness, equilibrium/optimality,
monotonicity, convergence rates, Hölder continuity) stated in the paper.

## Layout

- `src/` — flat library modules: `config.py` (all parameters), `claims.py`
  (bounded contingent claims), `regression_basis.py` (polynomial regression
  basis for the backward scheme), `bsde_regression.py` (generic quadratic-BSDE
  backward solver, Gobet-Lemor-Warin style), `projections.py` (the `Pi^0`
  common-noise projection), `measure_change.py` (equivalent martingale measure
  `Q` of (3.3)-(3.4)), `mfg.py` (`T^{-1}` mapping and `ExpMFG`/`SuperMFG`/
  `QH-MFG` equilibrium construction, McKean-Vlasov fixed point), `superhedge.py`
  (`SuperMFG` minimal supersolution via the `alpha -> infinity` limit of
  quadratic BSDEs), `norms.py` (`S^p`, `H^2_BMO` norm estimators),
  `reporting.py` (shared results-saving helpers for `exp/`).
  `data/generate_synthetic.py` simulates the driving Brownian motions and the
  risky asset; there is no `market.py` module (the market SDE is simulated
  directly in `data/`).
- `exp/` — one script per experiment, `exp_1.py` .. `exp_8.py`, each runnable as
  `python -m exp.exp_N` and calling only the `src/` functions above.
- `tests/` — all pytest tests (`pytest.ini`/`conftest.py` markers included).
- `results/` — `RESULTS.md` plus, for every experiment, one `expN_metrics.json`
  (aggregate metrics, no time series) and one or more `expN_*.png` figures.
  Re-running an experiment overwrites its files; `results/RESULTS.md` is not
  regenerated automatically and must be checked against the new files and
  updated by hand after a rerun.
- `data/` — `generate_synthetic.py` simulates the driving Brownian motions and
  contingent claims (this paper's experiments are simulation studies of a
  theoretical model, not market-data analyses, so there is no `data_loader.py`
  and no external market-data dependency).

## Commands

```bash
pip install -r requirements.txt
python -m pytest                       # full test suite
python -m pytest -m "not market_data"  # same here: no market_data tests exist
python -m exp.exp_1                    # .. through exp_8
bash reproduce.sh                      # tests + all eight experiments
```

Every experiment uses the full configuration (`N_PATHS_FULL = N_PATHS_RUN =
6000` Monte Carlo paths, `N_STEPS_FULL = N_STEPS_RUN = 60` time steps); the
whole suite in `reproduce.sh` completes in well under a minute, so there is no
separate reduced/`--full` run mode.

## Conventions

- All experiment parameters live in `src/config.py` as module-level
  UPPER_CASE variables with a source comment; no parameters are hidden inside
  `exp/` scripts or redefined elsewhere.
- `exp/*.py` call `src/` functions with the signatures as written; they never
  invent extra keyword arguments or re-implement a shared computation.
- There is no live market-data path in this repository: everything is derived
  from the simulated model of `data/generate_synthetic.py`, so API keys are
  never required and `.env` is not used.
- Tests are deterministic (fixed random seeds from `src/config.py`) and run
  with no network access.
- Deviations from the paper (choices the paper leaves open, and any material
  gap between a theorem's statement and the observed numbers, with its
  identified cause) are recorded only in `results/RESULTS.md`, never in code
  comments or commit messages.
