#!/usr/bin/env bash
# Reproduce all tests and experiments for
# "Super- and Quadratic-Hedging Mean-Field Games as Risk Aversion Limits of
# Portfolio Games" (Becherer, Hesse, Tangpi, arXiv:2612.00558).
set -uo pipefail

cd "$(dirname "$0")"

echo "=== Unit and property tests ==="
python -m pytest -m "not market_data" || exit 1

echo "=== exp_1: Exponential MFG equilibrium ==="
python -m exp.exp_1 || exit 1

echo "=== exp_2: Superhedging MFG equilibrium ==="
python -m exp.exp_2 || exit 1

echo "=== exp_3: Quadratic-hedging MFG equilibrium ==="
python -m exp.exp_3 || exit 1

echo "=== exp_4: Infinite risk-aversion limit (ExpMFG -> SuperMFG) ==="
python -m exp.exp_4 || exit 1

echo "=== exp_5: Vanishing risk-aversion limit (ExpMFG -> QH-MFG) ==="
python -m exp.exp_5 || exit 1

echo "=== exp_6: Gateaux expansion of the exponential MFE strategy ==="
python -m exp.exp_6 || exit 1

echo "=== exp_7: Linearity of the QH-MFG strategy ==="
python -m exp.exp_7 || exit 1

echo "=== exp_8: Hoelder continuity of the superhedging MFE strategy ==="
python -m exp.exp_8 || exit 1

echo "=== Done. See results/ for metrics and figures. ==="
