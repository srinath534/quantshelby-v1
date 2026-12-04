#!/usr/bin/env bash
set -euo pipefail

echo "[1/2] Compiling C++17 OpenMP low-latency engine (quant_core.cpp -> libquant_core.so)..."
g++ -O3 -ffast-math -shared -fPIC -fopenmp -std=c++17 quant_core.cpp -o libquant_core.so

echo "[2/2] Verifying Python ctypes bridge..."
python3 - << 'EOF'
import numpy as np
from cpp_bridge import CPP_ENABLED, run_mc_fast, run_markowitz_fast, run_risk_fast

assert CPP_ENABLED, "C++ library failed to load!"
paths, summ, lbl_mc, ms_mc = run_mc_fast(2500.0, 0.0004, 0.016, 2650.0, 2400.0, horizon=21, n_sims=20000)
rets, vols, sh, w1, w2, lbl_mk, ms_mk = run_markowitz_fast(
    np.array([0.14, 0.12, 0.16, 0.09]),
    np.diag([0.04, 0.03, 0.06, 0.02]),
    n_portfolios=50000,
)
dd, rm, lbl_rk = run_risk_fast(np.random.default_rng(1).normal(0.0005, 0.015, 500))
print(f"C++ ENGINE LIVE!")
print(f"  Monte Carlo (20,000 paths x 21d): {lbl_mc} | Mean={summ['mc_mean']:.2f} | TP-First={summ['tp_first_pct']:.1f}%")
print(f"  Markowitz   (50,000 portfolios):  {lbl_mk} | MaxSharpe={sh.max():.2f}")
print(f"  Risk Kernel (500 sessions):       {lbl_rk} | MaxDD={rm['max_dd_pct']:.2f}%")
EOF
