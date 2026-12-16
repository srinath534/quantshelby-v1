#!/usr/bin/env bash
set -euo pipefail

echo "[1/2] Compiling C++17 OpenMP low-latency engine (quant_core.cpp -> libquant_core.so)..."
g++ -O3 -ffast-math -shared -fPIC -fopenmp -std=c++17 quant_core.cpp -o libquant_core.so

echo "[2/2] Verifying Python ctypes bridge & 218-stock F&O benchmark..."
python3 - << 'EOF'
import numpy as np
from cpp_bridge import (
    CPP_ENABLED, run_batch_alpha_scan_fast, run_kalman_pair_fast,
    run_derivatives_heston_fast, run_almgren_chriss_fast
)

assert CPP_ENABLED, "C++ library failed to load!"
rng = np.random.default_rng(1)
c = 1000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (218, 120)), axis=1))
out, lbl_b, ms_b = run_batch_alpha_scan_fast(c, c * 1.01, c * 0.99, np.full_like(c, 5e5))
kal = run_kalman_pair_fast(c[0], c[1])
hest = run_derivatives_heston_fast(2500.0, 2500.0, 15/365, 0.068, 0.22, True, mc_paths=4000)
ac = run_almgren_chriss_fast(5000, 2500.0, 2_000_000.0, 0.016, n_slices=8)
print(f"C++17 ENGINE LIVE!")
print(f"  218 F&O Batch Scan (120 bars): {lbl_b}")
print(f"  Kalman Pairs Engine:           {kal['engine']} | Beta={kal['beta']} Z={kal['z_score']}")
print(f"  Heston Stochastic Vol MC:      {hest['engine']} | BS={hest['bs_price']} Heston={hest['heston_mc_price']}")
print(f"  Almgren-Chriss Slicer:         {ac['engine']} | Impact={ac['impact_bps']} bps | Slices={ac['slices']}")
EOF
