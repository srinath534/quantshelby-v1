# QuantShelby Institutional NSE Terminal v3.0 (6-Pillar Quant + 218 F&O + C++17 OpenMP)

Zero-Streamlit, Zero-yfinance institutional quantitative terminal for Indian NSE markets featuring:
- **Full 218-Stock NSE F&O Universe (`fno_universe.py`):** Queries NSE's bulk `SECURITIES IN F&O` snapshot and syncs live contract lot sizes from Zerodha Kite's public NFO dump (`https://api.kite.trade/instruments/NFO`).
- **Sub-Millisecond C++17 OpenMP Native Engine (`quant_core.cpp` + `cpp_bridge.py`):** 8 zero-copy compiled C++17 kernels (`qs_batch_alpha_scan`, `qs_batch_snapshot_alpha`, `qs_kalman_pairs_signal`, `qs_derivatives_pricer`, `qs_almgren_chriss_schedule`, `mc_student_t_gbm`, `markowitz_frontier`, `compute_risk_metrics`) with automatic NumPy fallbacks.
- **All 6 Quantitative Algorithm Pillars (`quant_algos.py`):**
  1. Statistical Arbitrage & Mean Reversion (C++17 1D Kalman Filter + Engle-Granger ADF)
  2. Momentum & Trend Following (C++17 EMA Ribbon, Autocorrelation, Breakout Z, GARCH(1,1), R/S Hurst)
  3. Derivatives Pricing & Stochastic Models (C++17 Analytical Black-Scholes Greeks + OpenMP Heston Stochastic Vol MC)
  4. Portfolio Optimization (Lopez de Prado Hierarchical Risk Parity + C++17 50k-Trial Markowitz Frontier)
  5. Execution & Market Microstructure (C++17 Almgren-Chriss Optimal Slicer + Indian Statutory Fee Calculator)
  6. Machine Learning & Signal Extraction (Walk-Forward `.shift(1)` XGBoost/LightGBM/HGB Ensemble + 3-State Gaussian HMM Regime Detector)

## Quick Start (Windows)
1. Install dependencies: `pip install -r requirements.txt`
2. Optional native Windows DLL build (requires MinGW-w64 `g++` or MSVC `cl.exe`): run `BUILD_CPP.bat`
3. Verify full test suite: `python test_suite.py`
4. Launch terminal: double-click `RUN_TERMINAL.bat` (or run `python server.py`)

## Quick Start (Linux / WSL / macOS)
1. Compile native shared library (pre-compiled `libquant_core.so` included for Linux x86_64): `bash build_cpp.sh`
2. Run verification suite: `python3 test_suite.py`
3. Launch terminal: `bash run_terminal.sh`
