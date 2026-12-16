# QuantShelby Institutional NSE Terminal v4.0 (Clean Reconstruction)

Reconstructed from the ground up for sub-millisecond compute, instant Retina Canvas/SVG graphing (zero external chart CDN failures), full 218 NSE F&O coverage, and institutional anti-leakage rigor.

## Core Architecture
- `quant_core.cpp` + `libquant_core.so` + `cpp_bridge.py`: 8 compiled C++17 OpenMP SIMD kernels with pure-NumPy fallbacks.
- `fno_universe.py`: All 218 active NSE F&O stocks + 20 intra-sector Stat-Arb pairs + live Zerodha Kite NFO lot-size sync.
- `market_data.py`: Clean multi-tier NSE/Google Finance/Groww/Yahoo-v8-JSON data engine with SWR caching, 64-connection pool, cloud vs. local Akamai awareness, and zero frozen 2023 index endpoints.
- `quant_engine.py`: Leak-free trailing indicators (`.shift(1)`), 4-Model Purged Expanding Walk-Forward Ensemble (XGBoost/HistGBM + LightGBM/ExtraTrees + Huber + Ridge), C++17 GARCH(1,1) + Hurst(60), Hierarchical Risk Parity (HRP), and exact Indian statutory MIS/CNC cost modeling.
- `execution_oms.py`: Persisted SQLite WAL execution state machine (`SIGNAL_CREATED` -> `JOURNALED`), deterministic idempotency keys, 14:45 IST intraday cutoff, and Global Kill Switch.
- `static/charts.js`: Zero-dependency Retina HTML5 Canvas charting engine (< 4 ms render, immune to Brave Shields & CDN lag, interactive hover tooltips, `ResizeObserver`).

## Quick Start (Windows)
```powershell
pip install -r requirements.txt
.\BUILD_CPP.bat      # optional: compiles quant_core.dll via MinGW-w64 g++ or MSVC
python test_suite.py
.\RUN_TERMINAL.bat
```

## Deploy to Render
Push the contents of `quantshelby_terminal/` to GitHub and deploy using the included `render.yaml` (`uvicorn server:app --host 0.0.0.0 --port $PORT`).
