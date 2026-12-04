# QuantShelby Institutional NSE Terminal v2.0

A standalone, zero-Streamlit **10-Tab Institutional NSE India Quantitative Trading Terminal** powered by FastAPI, WebSockets, Plotly WebGL, and optional C++17 OpenMP acceleration (`quant_core.cpp`) with a verified Python/NumPy fallback.

## Quick Start (Extract & Run)

### Windows (PowerShell or Double-Click)
1. Extract `quantshelby_terminal.zip`.
2. Double-click **`RUN_TERMINAL.bat`** — or in PowerShell inside the extracted folder run:
   ```powershell
   .\RUN_TERMINAL.bat
   ```
   (Or run directly: `python server.py` and open `http://127.0.0.1:8000`)

### Linux / macOS
```bash
chmod +x run_terminal.sh
./run_terminal.sh
```
Open `http://127.0.0.1:8000` in your browser.

## 10 Institutional Tabs
1. **TERM — Live Terminal:** Live WebSocket ticker, honest latency telemetry (`Fetch / Proc / UI / Total ms`), stale-price detection, 4-pane Plotly WebGL chart, 95% AI Forecast Cone, Kelly Position Sizing (capped), genuine 5-level NSE market depth & F&O Option Chain (PCR, Max Pain, OI Walls), Top Gainers/Losers & Market Breadth.
2. **AI — Three-Mode Alpha Engine:** Bulk NSE snapshot + controlled 12-thread 40-leader fallback; Intraday (Buy/Sell), Swing (Buy), and Long-Term Compounder Top 10 rankings with optional Deep ML refinement.
3. **ADV — Advisory Memo:** Investment Committee tear sheet with Bull/Base/Bear scenarios and 1-click Markdown, Print-Ready HTML, and JSON downloads.
4. **XAI — Explainable AI:** Ensemble weights (XGBoost / ExtraTrees / Ridge), Pareto feature attribution, factor-family donut, and 60-day feature Z-scores.
5. **MC — C++17 Monte Carlo:** Student-t (`df=6`) GBM up to 50,000 paths, interactive TP/SL barrier race, median intra-drawdown, 95% VaR & CVaR.
6. **BLK — Batch Screener:** 8-worker sector scanner with NSE delivery %, VWAP spread, Setup Score vs R:R bubble map, and CSV export.
7. **NLP — Filings & News:** Official NSE corporate filings (`1.5x` weight) + Yahoo Finance & Google News RSS, negation-aware sentiment, catalyst detection, and volatility-scaled 1D shock.
8. **SCR — Fundamentals:** 4-layer NSE + Screener.in integration, 28-metric financial matrix, 5-pillar health score, and missing-data flags.
9. **RSK — Quant Risk & DuPont:** 95%/99% VaR, Cornish-Fisher VaR/CVaR, Ulcer Index, Beta/Alpha/Capture vs NIFTY 50, Macro Stress Tests, Top 5 Historical Drawdowns, and 5-Stage DuPont ROE Decomposition.
10. **POR — Portfolio Optimizer:** Concentration-capped Markowitz (up to 50k trials), Max Sharpe / Min Variance / Risk Parity / Equal Weight, 2-year backtest, correlation heatmap, and paper share-order tickets with transaction costs.

## Optional C++17 Acceleration
- **Linux/macOS:** Run `./build_cpp.sh` (a pre-compiled `libquant_core.so` for Linux x86_64 is included).
- **Windows:** Drop your existing `quant_core.dll` into this folder (or compile `quant_core.cpp` with MinGW `g++ -O3 -fopenmp -shared -o quant_core.dll quant_core.cpp`).
- If no native library is present, QuantShelby automatically runs its verified NumPy fallback with zero crashes.

## Data-Source Limitations & Safety Notice
- NSE India rate-limits or blocks standard HTTP clients on Akamai WAF; `curl_cffi` is used for TLS compatibility, with controlled concurrency and exponential backoff.
- Genuine 5-level order book depth and F&O option chains are shown **only** when returned by NSE; they are never fabricated.
- **Research & Paper Analytics Only:** Real-money automated broker execution is permanently disabled. No API keys are hardcoded.
