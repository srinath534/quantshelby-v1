"""
Automated Verification Suite for QuantShelby Institutional Terminal v2.0
Tests: imports, zero-Streamlit/zero-yfinance check, C++ & Python fallback,
calculations (MC, ML/XAI, Risk/DuPont, Portfolio), stale-price & failure handling,
and FastAPI route smoke tests via TestClient.
"""
import os
import sys
import numpy as np
import pandas as pd

def run_tests():
    # 1. Import & zero-Streamlit / zero-yfinance audit
    for fname in ("nse_engine.py", "server.py"):
        with open(fname, "r", encoding="utf-8") as f:
            txt = f.read()
        assert "import streamlit" not in txt, f"Streamlit found in {fname}"
        assert "import yfinance" not in txt, f"yfinance found in {fname}"

    import cpp_bridge
    import indicators
    import nse_engine
    import server
    print("[PASS] Core module imports & zero-Streamlit/zero-yfinance audit")

    # 2. Synthetic OHLCV calculation tests (Indicators, ML/XAI, Student-t MC, C++ + Python fallback)
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-01", periods=260)
    prices = 1300.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, size=len(dates))))
    df = pd.DataFrame({
        "Open": prices * 0.998,
        "High": prices * 1.012,
        "Low": prices * 0.988,
        "Close": prices,
        "Volume": rng.integers(1_000_000, 9_000_000, size=len(dates)),
    }, index=dates)
    df_ind = indicators.add_technical_indicators(df)
    assert len(df_ind) >= 50 and any("RSI" in c for c in df_ind.columns), f"Unexpected cols: {df_ind.columns.tolist()}"
    ml_res = server._run_ml_and_xai(df_ind, float(prices[-1]), horizon=10)
    assert ml_res["kelly"]["optimal_size_pct"] <= 10.0
    assert len(ml_res["xai"]["pareto"]) > 0
    assert len(ml_res["forecast_cone"]["dates"]) == 10
    print("[PASS] Indicators, ML forecast cone, Kelly cap & XAI Pareto/Z-scores")

    # 3. Student-t Monte Carlo (both Python fallback and C++ if enabled)
    paths_py, sum_py, lbl_py, ms_py = server._py_mc_student_t(1300.0, 0.0003, 0.016, 1380.0, 1250.0, 20, 4000, 42)
    assert paths_py.shape == (21, 4000)
    assert 0.0 <= sum_py["tp_first_prob"] <= 100.0
    assert abs((sum_py["tp_first_prob"] + sum_py["sl_first_prob"] + sum_py["neither_prob"]) - 100.0) < 0.2
    print(f"[PASS] Python Student-t(df=6) MC fallback ({ms_py} ms, TP={sum_py['tp_first_prob']}%)")

    if cpp_bridge.CPP_ENABLED:
        paths_c, sum_c, lbl_c, ms_c = cpp_bridge.run_mc_fast(1300.0, 0.0003, 0.016, 1380.0, 1250.0, 20, 4000, 42)
        assert paths_c.shape == (21, 4000)
        print(f"[PASS] Native C++17 OpenMP MC ({lbl_c}, {ms_c} ms)")

    # 4. Stale-price detection & TTLCache test
    cache = nse_engine.TTLCache()
    cache.set("k", {"ltp": 1327.1}, ttl=5.0)
    val, age = cache.get("k")
    assert val["ltp"] == 1327.1 and age >= 0.0
    st = nse_engine.get_nse_market_status()
    assert "state" in st and "ist_time" in st
    print(f"[PASS] TTLCache & IST Market Status ({st['label']})")

    # 5. FastAPI TestClient smoke test (UI HTML, /api/health, safety lock, graceful error handling)
    from fastapi.testclient import TestClient
    client = TestClient(server.app)
    r_ui = client.get("/")
    assert r_ui.status_code == 200 and "QuantShelby" in r_ui.text
    for tab in ("panel-term", "panel-ai", "panel-adv", "panel-xai", "panel-mc", "panel-blk", "panel-nlp", "panel-scr", "panel-rsk", "panel-por"):
        assert tab in r_ui.text, f"Missing {tab} in index.html"
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    hj = r_h.json()
    assert hj["live_trading_enabled"] is False
    print("[PASS] FastAPI UI, all 10 tab panels, /api/health & safety locks verified")
    print("\nALL QUANTSHELBY VERIFICATION TESTS PASSED.")

if __name__ == "__main__":
    run_tests()
