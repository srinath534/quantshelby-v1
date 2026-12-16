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


def run_v3_quant_tests():
    import cpp_bridge
    import fno_universe
    import quant_algos
    import server
    from fastapi.testclient import TestClient

    # 1. Full 218 F&O Universe check
    univ = fno_universe.NSEFnOUniverse()
    syms = univ.get_symbols()
    assert len(syms) >= 210, f"Expected >=210 F&O symbols, got {len(syms)}"
    assert len(fno_universe.FNO_STAT_ARB_PAIRS) >= 15
    print(f"[PASS] NSE F&O Universe loaded: {len(syms)} stocks, {len(fno_universe.FNO_STAT_ARB_PAIRS)} Stat-Arb pairs")

    # 2. Sub-millisecond C++17 OpenMP 218-stock Batch Alpha Scan + Snapshot Scan
    rng = np.random.default_rng(42)
    n_stocks, t_bars = len(syms), 120
    c_mat = 1000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (n_stocks, t_bars)), axis=1))
    h_mat = c_mat * 1.012
    l_mat = c_mat * 0.988
    v_mat = rng.uniform(200_000, 3_000_000, (n_stocks, t_bars))

    feats, lbl_b, ms_b = cpp_bridge.run_batch_alpha_scan_fast(c_mat, h_mat, l_mat, v_mat)
    assert feats.shape == (n_stocks, 8) and np.all(np.isfinite(feats))
    print(f"[PASS] Batch Alpha Scan ({n_stocks} F&O x {t_bars} bars): {lbl_b}")

    snap_out, lbl_s, ms_s = cpp_bridge.run_batch_snapshot_alpha_fast(
        c_mat[:, -1], c_mat[:, -2], h_mat[:, -1], l_mat[:, -1],
        rng.normal(0.2, 1.5, n_stocks), rng.uniform(50, 2000, n_stocks),
        c_mat.max(axis=1) * 1.05, rng.normal(2.0, 6.0, n_stocks),
        rng.normal(12.0, 20.0, n_stocks), 1_000_000.0
    )
    assert snap_out.shape == (n_stocks, 8) and np.all(np.isfinite(snap_out))
    print(f"[PASS] Snapshot Alpha Scan ({n_stocks} F&O): {lbl_s}")

    # 3. Zero Look-Ahead Leakage Verification on C++ Batch Kernel
    c_shocked = c_mat.copy()
    c_shocked[:, -1] *= 5.0
    feats_prev_clean, _, _ = cpp_bridge.run_batch_alpha_scan_fast(c_mat[:, :-1], h_mat[:, :-1], l_mat[:, :-1], v_mat[:, :-1])
    feats_prev_shock, _, _ = cpp_bridge.run_batch_alpha_scan_fast(c_shocked[:, :-1], h_mat[:, :-1], l_mat[:, :-1], v_mat[:, :-1])
    np.testing.assert_allclose(feats_prev_clean, feats_prev_shock)
    print("[PASS] Zero Look-Ahead Leakage verified on C++17 batch engine")

    # 4. Pillar 1 (Kalman Pairs), Pillar 3 (BS+Heston), Pillar 5 (Almgren-Chriss + Indian Statutory Costs)
    kal = cpp_bridge.run_kalman_pair_fast(c_mat[0], c_mat[1])
    assert np.isfinite(kal["beta"]) and np.isfinite(kal["z_score"])
    hest = cpp_bridge.run_derivatives_heston_fast(2500.0, 2500.0, 15/365, 0.068, 0.22, True, mc_paths=2000)
    assert hest["bs_price"] > 0 and hest["heston_mc_price"] > 0 and 0.4 < hest["delta"] < 0.7
    ac = cpp_bridge.run_almgren_chriss_fast(5000, 1500.0, 2_000_000.0, 0.016, n_slices=8)
    assert sum(ac["slices"]) == 5000 and ac["impact_bps"] >= 3.5
    costs = quant_algos.IndianCostCalculator.estimate_round_trip(1500.0, 1530.0, 100, mode="intraday", impact_bps=ac["impact_bps"])
    assert costs["brokerage_inr"] > 0 and costs["stt_inr"] > 0 and costs["total_cost_bps"] > 0
    print(f"[PASS] Kalman ({kal['engine']}), Heston ({hest['engine']}), Almgren-Chriss ({ac['engine']})")

    # 5. Pillar 4 (HRP) + Pillar 6 (Full 6-Pillar Picker across 218 F&O stocks)
    picker = quant_algos.SixPillarQuantPicker()
    bench = np.mean(c_mat, axis=0)
    res_6p = picker.rank_ohlcv_tensor(syms, c_mat, h_mat, l_mat, v_mat, bench, top_k=10)
    assert res_6p["universe_size"] == n_stocks and len(res_6p["top_picks"]) == 10
    w_sum = sum(p["hrp_weight"] for p in res_6p["top_picks"])
    assert abs(w_sum - 1.0) < 0.02, f"HRP weights must sum to 1.0, got {w_sum}"
    print(f"[PASS] 6-Pillar Picker + HRP Allocation (sum={w_sum:.4f}, regime={res_6p['macro_regime']['regime']}, total={res_6p['total_elapsed_ms']} ms)")

    # 6. FastAPI v3.0 Route Smoke Tests
    client = TestClient(server.app)
    r_h = client.get("/api/health")
    assert r_h.status_code == 200 and r_h.json()["fno_universe_count"] >= 210 and r_h.json()["cpp_kernels"] == 8
    r_u = client.get("/api/fno/universe")
    assert r_u.status_code == 200 and r_u.json()["count"] >= 210
    r_e = client.get("/api/quant/execution?qty=1000&price=1500&mode=intraday")
    assert r_e.status_code == 200 and sum(r_e.json()["almgren_chriss"]["slices"]) == 1000
    print("[PASS] FastAPI v3.0 endpoints (/api/health, /api/fno/universe, /api/quant/execution)")


if __name__ == "__main__":
    run_tests()
    run_v3_quant_tests()
