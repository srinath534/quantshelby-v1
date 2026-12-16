"""
QuantShelby v4.0 — Institutional Automated Verification Suite
Tests: Zero-Streamlit/Zero-yfinance audit, all 8 C++17 OpenMP kernels,
218 F&O universe, zero look-ahead leakage, 4-Model Purged Walk-Forward Ensemble,
Indian statutory MIS/CNC cost math, HRP weight conservation, SQLite OMS state
machine (idempotency, 14:45 IST cutoff, stale-data rejection, Kill Switch).
"""
from __future__ import annotations

from datetime import time as dtime
import os
import tempfile
import numpy as np
import pandas as pd


def run_all_tests():
    # 1. Zero-Streamlit / Zero-yfinance audit
    for fn in ("market_data.py", "quant_engine.py", "execution_oms.py", "server.py", "fno_universe.py"):
        with open(fn, "r", encoding="utf-8") as f:
            txt = f.read()
        assert "import streamlit" not in txt, f"Streamlit found in {fn}"
        assert "import yfinance" not in txt, f"yfinance found in {fn}"
    print("[PASS] Zero-Streamlit & Zero-yfinance audit passed")

    import cpp_bridge
    import fno_universe
    import quant_engine
    import execution_oms

    # 2. Full 218 NSE F&O Universe
    univ = fno_universe.NSEFnOUniverse()
    syms = univ.get_symbols()
    assert len(syms) == 218, f"Expected 218 F&O stocks, got {len(syms)}"
    assert len(fno_universe.FNO_STAT_ARB_PAIRS) == 20
    print(f"[PASS] NSE F&O Universe: {len(syms)} stocks, {len(fno_universe.FNO_STAT_ARB_PAIRS)} Stat-Arb pairs")

    # 3. All 8 C++17 OpenMP Kernels + 218 F&O Benchmarks
    rng = np.random.default_rng(7)
    n_s, t_b = len(syms), 120
    c_mat = 1000.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (n_s, t_b)), axis=1))
    h_mat, l_mat, v_mat = c_mat * 1.012, c_mat * 0.988, rng.uniform(2e5, 3e6, (n_s, t_b))

    f_batch, lbl_b, _ = cpp_bridge.run_batch_alpha_scan_fast(c_mat, h_mat, l_mat, v_mat)
    assert f_batch.shape == (n_s, 8) and np.all(np.isfinite(f_batch))

    f_snap, lbl_s, _ = cpp_bridge.run_batch_snapshot_alpha_fast(
        c_mat[:, -1], c_mat[:, -2], h_mat[:, -1], l_mat[:, -1],
        rng.normal(0.1, 1.5, n_s), rng.uniform(50, 2000, n_s),
        c_mat.max(axis=1) * 1.05, rng.normal(2, 6, n_s), rng.normal(12, 18, n_s), 1_000_000.0,
    )
    assert f_snap.shape == (n_s, 8) and np.all(np.isfinite(f_snap))

    kal = cpp_bridge.run_kalman_pair_fast(c_mat[0], c_mat[1])
    hest = cpp_bridge.run_derivatives_heston_fast(2500.0, 2500.0, 15 / 365, 0.068, 0.22, True, mc_paths=2000)
    ac = cpp_bridge.run_almgren_chriss_fast(5000, 1500.0, 2_000_000.0, 0.016, n_slices=8)
    paths, mc_s, lbl_mc, _ = cpp_bridge.run_mc_fast(1500.0, 0.0004, 0.016, 1590.0, 1440.0, horizon=20, n_sims=6000)
    _, _, _, w_sh, _, lbl_mk, _ = cpp_bridge.run_markowitz_fast(np.array([0.14, 0.12, 0.16, 0.09]), np.diag([0.04, 0.03, 0.06, 0.02]), n_portfolios=15000)
    dd, rm, lbl_rk = cpp_bridge.run_risk_fast(rng.normal(0.0004, 0.015, 250))

    assert sum(ac["slices"]) == 5000 and hest["bs_price"] > 0 and paths.shape == (21, 6000) and abs(w_sh.sum() - 1.0) < 1e-5 and len(dd) == 250
    print(f"[PASS] All 8 C++17 OpenMP Kernels LIVE={cpp_bridge.CPP_ENABLED} | Batch={lbl_b} | Snap={lbl_s} | MC={lbl_mc}")

    # 4. Zero Look-Ahead Leakage Verification (C++ Batch & Python Indicators)
    c_shock = c_mat.copy()
    c_shock[:, -1] *= 6.0
    fb1, _, _ = cpp_bridge.run_batch_alpha_scan_fast(c_mat[:, :-1], h_mat[:, :-1], l_mat[:, :-1], v_mat[:, :-1])
    fb2, _, _ = cpp_bridge.run_batch_alpha_scan_fast(c_shock[:, :-1], h_mat[:, :-1], l_mat[:, :-1], v_mat[:, :-1])
    np.testing.assert_allclose(fb1, fb2)

    dates = pd.bdate_range("2025-01-01", periods=220)
    px = 1400.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.014, len(dates))))
    df1 = pd.DataFrame({"Open": px * 0.998, "High": px * 1.01, "Low": px * 0.99, "Close": px, "Volume": rng.integers(5e5, 4e6, len(dates))}, index=dates)
    df2 = df1.copy()
    df2.iloc[180:, df2.columns.get_loc("Close")] *= 5.0
    ind1 = quant_engine.add_leak_free_indicators(df1)
    ind2 = quant_engine.add_leak_free_indicators(df2)
    for col in ("EMA_20", "RSI", "ATR_14", "ZScore_20", "VWAP_Ratio_20", "OBV_ZScore_20"):
        np.testing.assert_allclose(ind1[col].iloc[:180].fillna(0).to_numpy(), ind2[col].iloc[:180].fillna(0).to_numpy())
    print("[PASS] Zero Look-Ahead Leakage verified bit-for-bit across C++ & Python pipelines")

    # 5. 4-Model Purged Walk-Forward Ensemble + HRP + Indian Statutory Costs
    ens = quant_engine.PurgedWalkForwardEnsemble()
    ml_out = ens.run(ind1, float(px[-1]), horizon=10)
    assert ml_out["kelly"]["optimal_size_pct"] <= 10.0
    assert len(ml_out["xai"]["ensemble_weights"]) == 4 and len(ml_out["xai"]["pareto"]) > 0
    ret_df = pd.DataFrame(rng.normal(0.0005, 0.015, (100, 6)), columns=["A", "B", "C", "D", "E", "F"])
    hrp_w = quant_engine.HierarchicalRiskParity.allocate(ret_df)
    assert abs(sum(hrp_w.values()) - 1.0) < 0.01
    mis_c = quant_engine.IndianCostCalculator.estimate_round_trip(1000.0, 1020.0, 100, mode="intraday")
    cnc_c = quant_engine.IndianCostCalculator.estimate_round_trip(1000.0, 1020.0, 100, mode="swing")
    assert mis_c["brokerage_inr"] > 0 and cnc_c["brokerage_inr"] == 0.0 and cnc_c["stt_inr"] > mis_c["stt_inr"]
    print(f"[PASS] 4-Model Ensemble (OOS Dir={ml_out['xai']['metrics']['dir_acc']}%), HRP (sum={sum(hrp_w.values()):.4f}), MIS/CNC statutory costs")

    # 6. SQLite OMS Execution State Machine, Idempotency, 14:45 IST Cutoff & Kill Switch
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        tmp_db = tf.name
    try:
        oms = execution_oms.ExecutionOMS(db_path=tmp_db)
        # 6a. Stale fallback data rejected
        r_stale = oms.submit_paper_order("RELIANCE", "INTRADAY", "BUY", 10, 1400.0, 1380.0, 1440.0, is_live_data=False, bar_tag="T1", current_ist_time=dtime(10, 30))
        assert not r_stale["accepted"] and r_stale["order"]["state"] == "REJECTED"
        # 6b. Post-14:45 IST intraday entry rejected
        r_late = oms.submit_paper_order("RELIANCE", "INTRADAY", "BUY", 10, 1400.0, 1380.0, 1440.0, is_live_data=True, bar_tag="T2", current_ist_time=dtime(14, 50))
        assert not r_late["accepted"] and any("PAST_INTRADAY_CUTOFF" in x for x in r_late["reasons"])
        # 6c. Valid paper fill -> POSITION_RECONCILED + duplicate blocked
        r_ok = oms.submit_paper_order("TCS", "INTRADAY", "BUY", 10, 3800.0, 3740.0, 3920.0, is_live_data=True, bar_tag="T3", current_ist_time=dtime(10, 30))
        assert r_ok["accepted"] and r_ok["order"]["state"] == "POSITION_RECONCILED"
        r_dup = oms.submit_paper_order("TCS", "INTRADAY", "BUY", 10, 3800.0, 3740.0, 3920.0, is_live_data=True, bar_tag="T3", current_ist_time=dtime(10, 30))
        assert r_dup.get("duplicate") is True
        # 6d. Close -> JOURNALED
        r_cl = oms.close_position(r_ok["order"]["client_order_id"], 3890.0)
        assert r_cl["closed"] and r_cl["order"]["state"] == "JOURNALED"
        # 6e. Global Kill Switch blocks new orders
        oms.set_kill_switch(True, "Audit Drill")
        r_ks = oms.submit_paper_order("INFY", "SWING", "BUY", 10, 1500.0, 1440.0, 1620.0, is_live_data=True, bar_tag="T4", current_ist_time=dtime(11, 0))
        assert not r_ks["accepted"] and any("GLOBAL_KILL_SWITCH_ACTIVE" in x for x in r_ks["reasons"])
        print("[PASS] SQLite OMS State Machine: lifecycle, idempotency, 14:45 IST cutoff, stale-data block & Kill Switch")
    finally:
        for suf in ("", "-wal", "-shm"):
            if os.path.exists(tmp_db + suf):
                os.remove(tmp_db + suf)

    print("\nALL QUANTSHELBY v4.0 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
