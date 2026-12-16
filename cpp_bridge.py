"""
QuantShelby — Zero-Copy Python-to-C++17 OpenMP Bridge (v3.0)
------------------------------------------------------------
Loads libquant_core.so / quant_core.dll via ctypes and invokes 8 compiled
C++17 OpenMP SIMD kernels directly over contiguous NumPy float64 memory.
"""
from __future__ import annotations

import ctypes
import math
import platform
import time
from pathlib import Path
from typing import Any
import numpy as np


def _load_cpp_lib():
    here = Path(__file__).resolve().parent
    sys_name = platform.system()
    if sys_name == "Windows":
        candidates = [here / "quant_core.dll", here / "libquant_core.dll"]
    elif sys_name == "Darwin":
        candidates = [here / "libquant_core.dylib", here / "quant_core.so"]
    else:
        candidates = [here / "libquant_core.so", here / "quant_core.so"]

    for lib_path in candidates:
        if lib_path.exists():
            try:
                lib = ctypes.CDLL(str(lib_path))
                c_dbl_p = ctypes.POINTER(ctypes.c_double)

                lib.mc_student_t_gbm.argtypes = [
                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double,
                    ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                    c_dbl_p, c_dbl_p,
                ]
                lib.mc_student_t_gbm.restype = None

                lib.markowitz_frontier.argtypes = [
                    c_dbl_p, c_dbl_p,
                    ctypes.c_int, ctypes.c_int,
                    ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
                    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
                ]
                lib.markowitz_frontier.restype = None

                lib.compute_risk_metrics.argtypes = [c_dbl_p, ctypes.c_int, c_dbl_p, c_dbl_p]
                lib.compute_risk_metrics.restype = None

                lib.qs_batch_alpha_scan.argtypes = [
                    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
                    ctypes.c_int, ctypes.c_int, c_dbl_p,
                ]
                lib.qs_batch_alpha_scan.restype = None

                lib.qs_batch_snapshot_alpha.argtypes = [
                    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
                    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
                    ctypes.c_int, ctypes.c_double, c_dbl_p,
                ]
                lib.qs_batch_snapshot_alpha.restype = None

                lib.qs_kalman_pairs_signal.argtypes = [
                    c_dbl_p, c_dbl_p, ctypes.c_int,
                    ctypes.c_double, ctypes.c_double, c_dbl_p,
                ]
                lib.qs_kalman_pairs_signal.restype = None

                lib.qs_derivatives_pricer.argtypes = [
                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, ctypes.c_int,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_int, c_dbl_p,
                ]
                lib.qs_derivatives_pricer.restype = None

                lib.qs_almgren_chriss_schedule.argtypes = [
                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, ctypes.c_int, c_dbl_p,
                ]
                lib.qs_almgren_chriss_schedule.restype = ctypes.c_double

                return lib, str(lib_path.name)
            except Exception:
                continue
    return None, None


_LIB, _LIB_NAME = _load_cpp_lib()
CPP_ENABLED = _LIB is not None


def run_mc_fast(
    spot: float, drift: float, daily_vol: float, tp: float, sl: float,
    horizon: int, n_sims: int = 10000, seed: int = 42,
):
    t0 = time.perf_counter()
    if CPP_ENABLED:
        out_paths = np.empty((horizon + 1, n_sims), dtype=np.float64)
        out_summary = np.empty(8, dtype=np.float64)
        _LIB.mc_student_t_gbm(
            float(spot), float(drift), float(daily_vol), float(tp), float(sl),
            int(horizon), int(n_sims), ctypes.c_uint64(seed),
            out_paths.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_summary.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        summary = {
            "mc_mean": float(out_summary[0]),
            "mc_std": float(out_summary[1]),
            "prob_profit": float(out_summary[2]),
            "prob_touch_tp": float(out_summary[3]),
            "prob_touch_sl": float(out_summary[4]),
            "tp_first_pct": float(out_summary[5]),
            "sl_first_pct": float(out_summary[6]),
            "med_intra_dd": float(out_summary[7]),
        }
        return out_paths, summary, f"C++17 OpenMP ({elapsed_ms:.2f} ms)", elapsed_ms

    rng = np.random.default_rng(seed)
    shocks = rng.standard_t(6.0, size=(horizon, n_sims)) * np.sqrt(4.0 / 6.0)
    cum = np.vstack([np.zeros((1, n_sims)), np.cumsum(drift + daily_vol * shocks, axis=0)])
    paths = np.maximum(spot * np.exp(cum), 0.01)
    term = paths[-1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return paths, {
        "mc_mean": float(np.mean(term)),
        "mc_std": float(np.std(term)),
        "prob_profit": float((term > spot).mean() * 100.0),
    }, f"NumPy Fallback ({elapsed_ms:.2f} ms)", elapsed_ms


def run_markowitz_fast(
    mean_rets: np.ndarray, cov_mat: np.ndarray,
    n_portfolios: int = 50000, rf_rate: float = 0.065,
    max_weight_cap: float = 0.45, seed: int = 42,
):
    t0 = time.perf_counter()
    m_arr = np.ascontiguousarray(mean_rets, dtype=np.float64)
    c_arr = np.ascontiguousarray(cov_mat, dtype=np.float64)
    n_assets = len(m_arr)

    if CPP_ENABLED:
        p_rets = np.empty(n_portfolios, dtype=np.float64)
        p_vols = np.empty(n_portfolios, dtype=np.float64)
        p_sharpes = np.empty(n_portfolios, dtype=np.float64)
        w_sharpe = np.empty(n_assets, dtype=np.float64)
        w_minvol = np.empty(n_assets, dtype=np.float64)
        _LIB.markowitz_frontier(
            m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(n_assets), int(n_portfolios),
            float(rf_rate), float(max_weight_cap), ctypes.c_uint64(seed),
            p_rets.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_vols.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            p_sharpes.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_sharpe.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            w_minvol.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return p_rets, p_vols, p_sharpes, w_sharpe, w_minvol, f"C++17 OpenMP ({elapsed_ms:.2f} ms)", elapsed_ms

    cap = max(max_weight_cap, (1.0 / n_assets) + 0.01)
    rng = np.random.default_rng(seed)
    w_mat = rng.dirichlet(np.ones(n_assets), size=n_portfolios)
    if cap < 0.999:
        for _ in range(6):
            w_mat = np.minimum(w_mat, cap)
            w_mat /= w_mat.sum(axis=1, keepdims=True)
    p_rets = w_mat @ m_arr
    p_vols = np.sqrt(np.einsum("ij,jk,ik->i", w_mat, c_arr, w_mat))
    p_sharpes = (p_rets - rf_rate) / (p_vols + 1e-8)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return (
        p_rets, p_vols, p_sharpes,
        w_mat[int(np.argmax(p_sharpes))],
        w_mat[int(np.argmin(p_vols))],
        f"NumPy Fallback ({elapsed_ms:.2f} ms)",
        elapsed_ms,
    )


def run_risk_fast(daily_rets: np.ndarray):
    t0 = time.perf_counter()
    r_arr = np.ascontiguousarray(daily_rets, dtype=np.float64)
    n = len(r_arr)

    if CPP_ENABLED and n >= 5:
        dd_curve = np.empty(n, dtype=np.float64)
        out_m = np.empty(7, dtype=np.float64)
        _LIB.compute_risk_metrics(
            r_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(n),
            dd_curve.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return dd_curve, {
            "var95": float(out_m[0]),
            "var99": float(out_m[1]),
            "cvar95": float(out_m[2]),
            "skew": float(out_m[3]),
            "ex_kurt": float(out_m[4]),
            "max_dd_pct": float(out_m[5]),
            "ulcer_idx": float(out_m[6]),
        }, f"C++17 SIMD ({elapsed_ms:.3f} ms)"

    cum = np.cumprod(1.0 + r_arr)
    dd_curve = ((cum / np.maximum.accumulate(cum)) - 1.0) * 100.0
    v95 = float(np.percentile(r_arr, 5))
    v99 = float(np.percentile(r_arr, 1))
    cvar95 = float(r_arr[r_arr <= v95].mean())
    mu, sig = float(np.mean(r_arr)), float(np.std(r_arr)) + 1e-8
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return dd_curve, {
        "var95": v95, "var99": v99, "cvar95": cvar95,
        "skew": float(np.mean(((r_arr - mu) / sig) ** 3)),
        "ex_kurt": float(np.mean(((r_arr - mu) / sig) ** 4) - 3.0),
        "max_dd_pct": float(np.min(dd_curve)),
        "ulcer_idx": float(np.sqrt(np.mean(dd_curve ** 2))),
    }, f"NumPy Fallback ({elapsed_ms:.3f} ms)"


def run_batch_alpha_scan_fast(
    close_mat: np.ndarray, high_mat: np.ndarray,
    low_mat: np.ndarray, vol_mat: np.ndarray,
) -> tuple[np.ndarray, str, float]:
    t0 = time.perf_counter()
    c = np.ascontiguousarray(close_mat, dtype=np.float64)
    h = np.ascontiguousarray(high_mat, dtype=np.float64)
    l = np.ascontiguousarray(low_mat, dtype=np.float64)
    v = np.ascontiguousarray(vol_mat, dtype=np.float64)
    n_stocks, t_bars = c.shape
    out = np.zeros((n_stocks, 8), dtype=np.float64)

    if CPP_ENABLED and t_bars >= 65 and n_stocks > 0:
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        _LIB.qs_batch_alpha_scan(
            c.ctypes.data_as(c_dbl_p), h.ctypes.data_as(c_dbl_p),
            l.ctypes.data_as(c_dbl_p), v.ctypes.data_as(c_dbl_p),
            int(n_stocks), int(t_bars), out.ctypes.data_as(c_dbl_p),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return out, f"C++17 OpenMP Batch ({ms:.3f} ms)", ms

    rets = np.diff(np.log(np.maximum(c, 1e-9)), axis=1)
    out[:, 3] = np.std(rets[:, -20:], axis=1) * np.sqrt(252.0)
    out[:, 5] = np.maximum(np.mean(h[:, -14:] - l[:, -14:], axis=1), 1e-9)
    out[:, 6] = v[:, -1] / np.maximum(np.mean(v[:, -21:-1], axis=1), 1e-9)
    out[:, 2] = (c[:, -1] - np.mean(c[:, -21:-1], axis=1)) / np.maximum(np.std(c[:, -21:-1], axis=1), 1e-9)
    out[:, 4] = 0.52
    out[:, 7] = np.clip(out[:, 2] * 20.0, -100.0, 100.0)
    ms = (time.perf_counter() - t0) * 1000.0
    return out, f"NumPy Batch Fallback ({ms:.3f} ms)", ms


def run_batch_snapshot_alpha_fast(
    ltp: np.ndarray, open_px: np.ndarray, high_px: np.ndarray, low_px: np.ndarray,
    pchange: np.ndarray, value_cr: np.ndarray, year_high: np.ndarray,
    ret_30d: np.ndarray, ret_365d: np.ndarray, capital_inr: float = 1_000_000.0,
) -> tuple[np.ndarray, str, float]:
    t0 = time.perf_counter()
    arrs = [
        np.ascontiguousarray(a, dtype=np.float64)
        for a in (ltp, open_px, high_px, low_px, pchange, value_cr, year_high, ret_30d, ret_365d)
    ]
    n_stocks = len(arrs[0])
    out = np.zeros((n_stocks, 8), dtype=np.float64)

    if CPP_ENABLED and n_stocks > 0:
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        _LIB.qs_batch_snapshot_alpha(
            *[a.ctypes.data_as(c_dbl_p) for a in arrs],
            int(n_stocks), float(capital_inr), out.ctypes.data_as(c_dbl_p),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return out, f"C++17 OpenMP Snapshot ({ms:.3f} ms)", ms

    p, op, hi, lo, pc, vc, yh, r30, r365 = arrs
    p = np.maximum(p, 1e-6)
    hi = np.maximum(hi, p)
    lo = np.minimum(lo, p)
    op = np.where(op > 1e-6, op, p)
    yh = np.where(yh > 1e-6, yh, hi)
    rng_pos = np.where((hi - lo) > 0.01, np.clip((p - lo) / (hi - lo), 0.0, 1.0), 0.5)
    open_drv = ((p - op) / op) * 100.0
    dist_52h = ((p - yh) / yh) * 100.0
    liq_sc = np.clip(np.log1p(np.maximum(vc, 0.0)) / 7.0, 0.0, 1.0)
    cs_z = (pc - np.mean(pc)) / max(float(np.std(pc)), 1e-6)
    park_d = np.where((hi > lo) & (lo > 1e-6), np.log(hi / lo) / np.sqrt(4.0 * np.log(2.0)), 0.015)
    est_vol = np.clip(park_d * np.sqrt(252.0), 0.10, 1.20)
    part = ((capital_inr * 0.10) / 1e7) / np.maximum(vc, 0.5)
    impact_bps = np.clip(3.5 + (park_d * 100.0) * np.sqrt(np.maximum(part, 1e-6)) * 100.0, 3.5, 95.0)

    out[:, 0] = np.clip(pc, -5, 8) * 6.5 + np.clip(open_drv, -4, 6) * 5.0 + rng_pos * 22.0 + liq_sc * 18.0 - impact_bps * 0.12
    out[:, 1] = np.clip(-pc, -5, 8) * 6.5 + np.clip(-open_drv, -4, 6) * 5.0 + (1.0 - rng_pos) * 22.0 + liq_sc * 18.0 - impact_bps * 0.12
    out[:, 2] = (100.0 + np.clip(dist_52h, -40, 0) * 2.2) * 0.45 + np.clip(r30, -15, 30) * 1.4 + np.clip(pc, -3, 5) * 3.0 + liq_sc * 18.0 - impact_bps * 0.10
    out[:, 3] = np.clip(r365, -20, 80) * 0.70 + (100.0 + np.clip(dist_52h, -45, 0) * 1.6) * 0.35 + liq_sc * 25.0 - est_vol * 12.0
    out[:, 4] = cs_z
    out[:, 5] = est_vol
    out[:, 6] = impact_bps
    out[:, 7] = liq_sc
    ms = (time.perf_counter() - t0) * 1000.0
    return out, f"NumPy Snapshot Fallback ({ms:.3f} ms)", ms


def run_kalman_pair_fast(
    y_prices: np.ndarray, x_prices: np.ndarray,
    delta_q: float = 1e-4, obs_r: float = 1e-3,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    yc = np.ascontiguousarray(y_prices, dtype=np.float64)
    xc = np.ascontiguousarray(x_prices, dtype=np.float64)
    n = min(len(yc), len(xc))
    if n < 30:
        return {"beta": 1.0, "alpha": 0.0, "z_score": 0.0, "adf_t": 0.0, "cointegrated": False, "engine": "insufficient_data"}

    if CPP_ENABLED:
        out = np.zeros(4, dtype=np.float64)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        _LIB.qs_kalman_pairs_signal(
            yc[-n:].ctypes.data_as(c_dbl_p), xc[-n:].ctypes.data_as(c_dbl_p),
            int(n), float(delta_q), float(obs_r), out.ctypes.data_as(c_dbl_p),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "beta": round(float(out[0]), 4),
            "alpha": round(float(out[1]), 4),
            "z_score": round(float(out[2]), 3),
            "adf_t": round(float(out[3]), 3),
            "cointegrated": bool(out[3] < -2.86),
            "engine": f"C++17 Kalman ({ms:.3f} ms)",
        }

    ly = np.log(np.maximum(yc[-n:], 1e-9))
    lx = np.log(np.maximum(xc[-n:], 1e-9))
    beta, alpha = np.polyfit(lx, ly, 1)
    spread = ly - (beta * lx + alpha)
    z = float((spread[-1] - np.mean(spread)) / max(float(np.std(spread)), 1e-9))
    de = np.diff(spread)
    ep = spread[:-1]
    gamma = float(np.dot(ep, de) / max(float(np.dot(ep, ep)), 1e-12))
    resid = de - gamma * ep
    se = float(np.sqrt((np.sum(resid ** 2) / max(n - 2, 1)) / max(float(np.dot(ep, ep)), 1e-12)))
    adf_t = gamma / max(se, 1e-12)
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "beta": round(float(beta), 4),
        "alpha": round(float(alpha), 4),
        "z_score": round(z, 3),
        "adf_t": round(float(adf_t), 3),
        "cointegrated": bool(adf_t < -2.86),
        "engine": f"NumPy Kalman Fallback ({ms:.3f} ms)",
    }


def run_derivatives_heston_fast(
    S: float, K: float, T: float, r: float, sigma: float,
    is_call: bool = True, kappa: float = 2.0, theta_v: float | None = None,
    xi: float = 0.35, rho: float = -0.65, mc_paths: int = 4000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tv = float(theta_v) if theta_v is not None else float(sigma * sigma)
    if CPP_ENABLED:
        out = np.zeros(6, dtype=np.float64)
        _LIB.qs_derivatives_pricer(
            float(S), float(K), float(T), float(r), float(sigma),
            int(1 if is_call else 0),
            float(kappa), float(tv), float(xi), float(rho),
            int(mc_paths), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        ms = (time.perf_counter() - t0) * 1000.0
        bs_px, hest_px = float(out[0]), float(out[5])
        edge_pct = ((hest_px - bs_px) / max(bs_px, 1e-6)) * 100.0
        return {
            "bs_price": round(bs_px, 2),
            "heston_mc_price": round(hest_px, 2),
            "vol_skew_edge_pct": round(edge_pct, 2),
            "delta": round(float(out[1]), 4),
            "gamma": round(float(out[2]), 5),
            "vega": round(float(out[3]), 3),
            "theta": round(float(out[4]), 3),
            "engine": f"C++17 OpenMP Heston ({ms:.2f} ms)",
        }

    sqrtT = math.sqrt(max(T, 1e-5))
    sig = max(sigma, 1e-4)
    d1 = (math.log(max(S, 1e-6) / max(K, 1e-6)) + (r + 0.5 * sig * sig) * T) / (sig * sqrtT)
    d2 = d1 - sig * sqrtT
    cdf = lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0))
    pdf = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    disc = math.exp(-r * T)
    bs_px = S * cdf(d1) - K * disc * cdf(d2) if is_call else K * disc * cdf(-d2) - S * cdf(-d1)
    delta = cdf(d1) if is_call else cdf(d1) - 1.0
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "bs_price": round(bs_px, 2),
        "heston_mc_price": round(bs_px, 2),
        "vol_skew_edge_pct": 0.0,
        "delta": round(delta, 4),
        "gamma": round(pdf(d1) / (S * sig * sqrtT), 5),
        "vega": round((S * pdf(d1) * sqrtT) / 100.0, 3),
        "theta": round((-S * pdf(d1) * sig / (2.0 * sqrtT)) / 365.0, 3),
        "engine": f"NumPy BS Fallback ({ms:.2f} ms)",
    }


def run_almgren_chriss_fast(
    total_qty: int, price: float, adv_shares: float, daily_vol: float,
    n_slices: int = 8, risk_aversion: float = 1e-5,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if total_qty <= 0 or n_slices <= 0:
        return {"impact_bps": 0.0, "slices": [], "engine": "noop"}

    if CPP_ENABLED:
        sched = np.zeros(n_slices, dtype=np.float64)
        impact_bps = _LIB.qs_almgren_chriss_schedule(
            float(total_qty), float(price), float(max(adv_shares, 1.0)),
            float(max(daily_vol, 0.005)), float(risk_aversion), int(n_slices),
            sched.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        int_slices = [max(0, int(round(x))) for x in sched]
        diff = int(total_qty) - sum(int_slices)
        if int_slices:
            int_slices[-1] = max(0, int_slices[-1] + diff)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "impact_bps": round(float(impact_bps), 2),
            "slices": int_slices,
            "engine": f"C++17 Almgren-Chriss ({ms:.3f} ms)",
        }

    base = total_qty // n_slices
    rem = total_qty - base * n_slices
    slices = [base + (1 if i < rem else 0) for i in range(n_slices)]
    part = total_qty / max(adv_shares, 1.0)
    impact_bps = min(150.0, max(3.5, 3.5 + daily_vol * 100.0 * np.sqrt(part) * 100.0))
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "impact_bps": round(float(impact_bps), 2),
        "slices": slices,
        "engine": f"NumPy TWAP Fallback ({ms:.3f} ms)",
    }
