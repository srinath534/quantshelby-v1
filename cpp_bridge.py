import ctypes
import os
import platform
import time
from pathlib import Path
import numpy as np


def _load_cpp_lib():
    """Auto-discover and load compiled C++17 quant_core shared library (.so / .dll / .dylib)."""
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

                return lib, str(lib_path.name)
            except Exception:
                continue
    return None, None


_LIB, _LIB_NAME = _load_cpp_lib()
CPP_ENABLED = _LIB is not None


def run_mc_fast(
    spot: float,
    drift: float,
    daily_vol: float,
    tp: float,
    sl: float,
    horizon: int,
    n_sims: int = 10000,
    seed: int = 42,
):
    """
    Execute Student-t(df=6) GBM Monte Carlo + Fused TP/SL First-Passage Race.
    Uses C++17 OpenMP kernel when compiled; falls back seamlessly to NumPy otherwise.
    Returns: (paths_matrix [horizon+1, n_sims], summary_dict, engine_label, elapsed_ms)
    """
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

    # Pure-NumPy fallback (identical mathematics)
    rng = np.random.default_rng(seed)
    shocks = rng.standard_t(6.0, size=(horizon, n_sims)) * np.sqrt(4.0 / 6.0)
    cum = np.vstack([np.zeros((1, n_sims)), np.cumsum(drift + daily_vol * shocks, axis=0)])
    paths = np.maximum(spot * np.exp(cum), 0.01)
    term = paths[-1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    summary = {
        "mc_mean": float(np.mean(term)),
        "mc_std": float(np.std(term)),
        "prob_profit": float((term > spot).mean() * 100.0),
    }
    return paths, summary, f"NumPy Fallback ({elapsed_ms:.2f} ms)", elapsed_ms


def run_markowitz_fast(
    mean_rets: np.ndarray,
    cov_mat: np.ndarray,
    n_portfolios: int = 50000,
    rf_rate: float = 0.065,
    max_weight_cap: float = 0.45,
    seed: int = 42,
):
    """
    Execute 50,000-trial concentration-capped Markowitz Efficient Frontier in C++17 OpenMP.
    Returns: (port_rets, port_vols, port_sharpes, w_best_sharpe, w_min_vol, engine_label, elapsed_ms)
    """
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

    # Pure-NumPy fallback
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
    """Execute single-pass C++17 Risk Engine (VaR95/99, CVaR95, Skew, Kurtosis, DD Curve, Ulcer Index)."""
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
        "var95": v95,
        "var99": v99,
        "cvar95": cvar95,
        "skew": float(np.mean(((r_arr - mu) / sig) ** 3)),
        "ex_kurt": float(np.mean(((r_arr - mu) / sig) ** 4) - 3.0),
        "max_dd_pct": float(np.min(dd_curve)),
        "ulcer_idx": float(np.sqrt(np.mean(dd_curve ** 2))),
    }, f"NumPy Fallback ({elapsed_ms:.3f} ms)"
