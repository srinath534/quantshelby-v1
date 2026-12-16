"""
QuantShelby v4.0 — Clean Institutional NSE Quantitative Terminal (FastAPI)
--------------------------------------------------------------------------
Zero Streamlit, Zero yfinance, Zero external chart CDN failures.
Serves the 11-tab responsive Heritage Brass & Smoked Charcoal UI and all
C++17 OpenMP quantitative, 218 F&O, 4-model ML/XAI, Risk, Portfolio, and OMS APIs.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd

import cpp_bridge
from execution_oms import ExecutionOMS
from fno_universe import FNO_STAT_ARB_PAIRS, FNO_STOCKS_218, FNO_UPCOMING_DEC30_2026, NSEFnOUniverse
from market_data import (
    IST,
    LIQUID_LEADERS,
    MarketDataEngine,
    SECTOR_UNIVERSES,
    clean_symbol,
    get_nse_market_status,
)
from quant_engine import (
    HierarchicalRiskParity,
    IndianCostCalculator,
    PurgedWalkForwardEnsemble,
    add_leak_free_indicators,
    build_trade_plan,
)

logging.basicConfig(level=os.getenv("QUANTSHELBY_LOG_LEVEL", "INFO"), format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("quantshelby.server")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="QuantShelby Institutional NSE Terminal", version="4.0.0")
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

mkt = MarketDataEngine(timeout=6.5, max_concurrency=12)
fno_univ = NSEFnOUniverse()
ensemble = PurgedWalkForwardEnsemble()
oms = ExecutionOMS()


@app.on_event("startup")
def _startup_prewarm():
    mkt.prewarm_async()
    threading.Thread(target=lambda: fno_univ.sync(force_refresh=False), daemon=True).start()


def _slist(s: pd.Series, nd: int = 2) -> list[float | None]:
    out = []
    for v in s:
        try:
            fv = float(v)
            out.append(None if (math.isnan(fv) or math.isinf(fv)) else round(fv, nd))
        except Exception:
            out.append(None)
    return out


def _cached_ml(sym: str, df_ind: pd.DataFrame, spot: float, horizon: int = 10) -> dict[str, Any]:
    last_bar = str(df_ind.index[-1])[:10] if len(df_ind) else "empty"
    ck = f"ml4:{sym}:{last_bar}:{horizon}:{len(df_ind)}"
    hit, _ = mkt.cache.get(ck)
    if hit is not None:
        return hit
    res = ensemble.run(df_ind, spot, horizon=horizon)
    mkt.cache.set(ck, res, ttl=240.0)
    return res


@app.get("/")
def serve_ui():
    idx = STATIC_DIR / "index.html"
    if idx.exists():
        return FileResponse(str(idx), headers={"Cache-Control": "no-store, must-revalidate"})
    return JSONResponse({"error": "Frontend index.html missing"}, status_code=500)


@app.get("/api/health")
def api_health():
    return {
        "status": "OK",
        "version": "4.0.0",
        "cpp_enabled": cpp_bridge.CPP_ENABLED,
        "cpp_kernels": 8 if cpp_bridge.CPP_ENABLED else 0,
        "cpp_engine": "C++17 OpenMP Native (8 Kernels)" if cpp_bridge.CPP_ENABLED else "Vectorized NumPy Fallback",
        "fno_universe_count": len(fno_univ.universe),
        "fno_source": fno_univ.source,
        "execution_mode": oms.execution_mode,
        "kill_switch_global": oms.kill_switch_global,
        "live_trading_enabled": False,
        "market_status": get_nse_market_status(),
        "last_nse_error": mkt.last_error,
    }


@app.get("/api/tickers")
def api_tickers():
    return {"tickers": mkt.get_all_tickers(), "sectors": list(SECTOR_UNIVERSES.keys())}


@app.get("/api/macro")
def api_macro():
    return mkt.get_macro_ribbon()


@app.get("/api/extras/{ticker}")
def api_extras(ticker: str):
    sym = clean_symbol(ticker)
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_d = ex.submit(mkt.get_market_depth, sym)
        f_oc = ex.submit(mkt.get_option_chain_summary, sym)
        return {"symbol": sym, "depth": f_d.result(), "option_chain": f_oc.result()}


@app.websocket("/ws/live/{ticker}")
async def ws_live(ws: WebSocket, ticker: str):
    await ws.accept()
    sym = clean_symbol(ticker)
    try:
        while True:
            q = await asyncio.to_thread(mkt.get_equity_quote, sym, False)
            if q:
                await ws.send_json({"type": "quote", "data": q})
            await asyncio.sleep(4.0)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


# ------------------------------------------------------------------
# TAB 1 (TERM) & TAB 4 (XAI)
# ------------------------------------------------------------------
@app.get("/api/terminal/{ticker}")
def api_terminal(ticker: str, period: str = Query("1y"), horizon: int = Query(10, ge=3, le=30), force: bool = Query(False)):
    t0 = time.perf_counter()
    sym = clean_symbol(ticker)
    if force:
        mkt.cache.clear(f"q:{sym}")
        mkt.cache.clear(f"ohlcv:{sym}")
        mkt.cache.clear(f"ml4:{sym}")

    with ThreadPoolExecutor(max_workers=2) as ex:
        fq = ex.submit(mkt.get_equity_quote, sym, False)
        fd = ex.submit(mkt.get_historical_ohlcv, sym, period)
        quote = fq.result()
        df_raw, ohlcv_ms, ohlcv_src = fd.result()

    if df_raw.empty and not quote:
        return JSONResponse({"error": f"No live or historical NSE data available for {sym}.", "detail": mkt.last_error}, status_code=503)

    t_proc = time.perf_counter()
    if not df_raw.empty:
        if quote and quote.get("ltp"):
            today_ts = pd.Timestamp(datetime.now(IST).date())
            qo, qh, ql, qc, qv = float(quote.get("open") or quote["ltp"]), float(quote.get("high") or quote["ltp"]), float(quote.get("low") or quote["ltp"]), float(quote["ltp"]), float(quote.get("volume") or 0.0)
            if df_raw.index[-1].date() == today_ts.date():
                df_raw.iloc[-1] = [qo, max(qh, qo, qc), min(ql, qo, qc), qc, qv if qv > 0 else df_raw.iloc[-1]["Volume"]]
            elif get_nse_market_status()["state"] in ("OPEN", "POST_CLOSE"):
                live_row = pd.DataFrame([{"Open": qo, "High": max(qh, qo, qc), "Low": min(ql, qo, qc), "Close": qc, "Volume": qv}], index=[today_ts])
                df_raw = pd.concat([df_raw, live_row])

        df_ind = add_leak_free_indicators(df_raw)
        spot = quote["ltp"] if (quote and quote.get("ltp")) else float(df_ind["Close"].iloc[-1])
        ml_xai = _cached_ml(sym, df_ind, spot, horizon=horizon)
        tail = df_ind.tail(220)
        chart = {
            "dates": [d.strftime("%Y-%m-%d") for d in tail.index],
            "open": _slist(tail["Open"]), "high": _slist(tail["High"]),
            "low": _slist(tail["Low"]), "close": _slist(tail["Close"]),
            "volume": _slist(tail["Volume"], 0),
            "ema20": _slist(tail["EMA_20"]), "ema50": _slist(tail["EMA_50"]), "ema200": _slist(tail["EMA_200"]),
            "vwap": _slist(tail["VWAP_Line"]),
            "rsi14": _slist(tail["RSI"]),
            "macd": _slist(tail["MACD_Norm"], 4), "macd_hist": _slist(tail["MACD_Hist_Norm"], 4),
        }
    else:
        spot, ml_xai, chart = quote["ltp"], {}, {}

    if not quote:
        lc = float(df_raw["Close"].iloc[-1])
        pc = float(df_raw["Close"].iloc[-2]) if len(df_raw) >= 2 else lc
        quote = {
            "symbol": sym, "company_name": sym, "industry": "NSE Equity",
            "ltp": round(lc, 2), "prev_close": round(pc, 2),
            "open": round(float(df_raw["Open"].iloc[-1]), 2), "high": round(float(df_raw["High"].iloc[-1]), 2), "low": round(float(df_raw["Low"].iloc[-1]), 2),
            "change": round(lc - pc, 2), "pchange": round(((lc - pc) / pc * 100.0) if pc else 0.0, 2),
            "source": f"{ohlcv_src} (EOD Fallback)", "source_ts": df_raw.index[-1].strftime("%d-%b-%Y"),
            "fetch_ms": ohlcv_ms, "is_stale": True,
        }

    return {
        "symbol": sym, "quote": quote, "chart": chart, "ml_xai": ml_xai,
        "telemetry": {
            "fetch_ms": round(max(quote.get("fetch_ms", 0.0), ohlcv_ms), 2),
            "proc_ms": round((time.perf_counter() - t_proc) * 1000.0, 2),
            "server_total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "ohlcv_source": ohlcv_src, "cpp_enabled": cpp_bridge.CPP_ENABLED,
        },
    }


# ------------------------------------------------------------------
# TAB 2 (AI): 6-PILLAR ALPHA DESK (C++17 OPENMP)
# ------------------------------------------------------------------
@app.get("/api/aidesk")
def api_aidesk(
    index_name: str = Query("NSE F&O 218"),
    mode: str = Query("intraday"),
    top_n: int = Query(15, ge=5, le=250),
    deep_ml: bool = Query(False),
    capital: float = Query(1_000_000.0, ge=50_000.0),
):
    t0 = time.perf_counter()
    snap, src = mkt.get_universe_snapshot(index_name)
    if snap is None or snap.empty:
        return JSONResponse({"error": "Unable to fetch live NSE universe snapshot.", "detail": mkt.last_error}, status_code=503)

    df = snap.copy()
    fno_set = set(fno_univ.get_symbols())
    if index_name.strip().upper() in ("NSE F&O 218", "NSE F&O 210+", "SECURITIES IN F&O") and len(df) > 250:
        sub = df[df["symbol"].isin(fno_set)]
        if len(sub) >= 40:
            df = sub.copy()

    cpp_mat, cpp_lbl, cpp_ms = cpp_bridge.run_batch_snapshot_alpha_fast(
        df["ltp"].to_numpy(float), df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float),
        df["pChange"].to_numpy(float), df["value_cr"].to_numpy(float), df["yearHigh"].to_numpy(float),
        df["perChange30d"].to_numpy(float), df["perChange365d"].to_numpy(float), float(capital),
    )
    df["buy_score"], df["sell_score"], df["swing_score"], df["lt_score"] = cpp_mat[:, 0], cpp_mat[:, 1], cpp_mat[:, 2], cpp_mat[:, 3]
    df["stat_arb_z"], df["est_vol_ann"], df["impact_bps"], df["liq_score"] = cpp_mat[:, 4], cpp_mat[:, 5], cpp_mat[:, 6], cpp_mat[:, 7]
    df["range_pos"] = np.where((df["high"] - df["low"]) > 0.01, (df["ltp"] - df["low"]) / (df["high"] - df["low"]), 0.5)
    df["intraday_rng_pct"] = np.where(df["ltp"] > 0, (df["high"] - df["low"]) / df["ltp"] * 100.0, 1.5)
    df["open_drive"] = np.where(df["open"] > 0, (df["ltp"] - df["open"]) / df["open"] * 100.0, 0.0)
    df["dist_52h"] = np.where(df["yearHigh"] > 0, (df["ltp"] - df["yearHigh"]) / df["yearHigh"] * 100.0, -20.0)

    adv, dec = int((df["pChange"] > 0).sum()), int((df["pChange"] < 0).sum())
    breadth_pct = round(adv / max(adv + dec, 1) * 100.0, 1)
    regime = "RISK-ON EXPANSION" if breadth_pct >= 62 else ("DEFENSIVE / DISTRIBUTION" if breadth_pct <= 38 else "SELECTIVE ROTATION")
    mode_l = mode.lower()
    picks: list[dict[str, Any]] = []

    def _pack(r, sig: str, sc: float, conf: float, risk: str, rat: str, is_sell: bool) -> dict[str, Any]:
        sym, ltp, rng_pct = str(r["symbol"]), round(float(r["ltp"]), 2), round(float(r["intraday_rng_pct"]), 2)
        plan = build_trade_plan(ltp, rng_pct, is_sell, mode_l)
        vol_a, imp, cs_z = float(r["est_vol_ann"]), round(float(r["impact_bps"]), 2), round(float(r["stat_arb_z"]), 2)
        hest = cpp_bridge.run_derivatives_heston_fast(ltp, ltp, 15.0 / 365.0, 0.068, max(vol_a, 0.14), not is_sell, mc_paths=800) if len(picks) < 12 else {"vol_skew_edge_pct": 0.0, "delta": -0.48 if is_sell else 0.52}
        stop_d = max(abs(ltp - plan["stop_loss"]), ltp * 0.005)
        qty = max(1, min(int((capital * (0.005 if mode_l == "intraday" else 0.01)) // stop_d), int((capital * 0.18) // max(ltp, 1e-4))))
        costs = IndianCostCalculator.estimate_round_trip(ltp, plan["target_1"], qty, mode=mode_l, impact_bps=imp)
        return {
            "symbol": sym, "is_fno": sym in fno_set, "lot_size": fno_univ.get_lot_size(sym),
            "ltp": ltp, "pchange": round(float(r["pChange"]), 2), "signal": sig, "side": "SELL" if is_sell else "BUY",
            "score": sc, "confidence": conf, "risk": risk, **plan,
            "dist_52h_pct": round(float(r["dist_52h"]), 1), "ret_30d_pct": round(float(r.get("perChange30d", 0)), 1),
            "ret_1y_pct": round(float(r.get("perChange365d", 0)), 1), "value_cr": round(float(r.get("value_cr", 0)), 1),
            "stat_arb_z": cs_z, "est_vol_pct": round(vol_a * 100.0, 1), "heston_edge_pct": hest["vol_skew_edge_pct"],
            "impact_bps": imp, "total_cost_bps": costs["total_cost_bps"], "recommended_qty": qty,
            "factors": {
                "momentum": round(max(5, min(99, 50 + (-float(r["pChange"]) if is_sell else float(r["pChange"])) * 10)), 1),
                "structure": round(max(5, min(99, ((1 - float(r["range_pos"])) if is_sell else float(r["range_pos"])) * 100)), 1),
                "liquidity": round(float(r["liq_score"]) * 100, 1),
                "trend": round(max(5, min(99, 100 + float(r["dist_52h"]) * 1.8)), 1),
            },
            "rationale": f"{rat} | Z={cs_z:+.2f}, Vol={vol_a*100:.0f}%, Impact={imp:.1f}bps.",
        }

    if mode_l == "intraday":
        nb = max(5, (top_n + 1) // 2)
        for _, r in df[df["pChange"] > 0].sort_values("buy_score", ascending=False).head(nb).iterrows():
            sc = round(max(15, min(98.5, float(r["buy_score"]) + 20)), 1)
            picks.append(_pack(r, "INTRADAY BUY", sc, round(min(95, 52 + sc * 0.41), 1), "MODERATE" if abs(r["pChange"]) < 4.5 else "ELEVATED", f"Open drive {r['open_drive']:+.2f}%, {r['range_pos']*100:.0f}% range", False))
        for _, r in df[df["pChange"] < 0].sort_values("sell_score", ascending=False).head(max(4, top_n - len(picks))).iterrows():
            sc = round(max(15, min(98.5, float(r["sell_score"]) + 20)), 1)
            picks.append(_pack(r, "INTRADAY SELL", sc, round(min(93, 50 + sc * 0.40), 1), "MODERATE" if abs(r["pChange"]) < 4.5 else "ELEVATED", f"Distribution {r['open_drive']:+.2f}%, {r['range_pos']*100:.0f}% range", True))
        picks.sort(key=lambda x: x["score"], reverse=True)
    elif mode_l == "swing":
        for _, r in df.sort_values("swing_score", ascending=False).head(top_n).iterrows():
            sc = round(max(18, min(98.5, float(r["swing_score"]))), 1)
            picks.append(_pack(r, "SWING BUY", sc, round(min(94, 54 + sc * 0.39), 1), "LOW-MOD" if r["dist_52h"] > -12 else "MODERATE", f"{abs(r['dist_52h']):.1f}% off 52W high; 30D {r['perChange30d']:+.1f}%", False))
    else:
        for _, r in df.sort_values("lt_score", ascending=False).head(top_n).iterrows():
            sc = round(max(20, min(98.5, float(r["lt_score"]))), 1)
            picks.append(_pack(r, "COMPOUNDER BUY", sc, round(min(95, 56 + sc * 0.36), 1), "LOW" if r["liq_score"] > 0.65 else "MODERATE", f"1Y {r['perChange365d']:+.1f}%, {abs(r['dist_52h']):.1f}% off 52W high", False))

    if deep_ml and picks:
        ret_map: dict[str, pd.Series] = {}

        def _ref(p):
            try:
                hist, _, _ = mkt.get_historical_ohlcv(p["symbol"], "6m")
                if len(hist) >= 65:
                    res = _cached_ml(p["symbol"], add_leak_free_indicators(hist), p["ltp"], horizon=5)
                    p["score"] = round(min(99, max(5, p["score"] * 0.72 + (50 + res["predicted_return_pct"] * 12) * 0.28)), 1)
                    p["rationale"] += f" | 4-Model ML: {res['predicted_return_pct']:+.2f}%, H={res['hurst_60']}."
                    ret_map[p["symbol"]] = hist["Close"].pct_change().dropna().tail(60)
            except Exception:
                pass
            return p

        with ThreadPoolExecutor(max_workers=6) as ex:
            picks = list(ex.map(_ref, picks[:min(top_n, 15)])) + picks[min(top_n, 15):]
        picks.sort(key=lambda x: x["score"], reverse=True)
        if len(ret_map) >= 2:
            hw = HierarchicalRiskParity.allocate(pd.DataFrame(ret_map).fillna(0.0))
            for p in picks:
                if p["symbol"] in hw:
                    p["hrp_weight_pct"] = round(hw[p["symbol"]] * 100.0, 2)

    final = picks[:top_n]
    return {
        "mode": mode_l.upper(), "universe": index_name, "source": src,
        "cpp_engine": cpp_lbl, "cpp_compute_ms": round(cpp_ms, 3),
        "scanned_count": len(df), "deep_ml_applied": deep_ml,
        "desk_summary": {
            "market_regime": regime, "advances": adv, "declines": dec, "breadth_pct": breadth_pct,
            "avg_score": round(float(np.mean([p["score"] for p in final])), 1) if final else 0.0,
            "avg_confidence": round(float(np.mean([p["confidence"] for p in final])), 1) if final else 0.0,
            "avg_rr": round(float(np.mean([p["rr_ratio"] for p in final])), 2) if final else 0.0,
            "top_pick": final[0]["symbol"] if final else "--", "top_score": final[0]["score"] if final else 0.0,
        },
        "picks": final, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ------------------------------------------------------------------
# TAB 11 (11. F&O): DEDICATED ALL 218 F&O DESK + KALMAN PAIRS
# ------------------------------------------------------------------
@app.get("/api/fno/universe")
def api_fno_universe(refresh: bool = Query(False)):
    if refresh:
        fno_univ.sync(force_refresh=True)
    return {
        "count": len(fno_univ.universe), "source": fno_univ.source,
        "symbols": fno_univ.get_symbols(), "upcoming_dec30_2026": FNO_UPCOMING_DEC30_2026,
        "stat_arb_pairs": [{"leg_y": y, "leg_x": x, "sector": s} for y, x, s in FNO_STAT_ARB_PAIRS],
    }


@app.get("/api/fno/scan")
def api_fno_scan(mode: str = Query("intraday"), capital: float = Query(1_000_000.0, ge=50_000.0), refresh_lots: bool = Query(False)):
    t0 = time.perf_counter()
    if refresh_lots:
        fno_univ.sync(force_refresh=True)

    all_syms = fno_univ.get_symbols()
    fno_set = set(all_syms)
    mode_l = mode.lower()
    snap, src = mkt.get_universe_snapshot("NSE F&O 218")
    live_map: dict[str, dict[str, Any]] = {}
    if snap is not None and not snap.empty:
        for _, r in snap.iterrows():
            s = str(r["symbol"]).strip().upper()
            if s in fno_set:
                live_map[s] = r.to_dict()

    live_syms = [s for s in all_syms if s in live_map]
    standby_syms = [s for s in all_syms if s not in live_map]
    rows: list[dict[str, Any]] = []
    cpp_lbl, cpp_ms, adv, dec = "Standby", 0.0, 0, 0

    if live_syms:
        ldf = pd.DataFrame([live_map[s] for s in live_syms])
        cpp_mat, cpp_lbl, cpp_ms = cpp_bridge.run_batch_snapshot_alpha_fast(
            ldf["ltp"].to_numpy(float), ldf["open"].to_numpy(float), ldf["high"].to_numpy(float), ldf["low"].to_numpy(float),
            ldf["pChange"].to_numpy(float), ldf["value_cr"].to_numpy(float), ldf["yearHigh"].to_numpy(float),
            ldf["perChange30d"].to_numpy(float), ldf["perChange365d"].to_numpy(float), float(capital),
        )
        adv, dec = int((ldf["pChange"] > 0).sum()), int((ldf["pChange"] < 0).sum())
        for i, sym in enumerate(live_syms):
            r = live_map[sym]
            ltp, hi, lo, pc = round(float(r["ltp"]), 2), float(r.get("high", r["ltp"])), float(r.get("low", r["ltp"])), round(float(r.get("pChange", 0)), 2)
            rng_pct = round(((hi - lo) / max(ltp, 1e-6)) * 100.0, 2)
            buy_s, sell_s, sw_s, lt_s, cs_z, vol_a, imp_bps, _ = cpp_mat[i]
            if mode_l == "intraday":
                is_sell = pc < 0 and sell_s > buy_s
                sc = round(max(10, min(99, float(sell_s if is_sell else buy_s) + 20)), 1)
                sig = "SELL" if is_sell else ("BUY" if pc > 0 else "NEUTRAL")
            elif mode_l == "swing":
                is_sell, sc = False, round(max(10, min(99, float(sw_s))), 1)
                sig = "SWING BUY" if sc >= 58 else "WATCH"
            else:
                is_sell, sc = False, round(max(10, min(99, float(lt_s))), 1)
                sig = "LONG BUY" if sc >= 58 else "HOLD"
            plan = build_trade_plan(ltp, rng_pct, is_sell, mode_l)
            rows.append({
                "symbol": sym, "lot_size": fno_univ.get_lot_size(sym), "status": "LIVE", "signal": sig,
                "side": "SELL" if is_sell else ("BUY" if "BUY" in sig else "NEUTRAL"),
                "ltp": ltp, "pchange": pc, "score": sc, **plan,
                "stat_arb_z": round(float(cs_z), 2), "est_vol_pct": round(float(vol_a * 100.0), 1),
                "impact_bps": round(float(imp_bps), 1), "value_cr": round(float(r.get("value_cr", 0)), 1),
            })
        rows.sort(key=lambda x: x["score"], reverse=True)

    for sym in standby_syms:
        rows.append({
            "symbol": sym, "lot_size": fno_univ.get_lot_size(sym), "status": "STANDBY", "signal": "STANDBY", "side": "NEUTRAL",
            "ltp": None, "pchange": 0.0, "score": 0.0, "entry": None, "target_1": None, "stop_loss": None,
            "rr_ratio": 0.0, "stat_arb_z": 0.0, "est_vol_pct": 0.0, "impact_bps": 0.0, "value_cr": 0.0,
        })

    bp = round(adv / max(adv + dec, 1) * 100.0, 1)
    return {
        "mode": mode_l.upper(), "total_fno": len(rows), "live_count": len(live_syms), "standby_count": len(standby_syms),
        "source": src, "cpp_enabled": cpp_bridge.CPP_ENABLED, "cpp_engine": cpp_lbl, "cpp_compute_ms": round(cpp_ms, 3),
        "summary": {
            "market_regime": "RISK-ON EXPANSION" if bp >= 62 else ("DEFENSIVE / DISTRIBUTION" if bp <= 38 else "SELECTIVE ROTATION"),
            "advances": adv, "declines": dec, "breadth_pct": bp,
            "top_symbol": rows[0]["symbol"] if rows and rows[0]["status"] == "LIVE" else "--",
            "top_score": rows[0]["score"] if rows and rows[0]["status"] == "LIVE" else 0.0,
        },
        "stocks": rows, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@app.get("/api/quant/pairs")
def api_quant_pairs(max_pairs: int = Query(12, ge=1, le=20)):
    t0 = time.perf_counter()

    def _eval(item):
        sy, sx, sec = item
        dy, _, _ = mkt.get_historical_ohlcv(sy, "6m")
        dx, _, _ = mkt.get_historical_ohlcv(sx, "6m")
        if len(dy) < 40 or len(dx) < 40:
            return None
        j = pd.concat([dy["Close"].rename("y"), dx["Close"].rename("x")], axis=1).dropna()
        if len(j) < 40:
            return None
        r = cpp_bridge.run_kalman_pair_fast(j["y"].to_numpy(), j["x"].to_numpy())
        z = r["z_score"]
        sig = f"LONG {sy} / SHORT {sx}" if z <= -1.8 else (f"SHORT {sy} / LONG {sx}" if z >= 1.8 else "NEUTRAL")
        return {"pair": f"{sy}/{sx}", "sector": sec, "bars": len(j), "signal": sig, **r}

    out = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(_eval, FNO_STAT_ARB_PAIRS[:max_pairs]):
            if r:
                out.append(r)
    out.sort(key=lambda x: abs(x["z_score"]), reverse=True)
    return {"count": len(out), "pairs": out, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


@app.get("/api/quant/derivatives/{ticker}")
def api_quant_derivatives(ticker: str, strike: float | None = None, dte_days: int = 15, vol_pct: float = 22.0, is_call: bool = True, mc_paths: int = 4000):
    sym = clean_symbol(ticker)
    q = mkt.get_equity_quote(sym, False)
    spot = float(q["ltp"]) if q and q.get("ltp") else 1000.0
    k = float(strike) if strike and strike > 0 else spot
    return {"symbol": sym, "spot": spot, "strike": k, "dte_days": dte_days, "type": "CALL" if is_call else "PUT",
            **cpp_bridge.run_derivatives_heston_fast(spot, k, dte_days / 365.0, 0.068, vol_pct / 100.0, is_call, mc_paths=mc_paths)}


@app.get("/api/quant/execution")
def api_quant_execution(qty: int = Query(1000, ge=1), price: float = Query(1500.0, gt=0.0), adv_shares: float = Query(2_000_000.0, gt=0.0), daily_vol_pct: float = Query(1.6, gt=0.0), slices: int = Query(8, ge=2, le=30), mode: str = Query("intraday")):
    ac = cpp_bridge.run_almgren_chriss_fast(qty, price, adv_shares, daily_vol_pct / 100.0, n_slices=slices)
    costs = IndianCostCalculator.estimate_round_trip(price, price * 1.01, qty, mode=mode, impact_bps=ac["impact_bps"])
    return {"mode": mode.upper(), "qty": qty, "price": price, "notional_inr": round(qty * price, 2), "almgren_chriss": ac, "statutory_costs": costs}


# ------------------------------------------------------------------
# TAB 3 (ADV): IC ADVISORY MEMO
# ------------------------------------------------------------------
@app.get("/api/advisory/{ticker}")
def api_advisory(ticker: str):
    t0 = time.perf_counter()
    sym = clean_symbol(ticker)
    with ThreadPoolExecutor(max_workers=3) as ex:
        fq = ex.submit(mkt.get_equity_quote, sym, False)
        fd = ex.submit(mkt.get_historical_ohlcv, sym, "1y")
        ff = ex.submit(mkt.get_fundamentals, sym)
        q = fq.result()
        df_raw, _, _ = fd.result()
        fund = ff.result()

    if df_raw.empty and not q:
        return JSONResponse({"error": f"No live or historical data for {sym}"}, status_code=503)

    spot = q["ltp"] if (q and q.get("ltp")) else float(df_raw["Close"].iloc[-1])
    ml = _cached_ml(sym, add_leak_free_indicators(df_raw), spot, horizon=10) if not df_raw.empty else {}
    pred_ret = float(ml.get("predicted_return_pct", 0.0))
    health = float(fund.get("overall_health_score", 60.0))
    comp = round(max(15.0, min(96.0, 0.50 * health + 0.50 * (50.0 + pred_ret * 14.0))), 1)
    stance = "BUY / ACCUMULATE" if comp >= 66 else ("UNDERWEIGHT / TRIM" if comp <= 44 else "HOLD / NEUTRAL")
    vol_a = float(ml.get("garch_ann_vol_pct", 24.0)) / 100.0

    bull_t = round(spot * (1.0 + max(0.14, vol_a * 0.95)), 2)
    base_t = round(spot * (1.0 + max(0.04, min(0.18, 0.08 + pred_ret * 0.015))), 2)
    bear_t = round(spot * (1.0 - max(0.08, vol_a * 0.55)), 2)

    thesis = [
        f"4-Model Purged Walk-Forward Ensemble projects {pred_ret:+.2f}% near-term drift (OOS Dir Acc: {ml.get('xai', {}).get('metrics', {}).get('dir_acc', 54)}%)",
        f"Fundamental Health Score {health}/100 with {ml.get('fractal_regime', 'NEUTRAL')} Hurst({ml.get('hurst_60', 0.5)}) microstructure.",
        f"GARCH(1,1) conditional volatility at {vol_a*100:.1f}% annualized; Half-Kelly cap {ml.get('kelly', {}).get('optimal_size_pct', 3.0)}%.",
    ]
    md = f"# QuantShelby IC Tear Sheet — {fund['company_name']} ({sym}:NSE)\n\n**Stance:** {stance} ({comp}/100) | **Spot:** ₹{spot:,.2f}\n\n- **Bull (12M):** ₹{bull_t:,.2f}\n- **Base (12M):** ₹{base_t:,.2f}\n- **Bear (12M):** ₹{bear_t:,.2f}\n"
    return {
        "symbol": sym, "company_name": fund["company_name"], "industry": q.get("industry", "NSE Equity") if q else "NSE Equity",
        "spot": spot, "stance": stance, "composite_score": comp, "about": fund["about"],
        "generated_at": datetime.now(IST).strftime("%d %b %Y %H:%M IST"),
        "scenarios": {
            "bull": {"target": bull_t, "upside_pct": round((bull_t / spot - 1) * 100, 1), "driver": "Earnings beat & trend expansion"},
            "base": {"target": base_t, "upside_pct": round((base_t / spot - 1) * 100, 1), "driver": "Steady compounding along trend"},
            "bear": {"target": bear_t, "upside_pct": round((bear_t / spot - 1) * 100, 1), "driver": "GARCH vol shock / multiple compression"},
        },
        "thesis": thesis, "catalysts": fund.get("pros")[:4] or ["Institutional F&O liquidity"],
        "risks": fund.get("cons")[:4] or ["Volatility regime shift & macro drawdown"],
        "exports": {"markdown": md}, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ------------------------------------------------------------------
# TAB 5 (MC): C++17 STUDENT-T MONTE CARLO
# ------------------------------------------------------------------
@app.get("/api/montecarlo/{ticker}")
def api_montecarlo(ticker: str, n_sims: int = Query(15000, ge=1000, le=50000), horizon: int = Query(20, ge=5, le=90), tp_pct: float = Query(6.0, ge=1.0, le=40.0), sl_pct: float = Query(3.5, ge=0.5, le=30.0)):
    t0 = time.perf_counter()
    sym = clean_symbol(ticker)
    df_raw, _, _ = mkt.get_historical_ohlcv(sym, "1y")
    q = mkt.get_equity_quote(sym, False)
    if df_raw.empty and not q:
        return JSONResponse({"error": f"No data for {sym}"}, status_code=503)

    spot = q["ltp"] if (q and q.get("ltp")) else float(df_raw["Close"].iloc[-1])
    rets = df_raw["Close"].pct_change().dropna() if len(df_raw) >= 20 else pd.Series([0.001, -0.001])
    vol = max(0.006, min(0.08, float(rets.tail(120).std()) if len(rets) >= 20 else 0.018))
    drift = float(rets.tail(120).mean()) if len(rets) >= 20 else 0.0003
    tp, sl = round(spot * (1 + tp_pct / 100), 2), round(spot * (1 - sl_pct / 100), 2)

    paths, summ, engine_lbl, sim_ms = cpp_bridge.run_mc_fast(spot, drift, vol, tp, sl, horizon, n_sims, 42)
    term = paths[-1]
    tret = (term - spot) / max(spot, 1e-9) * 100.0
    v95 = float(np.percentile(tret, 5))
    cv95 = float(tret[tret <= v95].mean()) if np.any(tret <= v95) else v95
    tp_p = round(float(summ.get("tp_first_pct", (paths >= tp).any(axis=0).mean() * 100)), 2)
    sl_p = round(float(summ.get("sl_first_pct", (paths <= sl).any(axis=0).mean() * 100)), 2)
    counts, edges = np.histogram(term, bins=28)

    return {
        "symbol": sym, "spot": spot, "tp": tp, "sl": sl, "horizon": horizon, "n_sims": n_sims,
        "engine": engine_lbl, "sim_ms": round(float(sim_ms), 2), "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "summary": {
            "tp_first_prob": tp_p, "sl_first_prob": sl_p, "neither_prob": round(max(0.0, 100.0 - tp_p - sl_p), 2),
            "median_intra_dd_pct": round(float(summ.get("med_intra_dd", -3.2)), 2),
            "var_95_pct": round(v95, 2), "cvar_95_pct": round(cv95, 2),
        },
        "fan": {
            "days": list(range(horizon + 1)),
            "p5": [round(float(x), 2) for x in np.percentile(paths, 5, axis=1)],
            "p25": [round(float(x), 2) for x in np.percentile(paths, 25, axis=1)],
            "p50": [round(float(x), 2) for x in np.percentile(paths, 50, axis=1)],
            "p75": [round(float(x), 2) for x in np.percentile(paths, 75, axis=1)],
            "p95": [round(float(x), 2) for x in np.percentile(paths, 95, axis=1)],
        },
        "terminal_hist": {"counts": [int(c) for c in counts], "bins": [round(float(0.5 * (edges[i] + edges[i + 1])), 1) for i in range(len(counts))]},
    }


# ------------------------------------------------------------------
# TAB 6 (BLK): SCREENER (FAST C++17 BULK FOR F&O + SECTOR PARALLEL)
# ------------------------------------------------------------------
@app.get("/api/screener")
def api_screener(sector: str = Query("NSE F&O 218")):
    t0 = time.perf_counter()
    sec_u = sector.strip().upper()
    syms = SECTOR_UNIVERSES.get(sec_u, LIQUID_LEADERS[:20])

    if sec_u in ("NSE F&O 218", "NSE F&O 210+", "F&O", "FNO", "SECURITIES IN F&O") or len(syms) > 30:
        snap, src = mkt.get_universe_snapshot("NSE F&O 218")
        if snap is None or snap.empty:
            return JSONResponse({"error": "Screener snapshot unavailable.", "detail": mkt.last_error}, status_code=503)
        cpp_mat, _, cpp_ms = cpp_bridge.run_batch_snapshot_alpha_fast(
            snap["ltp"].to_numpy(float), snap["open"].to_numpy(float), snap["high"].to_numpy(float), snap["low"].to_numpy(float),
            snap["pChange"].to_numpy(float), snap["value_cr"].to_numpy(float), snap["yearHigh"].to_numpy(float),
            snap["perChange30d"].to_numpy(float), snap["perChange365d"].to_numpy(float), 1_000_000.0,
        )
        res = []
        for i, (_, r) in enumerate(snap.iterrows()):
            ltp, hi, lo, op, pc = round(float(r["ltp"]), 2), float(r["high"]), float(r["low"]), float(r["open"]), round(float(r["pChange"]), 2)
            mid_v = (hi + lo + ltp) / 3.0
            vw_sp = round(((ltp - mid_v) / max(mid_v, 1e-6)) * 100.0, 2)
            rp = (ltp - lo) / max(hi - lo, 0.01) if (hi - lo) > 0.01 else 0.5
            rsi = round(max(12, min(88, 50 + pc * 5.2 + (rp - 0.5) * 18)), 1)
            reg = "BULLISH" if (pc >= 0 and ltp >= op) else "BEARISH"
            sc = round(max(10, min(98.5, float(cpp_mat[i, 0] if reg == "BULLISH" else cpp_mat[i, 1]) + 20)), 1)
            plan = build_trade_plan(ltp, max(0.8, (hi - lo) / max(ltp, 1e-6) * 100), reg == "BEARISH", "intraday")
            res.append({"symbol": str(r["symbol"]), "ltp": ltp, "pchange": pc, "rsi_14": rsi, "regime": reg, "vwap_spread_pct": vw_sp, "delivery_pct": None, "setup_score": sc, "risk_reward": plan["rr_ratio"]})
        res.sort(key=lambda x: x["setup_score"], reverse=True)
        return {"sector": sec_u, "workers": f"C++17 ({cpp_ms:.2f} ms)", "count": len(res), "results": res, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    def _one(s):
        q = mkt.get_equity_quote(s, False)
        df, _, _ = mkt.get_historical_ohlcv(s, "6m")
        if not q and df.empty:
            return None
        ltp = q["ltp"] if q else float(df["Close"].iloc[-1])
        vwap = (q.get("vwap") if q else None) or ltp
        vw_sp = round((ltp - vwap) / max(vwap, 1e-6) * 100.0, 2)
        pc = q.get("pchange", 0.0) if q else 0.0
        rsi, rr, reg = 50.0, 1.8, "BULLISH" if pc >= 0 else "BEARISH"
        if len(df) >= 30:
            ind = add_leak_free_indicators(df)
            rsi = round(float(ind["RSI"].iloc[-1]), 1)
            reg = "BULLISH" if ltp > float(ind["EMA_20"].iloc[-1]) else "BEARISH"
            atr = max(ltp * 0.008, float(ind["ATR_14"].iloc[-1]))
            rr = round((2.2 * atr) / max(1.2 * atr, 0.01), 2)
        sc = round(max(10, min(98, 50 + (16 if reg == "BULLISH" else 0) + (14 if 45 <= rsi <= 68 else 4) + max(-10, min(12, vw_sp * 4)))), 1)
        return {"symbol": s, "ltp": round(ltp, 2), "pchange": round(pc, 2), "rsi_14": rsi, "regime": reg, "vwap_spread_pct": vw_sp, "delivery_pct": q.get("delivery_pct") if q else None, "setup_score": sc, "risk_reward": rr}

    out = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(_one, syms[:25]):
            if r:
                out.append(r)
    out.sort(key=lambda x: x["setup_score"], reverse=True)
    return {"sector": sec_u, "workers": 8, "count": len(out), "results": out, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


# ------------------------------------------------------------------
# TAB 7 (NLP), TAB 8 (SCR), TAB 9 (RSK), TAB 10 (POR)
# ------------------------------------------------------------------
@app.get("/api/nlp/{ticker}")
def api_nlp(ticker: str):
    sym = clean_symbol(ticker)
    df, _, _ = mkt.get_historical_ohlcv(sym, "3m")
    vol = float(df["Close"].pct_change().dropna().std()) if len(df) >= 15 else 0.018
    return mkt.get_filings_and_news(sym, daily_vol=max(0.008, vol))


@app.get("/api/fundamentals/{ticker}")
def api_fundamentals(ticker: str):
    return mkt.get_fundamentals(clean_symbol(ticker))


@app.get("/api/risk/{ticker}")
def api_risk(ticker: str):
    t0 = time.perf_counter()
    sym = clean_symbol(ticker)
    with ThreadPoolExecutor(max_workers=3) as ex:
        fs = ex.submit(mkt.get_historical_ohlcv, sym, "2y")
        fb = ex.submit(mkt.get_historical_ohlcv, "NIFTY 50", "2y")
        ff = ex.submit(mkt.get_fundamentals, sym)
        df_s, _, _ = fs.result()
        df_b, _, _ = fb.result()
        fund = ff.result()

    if len(df_s) < 30:
        return JSONResponse({"error": f"Insufficient historical data for risk engine ({sym})"}, status_code=503)

    rets = df_s["Close"].pct_change().dropna()
    r_arr = rets.to_numpy(dtype=np.float64)
    dd_curve, rm, eng = cpp_bridge.run_risk_fast(r_arr)

    ann_ret = float(np.mean(r_arr) * 252.0)
    ann_vol = float(np.std(r_arr) * math.sqrt(252.0)) + 1e-9
    down_std = float(np.std(r_arr[r_arr < 0]) * math.sqrt(252.0)) if np.any(r_arr < 0) else ann_vol
    sharpe = round((ann_ret - 0.068) / ann_vol, 2)
    sortino = round((ann_ret - 0.068) / max(down_std, 1e-6), 2)
    calmar = round(ann_ret / max(abs(rm["max_dd_pct"]) / 100.0, 0.01), 2)

    beta, alpha_ann, r2, up_cap, dn_cap = 1.0, 0.0, 0.0, 100.0, 100.0
    if len(df_b) >= 30:
        jb = pd.concat([rets.rename("s"), df_b["Close"].pct_change().rename("b")], axis=1).dropna()
        if len(jb) >= 25:
            cov = float(np.cov(jb["s"], jb["b"])[0, 1])
            vb = float(np.var(jb["b"])) + 1e-12
            beta = round(cov / vb, 2)
            alpha_ann = round((float(jb["s"].mean()) - beta * float(jb["b"].mean())) * 252.0 * 100.0, 2)
            corr = float(jb["s"].corr(jb["b"]))
            r2 = round(corr * corr, 2) if not math.isnan(corr) else 0.0
            up_b, dn_b = jb[jb["b"] > 0], jb[jb["b"] < 0]
            if len(up_b) > 5:
                up_cap = round((up_b["s"].mean() / max(up_b["b"].mean(), 1e-6)) * 100.0, 1)
            if len(dn_b) > 5:
                dn_cap = round((dn_b["s"].mean() / min(dn_b["b"].mean(), -1e-6)) * 100.0, 1)

    z = -1.6449
    s_k, k_e = rm["skew"], rm["ex_kurt"]
    z_cf = z + (z**2 - 1) * s_k / 6.0 + (z**3 - 3 * z) * k_e / 24.0 - (2 * z**3 - 5 * z) * (s_k**2) / 36.0
    cf_var95 = round((float(np.mean(r_arr)) + z_cf * float(np.std(r_arr))) * 100.0, 2)

    return {
        "symbol": sym, "engine": eng, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "metrics": {
            "var_95_pct": round(rm["var95"] * 100.0, 2), "var_99_pct": round(rm["var99"] * 100.0, 2),
            "cvar_95_pct": round(rm["cvar95"] * 100.0, 2), "cf_var_95_pct": cf_var95,
            "max_drawdown_pct": round(rm["max_dd_pct"], 2), "ulcer_index": round(rm["ulcer_idx"], 2),
            "sharpe": sharpe, "sortino": sortino, "calmar": calmar,
            "beta_nifty50": beta, "alpha_ann_pct": alpha_ann, "r_squared": r2,
            "upside_capture_pct": up_cap, "downside_capture_pct": dn_cap,
        },
        "drawdown_curve": {"dates": [d.strftime("%Y-%m-%d") for d in rets.index], "values": [round(float(v), 2) for v in dd_curve]},
        "stress_tests": [
            {"scenario": "2008 GFC Equity Crash (-38% Beta-Scaled)", "shock_pct": round(-38.0 * max(0.5, beta), 1)},
            {"scenario": "2020 COVID Circuit Shock (-28% Beta-Scaled)", "shock_pct": round(-28.0 * max(0.5, beta), 1)},
            {"scenario": "RBI +150bps Rate Spike (-11% Beta-Scaled)", "shock_pct": round(-11.0 * max(0.5, beta), 1)},
            {"scenario": "3-Sigma Daily Tail Event (Cornish-Fisher)", "shock_pct": round(cf_var95 * 1.85, 1)},
        ],
        "dupont": {"reported_roe_pct": fund.get("ratios", {}).get("ROE"), "roce_pct": fund.get("ratios", {}).get("ROCE"), "pe": fund.get("ratios", {}).get("Stock P/E")},
    }


@app.get("/api/portfolio")
def api_portfolio(tickers: str = Query("RELIANCE,TCS,HDFCBANK,ICICIBANK,SUNPHARMA,LT"), capital: float = Query(1_000_000.0, ge=50_000.0), max_weight: float = Query(0.40, ge=0.15, le=1.0), n_trials: int = Query(25000, ge=2000, le=60000), tx_bps: float = Query(15.0, ge=0.0, le=100.0)):
    t0 = time.perf_counter()
    syms = list(dict.fromkeys(clean_symbol(s) for s in tickers.split(",") if s.strip()))[:12]
    if len(syms) < 2:
        return JSONResponse({"error": "Provide at least 2 NSE tickers"}, status_code=400)

    def _pull(s):
        df, _, _ = mkt.get_historical_ohlcv(s, "2y")
        return s, df["Close"] if not df.empty else None

    series_map = {}
    with ThreadPoolExecutor(max_workers=min(8, len(syms))) as ex:
        for s, ser in ex.map(_pull, syms):
            if ser is not None and len(ser) >= 60:
                series_map[s] = ser

    if len(series_map) < 2:
        return JSONResponse({"error": "Insufficient overlapping 2Y NSE data for portfolio optimization."}, status_code=503)

    px_df = pd.DataFrame(series_map).dropna()
    valid_syms = list(px_df.columns)
    ret_df = px_df.pct_change().dropna()
    mu = ret_df.mean().to_numpy(float) * 252.0
    cov = ret_df.cov().to_numpy(float) * 252.0

    _, _, _, w_sh, w_mv, eng_lbl, _ = cpp_bridge.run_markowitz_fast(mu, cov, n_portfolios=n_trials, rf_rate=0.068, max_weight_cap=max_weight)
    hrp_dict = HierarchicalRiskParity.allocate(ret_df)
    w_hrp = np.array([hrp_dict.get(s, 1.0 / len(valid_syms)) for s in valid_syms], dtype=float)
    w_eq = np.full(len(valid_syms), 1.0 / len(valid_syms), dtype=float)

    def _stats(w):
        er = float(w @ mu)
        ev = float(math.sqrt(max(1e-9, float(w @ cov @ w))))
        return {"expected_return_pct": round(er * 100.0, 2), "annual_vol_pct": round(ev * 100.0, 2), "sharpe": round((er - 0.068) / ev, 2)}

    strategies = {"Max Sharpe": _stats(w_sh), "HRP (Cluster)": _stats(w_hrp), "Min Variance": _stats(w_mv), "Equal Weight": _stats(w_eq)}
    curves = {
        nm: [round(float(v), 2) for v in (capital * np.cumprod(1.0 + (ret_df.to_numpy(float) @ w)))]
        for nm, w in (("Max Sharpe", w_sh), ("HRP (Cluster)", w_hrp), ("Min Variance", w_mv), ("Equal Weight", w_eq))
    }

    tickets, spent, tot_tx = [], 0.0, 0.0
    for i, s in enumerate(valid_syms):
        px = float(px_df[s].iloc[-1])
        alloc = capital * float(w_sh[i])
        shares = int(alloc // max(px, 1e-6))
        actual = round(shares * px, 2)
        tx = round(actual * (tx_bps / 10000.0), 2)
        spent += actual; tot_tx += tx
        tickets.append({"symbol": s, "weight_pct": round(float(w_sh[i]) * 100.0, 2), "hrp_pct": round(float(w_hrp[i]) * 100.0, 2), "ltp": round(px, 2), "shares": shares, "allocation_inr": actual, "est_tx_cost_inr": tx})

    corr_mat = [[round(float(v), 2) for v in row] for row in ret_df.corr().fillna(0.0).to_numpy()]
    return {
        "tickers": valid_syms, "engine": f"{eng_lbl} + HRP", "strategies": strategies,
        "backtest": {"dates": [d.strftime("%Y-%m-%d") for d in ret_df.index], "curves": curves},
        "correlation": {"symbols": valid_syms, "matrix": corr_mat},
        "order_tickets": tickets,
        "summary_cash": {"deployed_inr": round(spent, 2), "est_tx_cost_inr": round(tot_tx, 2), "residual_cash_inr": round(max(0.0, capital - spent - tot_tx), 2)},
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ------------------------------------------------------------------
# PERSISTED SQLITE OMS & KILL SWITCH API
# ------------------------------------------------------------------
@app.get("/api/oms/state")
def api_oms_state():
    return oms.get_state_snapshot()


@app.post("/api/oms/kill-switch")
def api_oms_kill_switch(active: bool = Query(...), reason: str = Query("Operator Triggered")):
    return oms.set_kill_switch(active=active, reason=reason)


@app.post("/api/oms/paper-order")
def api_oms_paper_order(symbol: str = Query(...), mode: str = Query("INTRADAY"), side: str = Query("BUY"), qty: int = Query(10, ge=1), price: float = Query(..., gt=0), stop_loss: float = Query(..., gt=0), target_price: float = Query(..., gt=0)):
    costs = IndianCostCalculator.estimate_round_trip(price, target_price, qty, mode=mode)
    return oms.submit_paper_order(symbol=symbol, mode=mode, side=side, qty=qty, price=price, stop_loss=stop_loss, target_price=target_price, tx_cost_inr=costs["total_cost_inr"], is_live_data=True)


def _find_free_port(preferred: int = 8000) -> int:
    import socket
    for p in range(preferred, preferred + 25):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return preferred


if __name__ == "__main__":
    import webbrowser
    import uvicorn
    cloud_port = os.getenv("PORT")
    if cloud_port:
        uvicorn.run(app, host="0.0.0.0", port=int(cloud_port), reload=False, log_level="info")
    else:
        port = _find_free_port(int(os.getenv("QUANTSHELBY_PORT", "8000")))
        url = f"http://127.0.0.1:{port}"
        print(f"\n>>> QuantShelby Institutional Terminal v4.0 running at {url} <<<\n")
        if not os.getenv("QUANTSHELBY_NO_BROWSER"):
            threading.Timer(1.4, lambda: webbrowser.open(url)).start()
        uvicorn.run(app, host="127.0.0.1", port=port, reload=False, log_level="info")
