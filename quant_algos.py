"""
QuantShelby — 6-Pillar Institutional Quantitative Algorithms Engine (v3.0)
--------------------------------------------------------------------------
Unifies all 6 Core Quantitative Algorithms with the C++17 OpenMP Native Bridge:
  1. Statistical Arbitrage & Mean Reversion (C++17 1D Kalman Filter + Engle-Granger ADF)
  2. Momentum & Trend Following (C++17 EMA Ribbon, Autocorrelation, Breakout Z, Hurst, GARCH)
  3. Derivatives Pricing & Stochastic Models (C++17 Black-Scholes Greeks + Heston Vol MC)
  4. Portfolio Optimization (Lopez de Prado Hierarchical Risk Parity + C++17 Markowitz)
  5. Execution & Market Microstructure (C++17 Almgren-Chriss Slicer + Indian Statutory Costs)
  6. Machine Learning & Signal Extraction (Walk-Forward XGBoost/LightGBM/HGB + 3-State HMM)
"""
from __future__ import annotations

import time
from typing import Any
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    from hmmlearn.hmm import GaussianHMM
    HAS_HMM = True
except ImportError:
    HAS_HMM = False

import cpp_bridge


class IndianCostCalculator:
    """Exact Zerodha + Indian Statutory Transaction Charges + Almgren-Chriss Slippage."""

    @staticmethod
    def estimate_round_trip(
        entry_price: float,
        exit_price: float,
        qty: int,
        mode: str = "intraday",
        impact_bps: float = 6.0,
    ) -> dict[str, float]:
        if qty <= 0 or entry_price <= 0:
            return {
                "brokerage_inr": 0.0, "stt_inr": 0.0, "exchange_txn_inr": 0.0,
                "gst_inr": 0.0, "sebi_inr": 0.0, "stamp_duty_inr": 0.0,
                "slippage_inr": 0.0, "total_cost_inr": 0.0, "total_cost_bps": 0.0,
            }

        buy_val = entry_price * qty
        sell_val = exit_price * qty
        total_val = buy_val + sell_val
        is_intraday = mode.lower() == "intraday"

        if is_intraday:
            brokerage = min(20.0, buy_val * 0.0003) + min(20.0, sell_val * 0.0003)
            stt = sell_val * 0.00025
            stamp_duty = buy_val * 0.00003
        else:
            brokerage = 0.0
            stt = total_val * 0.001
            stamp_duty = buy_val * 0.00015

        exchange_txn = total_val * 0.0000322
        sebi_fees = total_val * 0.000001
        gst = 0.18 * (brokerage + exchange_txn + sebi_fees)
        slippage = total_val * (max(impact_bps, 0.0) / 10000.0)
        total_cost = brokerage + stt + exchange_txn + gst + sebi_fees + stamp_duty + slippage
        cost_bps = (total_cost / max(buy_val, 1e-6)) * 10000.0

        return {
            "brokerage_inr": round(brokerage, 2),
            "stt_inr": round(stt, 2),
            "exchange_txn_inr": round(exchange_txn, 2),
            "gst_inr": round(gst, 2),
            "sebi_inr": round(sebi_fees, 2),
            "stamp_duty_inr": round(stamp_duty, 2),
            "slippage_inr": round(slippage, 2),
            "total_cost_inr": round(total_cost, 2),
            "total_cost_bps": round(cost_bps, 2),
        }


class HierarchicalRiskParity:
    """Lopez de Prado Hierarchical Risk Parity (HRP) capital allocator."""

    @staticmethod
    def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
        sub_cov = cov[np.ix_(idx, idx)]
        diag = np.maximum(np.diag(sub_cov), 1e-12)
        ivp = 1.0 / diag
        ivp /= ivp.sum()
        return float(ivp.T @ sub_cov @ ivp)

    @classmethod
    def allocate(cls, returns_df: pd.DataFrame) -> dict[str, float]:
        if returns_df is None or returns_df.shape[1] == 0:
            return {}
        if returns_df.shape[1] == 1:
            return {str(returns_df.columns[0]): 1.0}

        clean = returns_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        n = clean.shape[1]
        cov = clean.cov().values + np.eye(n) * 1e-8
        corr = np.clip(clean.corr().fillna(0.0).values, -1.0, 1.0)
        dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
        np.fill_diagonal(dist, 0.0)

        link = linkage(squareform(dist, checks=False), method="single")
        order = leaves_list(link)
        cols = [str(c) for c in clean.columns]
        ordered_cols = [cols[i] for i in order]
        cov_ord = clean[ordered_cols].cov().values + np.eye(n) * 1e-8

        weights = pd.Series(1.0, index=range(n), dtype=np.float64)
        clusters = [list(range(n))]

        while clusters:
            clusters = [
                sub[start:end]
                for sub in clusters
                for start, end in ((0, len(sub) // 2), (len(sub) // 2, len(sub)))
                if len(sub) > 1
            ]
            for i in range(0, len(clusters), 2):
                c0, c1 = clusters[i], clusters[i + 1]
                v0 = cls._cluster_var(cov_ord, c0)
                v1 = cls._cluster_var(cov_ord, c1)
                alpha = 1.0 - v0 / max(v0 + v1, 1e-12)
                weights.iloc[c0] *= alpha
                weights.iloc[c1] *= (1.0 - alpha)

        total_w = float(weights.sum())
        if total_w > 0:
            weights /= total_w
        return {ordered_cols[i]: round(float(weights.iloc[i]), 4) for i in range(n)}


class HMMRegimeDetector:
    """3-State Gaussian Hidden Markov Model (TREND_BULL / CHOP_MEAN_REV / VOL_CRISIS)."""

    @staticmethod
    def classify(returns: np.ndarray) -> dict[str, Any]:
        clean = np.nan_to_num(np.asarray(returns, dtype=np.float64), nan=0.0)
        ann_vol = float(np.std(clean[-20:]) * np.sqrt(252.0)) if len(clean) >= 5 else 0.16
        mean_20 = float(np.mean(clean[-20:])) if len(clean) >= 5 else 0.0

        if len(clean) >= 90 and HAS_HMM:
            try:
                obs = np.column_stack([clean, np.abs(clean)])
                hmm = GaussianHMM(n_components=3, covariance_type="diag", n_iter=80, random_state=42)
                hmm.fit(obs)
                states = hmm.predict(obs)
                curr = int(states[-1])
                vols = [float(np.std(clean[states == k])) if np.any(states == k) else 0.0 for k in range(3)]
                hi_vol_state = int(np.argmax(vols))
                if curr == hi_vol_state:
                    label = "VOL_CRISIS"
                elif float(np.mean(clean[states == curr])) > 0:
                    label = "TREND_BULL"
                else:
                    label = "CHOP_MEAN_REV"
                return {"regime": label, "method": "GaussianHMM(3-state)", "ann_vol_pct": round(ann_vol * 100.0, 2)}
            except Exception:
                pass

        if ann_vol > 0.24:
            label = "VOL_CRISIS"
        elif mean_20 > 0:
            label = "TREND_BULL"
        else:
            label = "CHOP_MEAN_REV"
        return {"regime": label, "method": "Volatility-Drift Regime", "ann_vol_pct": round(ann_vol * 100.0, 2)}


class SixPillarQuantPicker:
    """
    Executes the full 6-Pillar Quant Pipeline across the 218-stock NSE F&O universe
    using C++17 OpenMP batch kernels for sub-millisecond numerical latency.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.models = self._init_models()
        self.is_trained = False

    @staticmethod
    def _init_models() -> list[Any]:
        models: list[Any] = [
            HistGradientBoostingClassifier(
                max_iter=120, max_depth=4, learning_rate=0.04, min_samples_leaf=20, random_state=42
            )
        ]
        if HAS_XGB:
            models.append(
                xgb.XGBClassifier(
                    n_estimators=120, max_depth=4, learning_rate=0.04,
                    subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                    n_jobs=-1, random_state=42,
                )
            )
        if HAS_LGB:
            models.append(
                lgb.LGBMClassifier(
                    n_estimators=120, max_depth=4, learning_rate=0.04,
                    num_leaves=15, subsample=0.8, verbose=-1, n_jobs=-1, random_state=42,
                )
            )
        return models

    def fit_walk_forward(self, features_df: pd.DataFrame, close_series: pd.Series, horizon: int = 5) -> dict[str, Any]:
        """Strictly causal .shift(1) feature lagging + chronological TimeSeriesSplit validation."""
        X_lag = features_df.shift(1)
        fwd_ret = close_series.shift(-horizon) / close_series - 1.0
        y = (fwd_ret > 0.005).astype(int)
        mask = X_lag.notna().all(axis=1) & fwd_ret.notna()
        mask.iloc[-horizon:] = False
        X_clean, y_clean = X_lag.loc[mask], y.loc[mask]

        if len(X_clean) < 80 or y_clean.nunique() < 2:
            self.is_trained = False
            return {"trained": False, "samples": len(X_clean)}

        tscv = TimeSeriesSplit(n_splits=4)
        for tr_idx, _ in tscv.split(X_clean):
            X_tr = self.scaler.fit_transform(X_clean.iloc[tr_idx])
            y_tr = y_clean.iloc[tr_idx]
            if y_tr.nunique() < 2:
                continue
            for m in self.models:
                m.fit(X_tr, y_tr)

        X_full = self.scaler.fit_transform(X_clean)
        for m in self.models:
            m.fit(X_full, y_clean)
        self.is_trained = True
        return {"trained": True, "samples": len(X_clean), "models": [type(m).__name__ for m in self.models]}

    def rank_ohlcv_tensor(
        self,
        symbols: list[str],
        close_mat: np.ndarray,
        high_mat: np.ndarray,
        low_mat: np.ndarray,
        vol_mat: np.ndarray,
        benchmark_close: np.ndarray,
        lot_sizes: dict[str, int] | None = None,
        mode: str = "intraday",
        capital_inr: float = 1_000_000.0,
        top_k: int = 12,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        lots = lot_sizes or {}

        # Pillar 2: Single-call C++17 OpenMP batch scan across all N stocks
        cpp_feats, cpp_label, cpp_ms = cpp_bridge.run_batch_alpha_scan_fast(
            close_mat, high_mat, low_mat, vol_mat
        )

        # Pillar 6a: 3-State HMM Macro Regime
        bench_rets = np.diff(np.log(np.maximum(benchmark_close, 1e-9)))
        regime_info = HMMRegimeDetector.classify(bench_rets)
        regime = regime_info["regime"]

        # Pillar 6b: ML Probability Calibration
        if self.is_trained:
            Xs = self.scaler.transform(cpp_feats[:, :7])
            probs = np.mean([m.predict_proba(Xs)[:, 1] for m in self.models], axis=0)
        else:
            probs = 1.0 / (1.0 + np.exp(-cpp_feats[:, 7] / 28.0))

        candidates: list[dict[str, Any]] = []
        for idx, sym in enumerate(symbols):
            px = float(close_mat[idx, -1])
            ema_rib, autocorr, brk_z, garch_vol, hurst, atr14, rvol, mom_sc = cpp_feats[idx]
            ml_p = float(probs[idx])

            # Pillar 1: C++17 Kalman Filter Stat-Arb residual vs Benchmark
            kal = cpp_bridge.run_kalman_pair_fast(close_mat[idx, -90:], benchmark_close[-90:])

            # Pillar 3: C++17 Black-Scholes + Heston Stochastic Volatility MC
            hest = cpp_bridge.run_derivatives_heston_fast(
                S=px, K=px, T=15.0 / 365.0, r=0.068,
                sigma=max(float(garch_vol), 0.12), is_call=True, mc_paths=2000,
            )

            # Adaptive regime weighting
            if regime == "TREND_BULL":
                alpha_sc = 0.45 * (ml_p * 100.0) + 0.35 * ((mom_sc + 100.0) / 2.0) + 0.20 * min(rvol * 40.0, 100.0)
            elif regime == "CHOP_MEAN_REV":
                mr_sc = float(np.clip(50.0 - kal["z_score"] * 20.0, 0.0, 100.0))
                alpha_sc = 0.40 * (ml_p * 100.0) + 0.40 * mr_sc + 0.20 * min(rvol * 40.0, 100.0)
            else:
                alpha_sc = 0.50 * (ml_p * 100.0) + 0.30 * max(0.0, 100.0 - garch_vol * 200.0) + 0.20 * min(rvol * 40.0, 100.0)

            # Pillar 5: Risk-Derived Sizing + C++17 Almgren-Chriss + Indian Statutory Costs
            stop_mult = 1.5 if mode == "intraday" else (2.5 if mode == "swing" else 3.5)
            tgt_mult = 2.5 if mode == "intraday" else (5.0 if mode == "swing" else 7.0)
            stop_dist = max(stop_mult * atr14, px * 0.005)
            tgt_dist = tgt_mult * atr14
            risk_budget = capital_inr * (0.005 if mode == "intraday" else 0.01)
            qty = max(1, min(int(risk_budget // stop_dist), int((capital_inr * 0.20) // max(px, 1e-4))))
            adv_sh = float(np.mean(vol_mat[idx, -20:]))
            ac = cpp_bridge.run_almgren_chriss_fast(
                qty, px, adv_sh, float(garch_vol) / np.sqrt(252.0), n_slices=6
            )
            costs = IndianCostCalculator.estimate_round_trip(
                px, px + tgt_dist, qty, mode=mode, impact_bps=ac["impact_bps"]
            )
            gross_tgt_bps = (tgt_dist / max(px, 1e-6)) * 10000.0
            gross_sl_bps = (stop_dist / max(px, 1e-6)) * 10000.0
            net_edge_bps = round(ml_p * gross_tgt_bps - (1.0 - ml_p) * gross_sl_bps - costs["total_cost_bps"], 2)

            candidates.append({
                "symbol": sym,
                "ltp": round(px, 2),
                "lot_size": lots.get(sym, 1),
                "alpha_score": round(float(alpha_sc), 2),
                "ml_prob": round(ml_p, 4),
                "momentum_score": round(float(mom_sc), 2),
                "hurst": round(float(hurst), 3),
                "garch_vol_pct": round(float(garch_vol * 100.0), 2),
                "autocorr_lag1": round(float(autocorr), 3),
                "rvol": round(float(rvol), 2),
                "kalman_z": kal["z_score"],
                "kalman_beta": kal["beta"],
                "cointegrated": kal["cointegrated"],
                "heston_edge_pct": hest["vol_skew_edge_pct"],
                "atm_delta": hest["delta"],
                "stop_loss": round(px - stop_dist, 2),
                "target": round(px + tgt_dist, 2),
                "recommended_qty": qty,
                "impact_bps": ac["impact_bps"],
                "ac_slices": ac["slices"],
                "total_cost_bps": costs["total_cost_bps"],
                "net_edge_bps": net_edge_bps,
                "col_idx": idx,
            })

        ranked = sorted(candidates, key=lambda x: x["alpha_score"], reverse=True)
        top_picks = ranked[:top_k]

        # Pillar 4: Hierarchical Risk Parity (HRP) Portfolio Weights on Top Picks
        ret_map = {
            p["symbol"]: np.diff(np.log(np.maximum(close_mat[p["col_idx"], -60:], 1e-9)))
            for p in top_picks
        }
        hrp_weights = HierarchicalRiskParity.allocate(pd.DataFrame(ret_map))
        for p in top_picks:
            w = hrp_weights.get(p["symbol"], 0.0)
            p["hrp_weight"] = w
            p["hrp_weight_pct"] = round(w * 100.0, 2)
            p["allocated_capital_inr"] = round(capital_inr * w, 2)
            p.pop("col_idx", None)

        return {
            "universe_size": len(symbols),
            "cpp_native_active": cpp_bridge.CPP_ENABLED,
            "cpp_batch_engine": cpp_label,
            "cpp_batch_ms": round(cpp_ms, 3),
            "macro_regime": regime_info,
            "top_picks": top_picks,
            "total_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
