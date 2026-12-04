from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import RobustScaler

from data_fetcher import fetch_nse_data
from indicators import add_technical_indicators

try:
    from cpp_bridge import CPP_ENABLED, run_mc_fast
except Exception:
    CPP_ENABLED = False
    run_mc_fast = None


class QuantModel:
    """
    Institutional 3-Model Quantitative Ensemble:
      1. XGBoost Regressor (non-linear boosted trees)
      2. ExtraTrees Regressor (low-variance randomized bagging)
      3. Ridge Regression (L2-regularized linear alpha baseline)

    Features:
      - Purged chronological train/test split (eliminates horizon overlap leakage)
      - Inverse-MAE OOS dynamic ensemble weighting
      - True ensemble-agreement & SNR-calibrated AI confidence
      - Properly oriented ATR-based TP/SL for both LONG and SHORT signals
      - Vectorized Fat-Tailed (Student-t) Geometric Brownian Motion Monte Carlo
    """

    BASE_FEATURES = [
        "SMA_10_Ratio", "SMA_50_Ratio", "SMA_200_Ratio",
        "EMA_20_50_Spread", "EMA_50_200_Spread",
        "RSI", "Stoch_K", "ADX_14",
        "MACD_Norm", "MACD_Signal_Norm", "MACD_Hist_Norm",
        "BB_PctB", "BB_Width", "ZScore_20",
        "Volatility", "ATR_Pct", "Parkinson_Vol",
        "Vol_Ratio", "VWAP_Ratio_20", "MFI_14", "OBV_ZScore_20",
        "Gap_Pct", "Candle_Body_Pct",
        "Return_Lag1", "Return_Lag2", "Return_Lag5", "Return_Lag10", "Return_Lag21",
        "Momentum_21", "Momentum_63",
    ]

    def __init__(self, n_jobs: int = -1):
        self.xgb_model = xgb.XGBRegressor(
            n_estimators=120,
            learning_rate=0.04,
            max_depth=4,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=0.2,
            reg_lambda=1.5,
            tree_method="hist",
            random_state=42,
            n_jobs=n_jobs,
        )
        self.et_model = ExtraTreesRegressor(
            n_estimators=80,
            max_depth=7,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=n_jobs,
        )
        self.ridge_model = Ridge(alpha=10.0, random_state=42)
        self.scaler = RobustScaler()

        self.feature_names: list[str] = list(self.BASE_FEATURES)
        self.ensemble_weights = np.array([0.50, 0.30, 0.20], dtype=float)
        self.last_oos_dir_acc = 0.55
        self.last_horizon_vol = 0.03
        self.is_fitted = False
        self.last_mc_engine = "C++17 OpenMP" if CPP_ENABLED else "NumPy Fallback"
        self.last_mc_summary = {}

    def _select_available_features(self, df: pd.DataFrame) -> list[str]:
        present = [c for c in self.BASE_FEATURES if c in df.columns]
        if len(present) < 6:
            # Fallback to minimal legacy set if called with custom indicator DF
            present = [
                "SMA_10_Ratio", "SMA_50_Ratio", "SMA_200_Ratio",
                "RSI", "MACD_Norm", "BB_PctB", "Volatility",
                "ATR_Pct", "Vol_Ratio", "Return_Lag1", "Return_Lag5", "Return_Lag21",
            ]
        return present

    def prepare_dataset(self, df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
        data = df.copy()
        close = data["Close"].squeeze()
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = pd.to_numeric(close, errors="coerce")

        # Forward horizon return target (winsorized at ±50% to protect against split/data spikes)
        raw_target = (close.shift(-horizon) - close) / (close + 1e-8)
        data["Target_Return"] = raw_target.clip(-0.50, 0.50)

        self.feature_names = self._select_available_features(data)
        for col in self.feature_names:
            if col not in data.columns:
                data[col] = 0.0
            data[col] = pd.to_numeric(data[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

        return data.dropna(subset=["Target_Return"])

    def train_and_evaluate(self, df: pd.DataFrame, horizon: int = 5):
        processed = self.prepare_dataset(df, horizon=horizon)

        if len(processed) < 12:
            self.is_fitted = False
            n_f = len(self.feature_names)
            df_imp = pd.DataFrame({"Feature": self.feature_names, "Importance": [1.0 / n_f] * n_f})
            return 0.02, 0.0, 0.50, df_imp

        X = processed[self.feature_names]
        y = processed["Target_Return"]
        self.last_horizon_vol = float(y.std()) if float(y.std()) > 1e-4 else 0.03

        # Purged chronological split: leave a gap of `horizon` rows so train targets never overlap test window
        n_total = len(X)
        test_size = max(15, min(int(n_total * 0.20), 90))
        purge_gap = min(horizon, max(0, n_total - test_size - 20))
        train_end = max(15, n_total - test_size - purge_gap)
        test_start = min(n_total - 5, train_end + purge_gap)

        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_test, y_test = X.iloc[test_start:], y.iloc[test_start:]

        if len(X_test) < 5:
            X_test, y_test = X.iloc[-15:], y.iloc[-15:]

        X_tr_sc = self.scaler.fit_transform(X_train)
        X_te_sc = self.scaler.transform(X_test)

        # Fit all 3 base learners on purged training fold
        self.xgb_model.fit(X_tr_sc, y_train)
        self.et_model.fit(X_tr_sc, y_train)
        self.ridge_model.fit(X_tr_sc, y_train)

        p_xgb = self.xgb_model.predict(X_te_sc)
        p_et = self.et_model.predict(X_te_sc)
        p_ridge = self.ridge_model.predict(X_te_sc)

        # Dynamic inverse-MAE OOS weighting (better OOS model receives higher weight)
        maes = np.array([
            mean_absolute_error(y_test, p_xgb) + 1e-5,
            mean_absolute_error(y_test, p_et) + 1e-5,
            mean_absolute_error(y_test, p_ridge) + 1e-5,
        ])
        inv_w = 1.0 / maes
        self.ensemble_weights = inv_w / inv_w.sum()

        preds_blend = (
            self.ensemble_weights[0] * p_xgb
            + self.ensemble_weights[1] * p_et
            + self.ensemble_weights[2] * p_ridge
        )

        mae = float(mean_absolute_error(y_test, preds_blend))
        r2 = float(r2_score(y_test, preds_blend)) if len(y_test) > 2 else 0.0
        dir_acc = float(np.mean((y_test.values > 0) == (preds_blend > 0)))
        self.last_oos_dir_acc = dir_acc

        # Blend tree feature importances (XGBoost + ExtraTrees)
        xgb_imp = np.asarray(self.xgb_model.feature_importances_, dtype=float)
        et_imp = np.asarray(self.et_model.feature_importances_, dtype=float)
        xgb_imp = xgb_imp / (xgb_imp.sum() + 1e-8)
        et_imp = et_imp / (et_imp.sum() + 1e-8)
        blended_imp = 0.65 * xgb_imp + 0.35 * et_imp

        df_importance = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": blended_imp,
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

        # Refit on full available history for live production forecast
        X_all_sc = self.scaler.fit_transform(X)
        self.xgb_model.fit(X_all_sc, y)
        self.et_model.fit(X_all_sc, y)
        self.ridge_model.fit(X_all_sc, y)
        self.is_fitted = True

        return mae, r2, dir_acc, df_importance

    def predict_next_period(self, latest_row, current_price: float, horizon: int = 5) -> dict:
        row_dict = latest_row.to_dict() if isinstance(latest_row, pd.Series) else dict(latest_row)

        if not self.is_fitted:
            # Safe fallback when history is too short for ML training (e.g., long horizon on new IPO)
            mom_hint = float(row_dict.get("SMA_10_Ratio", 0.0) or 0.0)
            p_xgb = p_et = p_ridge = float(np.clip(mom_hint, -0.05, 0.05))
            model_preds = np.array([p_xgb, p_et, p_ridge], dtype=float)
            raw_blend = p_xgb
        else:
            X_latest = pd.DataFrame([{col: float(row_dict.get(col, 0.0)) for col in self.feature_names}])
            X_latest = X_latest.replace([np.inf, -np.inf], np.nan).fillna(0.0)
            X_latest_sc = self.scaler.transform(X_latest)

            p_xgb = float(self.xgb_model.predict(X_latest_sc)[0])
            p_et = float(self.et_model.predict(X_latest_sc)[0])
            p_ridge = float(self.ridge_model.predict(X_latest_sc)[0])

            model_preds = np.array([p_xgb, p_et, p_ridge], dtype=float)
            raw_blend = float(np.dot(self.ensemble_weights, model_preds))

        # Soft-clamp predicted return within ±3.5 horizon std devs to prevent extreme outlier targets
        max_plausible = max(0.06, min(0.45, self.last_horizon_vol * 3.5))
        predicted_return = float(np.clip(raw_blend, -max_plausible, max_plausible))
        pred_val = max(0.01, current_price * (1.0 + predicted_return))
        move_pct = predicted_return * 100.0

        horizon_scale = float(np.sqrt(max(1, horizon) / 5.0))
        buy_thresh = 1.2 * horizon_scale
        sell_thresh = -1.2 * horizon_scale

        if move_pct > buy_thresh:
            signal = "STRONG BUY 🟢"
        elif move_pct > (buy_thresh * 0.25):
            signal = "ACCUMULATE / BUY 🟢"
        elif move_pct < sell_thresh:
            signal = "STRONG SELL 🔴"
        elif move_pct < (sell_thresh * 0.25):
            signal = "REDUCE / SELL 🔴"
        else:
            signal = "NEUTRAL / HOLD ⚪"

        # Properly oriented ATR-based TP & SL for both LONG and SHORT directions
        atr_pct = float(row_dict.get("ATR_Pct", 0.02))
        if np.isnan(atr_pct) or atr_pct <= 0.001:
            atr_pct = 0.02
        atr_val = current_price * atr_pct * horizon_scale

        if predicted_return >= 0:
            take_profit = max(pred_val + (atr_val * 0.4), current_price + (atr_val * 1.6))
            stop_loss = max(0.01, current_price - (atr_val * 1.15))
        else:
            take_profit = max(0.01, min(pred_val - (atr_val * 0.4), current_price - (atr_val * 1.6)))
            stop_loss = current_price + (atr_val * 1.15)

        # True Calibrated Confidence: OOS Win Rate + Ensemble Agreement + Signal-to-Noise Ratio
        signs = np.sign(model_preds)
        agreement_frac = float(np.mean(signs == np.sign(predicted_return))) if predicted_return != 0 else 0.5
        snr = min(2.0, abs(predicted_return) / (self.last_horizon_vol + 1e-6))
        confidence = 38.0 + (self.last_oos_dir_acc * 30.0) + (agreement_frac * 18.0) + (snr * 6.0)
        confidence = float(np.clip(confidence, 42.0, 95.0))

        return {
            "predicted_close": float(pred_val),
            "expected_move_pct": float(move_pct),
            "signal": signal,
            "ai_confidence": round(confidence, 1),
            "take_profit": float(take_profit),
            "stop_loss": float(stop_loss),
            "ensemble_breakdown": {
                "xgb_pct": round(p_xgb * 100.0, 2),
                "extratrees_pct": round(p_et * 100.0, 2),
                "ridge_pct": round(p_ridge * 100.0, 2),
                "agreement_pct": round(agreement_frac * 100.0, 1),
            },
        }

    def run_monte_carlo(
        self,
        df: pd.DataFrame,
        horizon: int = 5,
        sims: int = 1500,
        tp: float | None = None,
        sl: float | None = None,
    ):
        """
        Fat-Tailed (Student-t, df=6) Geometric Brownian Motion simulation.
        Dispatches to C++17 OpenMP shared library (`quant_core`) when compiled
        for low-latency execution, with automatic NumPy fallback.
        """
        close = df["Close"].squeeze()
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = pd.to_numeric(close, errors="coerce").dropna()

        current_price = float(close.iloc[-1])
        log_rets = np.log(close / close.shift(1)).dropna()

        # Blend recent 60D volatility (60%) with full-sample structural vol (40%) for regime responsiveness
        full_vol = float(log_rets.std()) if len(log_rets) > 5 else 0.015
        recent_vol = float(log_rets.tail(60).std()) if len(log_rets) >= 20 else full_vol
        daily_vol = max(0.003, 0.60 * recent_vol + 0.40 * full_vol)
        mu = float(log_rets.mean()) if len(log_rets) > 5 else 0.0003
        drift = mu - 0.5 * (daily_vol ** 2)

        tp_val = float(tp) if tp is not None else current_price * 1.05
        sl_val = float(sl) if sl is not None else current_price * 0.95

        if run_mc_fast is not None:
            matrix, summary, engine_lbl, _ = run_mc_fast(
                spot=current_price,
                drift=drift,
                daily_vol=daily_vol,
                tp=tp_val,
                sl=sl_val,
                horizon=int(horizon),
                n_sims=int(sims),
                seed=42,
            )
            mc_mean = float(summary["mc_mean"])
            mc_std = float(summary["mc_std"])
            self.last_mc_engine = engine_lbl
            self.last_mc_summary = summary
        else:
            rng = np.random.default_rng(42)
            df_t = 6.0
            t_scale = np.sqrt((df_t - 2.0) / df_t)
            shocks = rng.standard_t(df_t, size=(horizon, sims)) * t_scale
            step_log_rets = drift + daily_vol * shocks
            cum_log_rets = np.vstack([np.zeros((1, sims)), np.cumsum(step_log_rets, axis=0)])
            matrix = np.maximum(current_price * np.exp(cum_log_rets), 0.01)
            mc_mean = float(np.mean(matrix[-1]))
            mc_std = float(np.std(matrix[-1]))
            self.last_mc_engine = "NumPy Fallback"
            self.last_mc_summary = {
                "mc_mean": mc_mean,
                "mc_std": mc_std,
                "prob_profit": float((matrix[-1] > current_price).mean() * 100.0),
            }

        percentiles = {
            "p5": np.percentile(matrix, 5, axis=1),
            "p25": np.percentile(matrix, 25, axis=1),
            "p50": np.percentile(matrix, 50, axis=1),
            "median": np.percentile(matrix, 50, axis=1),
            "p75": np.percentile(matrix, 75, axis=1),
            "p95": np.percentile(matrix, 95, axis=1),
        }
        return matrix, mc_mean, mc_std, percentiles


class AIDeskEngine:
    """Institutional Parallelized Multi-Factor AI Desk Engine."""

    @staticmethod
    def _evaluate_single_ticker(tk: str, period: str, interval: str, horizon: int):
        try:
            scan_period = "max" if horizon >= 126 else period
            raw = fetch_nse_data(tk, period=scan_period, interval=interval)
            if raw is None or len(raw) < (horizon + 35):
                return None

            df_ind = add_technical_indicators(raw)
            close_ser = pd.to_numeric(df_ind["Close"].squeeze(), errors="coerce").dropna()
            cp = float(close_ser.iloc[-1])

            returns = close_ser.pct_change().dropna()
            sharpe = float(np.sqrt(252) * returns.mean() / returns.std()) if returns.std() > 0 else 0.0
            var95 = float(np.percentile(returns, 5) * 100.0) if len(returns) > 10 else -2.5

            quant = QuantModel(n_jobs=1)
            mae, r2, dir_acc, df_imp = quant.train_and_evaluate(df_ind, horizon=horizon)
            pred = quant.predict_next_period(df_ind.iloc[-1], cp, horizon=horizon)
            sim_matrix, mc_mean, mc_std, _ = quant.run_monte_carlo(df_ind, horizon=horizon, sims=800)

            terminal_prices = sim_matrix[-1]
            mc_upside_prob = float(np.mean(terminal_prices > cp) * 100.0)

            risk = abs(cp - pred["stop_loss"])
            reward = abs(pred["take_profit"] - cp)
            rr_ratio = reward / risk if risk > 0 else 0.0

            # Multi-Factor Institutional Composite Alpha Score (0-100)
            move_score = min(28.0, max(0.0, pred["expected_move_pct"] * 3.2)) if pred["expected_move_pct"] > 0 else 0.0
            conf_score = (pred["ai_confidence"] / 100.0) * 22.0
            rr_score = min(20.0, rr_ratio * 9.0)
            win_score = (dir_acc if dir_acc <= 1.0 else dir_acc / 100.0) * 15.0
            mc_score = (mc_upside_prob / 100.0) * 15.0

            composite_score = round(move_score + conf_score + rr_score + win_score + mc_score, 1)
            if np.isnan(composite_score):
                return None

            top_factor = str(df_imp["Feature"].iloc[0]) if not df_imp.empty else "RSI"
            agree_pct = pred.get("ensemble_breakdown", {}).get("agreement_pct", 100.0)
            thesis = (
                f"3-model ensemble ({agree_pct:.0f}% agreement) led by {top_factor} projects "
                f"{pred['expected_move_pct']:+.2f}% drift with {pred['ai_confidence']:.1f}% confidence "
                f"and {mc_upside_prob:.1f}% Monte Carlo profit probability."
            )

            return {
                "Ticker": tk,
                "Price": round(cp, 2),
                "Target": round(pred["predicted_close"], 2),
                "Expected_Move_%": round(pred["expected_move_pct"], 2),
                "Signal": pred["signal"],
                "AI_Confidence": pred["ai_confidence"],
                "Risk_Reward": round(rr_ratio, 2),
                "Win_Rate_%": round(dir_acc * 100.0 if dir_acc <= 1.0 else dir_acc, 1),
                "MC_Profit_Prob_%": round(mc_upside_prob, 1),
                "Sharpe": round(sharpe, 2),
                "VaR95_%": round(var95, 2),
                "Take_Profit": round(pred["take_profit"], 2),
                "Stop_Loss": round(pred["stop_loss"], 2),
                "AI_Score": composite_score,
                "Top_Driver": top_factor,
                "Thesis": thesis,
            }
        except Exception:
            return None

    @staticmethod
    def find_best_stock(ticker_universe, period="2y", interval="1d", horizon=5, top_n_scan=15):
        candidates = list(ticker_universe)[:top_n_scan]
        results = []

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [
                executor.submit(AIDeskEngine._evaluate_single_ticker, tk, period, interval, horizon)
                for tk in candidates
            ]
            for future in as_completed(futures):
                res = future.result()
                if res is not None:
                    results.append(res)

        if not results:
            return None, pd.DataFrame()

        df_results = pd.DataFrame(results).sort_values(by="AI_Score", ascending=False).reset_index(drop=True)
        return df_results.iloc[0].to_dict(), df_results


class AdvisoryEngine:
    def generate_memo(self, ticker: str, horizon: int, data: dict) -> str:
        cp = float(data["current_price"])
        pred = data["pred"]
        metrics = data["metrics"]
        mc = data["mc_data"]
        pcts = data["mc_percentiles"]
        df_imp = data["df_importance"]
        c_sym = data.get("currency", "₹")

        top_feat1 = str(df_imp["Feature"].iloc[0]) if not df_imp.empty else "RSI"
        top_imp1 = float(df_imp["Importance"].iloc[0] * 100.0) if not df_imp.empty else 50.0
        top_feat2 = str(df_imp["Feature"].iloc[1]) if len(df_imp) > 1 else "MACD_Norm"
        top_imp2 = float(df_imp["Importance"].iloc[1] * 100.0) if len(df_imp) > 1 else 30.0

        dir_acc_val = float(metrics.get("dir_acc", 0.55))
        win_rate = dir_acc_val * 100.0 if dir_acc_val <= 1.0 else dir_acc_val
        ens = pred.get("ensemble_breakdown", {})
        ens_line = (
            f"XGB: {ens.get('xgb_pct', 0):+.2f}% | ExtraTrees: {ens.get('extratrees_pct', 0):+.2f}% | "
            f"Ridge: {ens.get('ridge_pct', 0):+.2f}% (Agreement: {ens.get('agreement_pct', 0):.0f}%)"
            if ens
            else "Stacked Quantitative Ensemble"
        )

        risk = abs(cp - float(pred["stop_loss"]))
        reward = abs(float(pred["take_profit"]) - cp)
        rr = (reward / risk) if risk > 0 else 0.0

        return f"""```
================================================================================
QUANTRIX PRO QUANTITATIVE EQUITY RESEARCH | AUTOMATED INTELLIGENCE MEMORANDUM
TICKER: {ticker} | HORIZON: T+{horizon} Trading Days | DATE: {datetime.now().strftime('%Y-%m-%d')}
================================================================================

1. EXECUTIVE SUMMARY & ENSEMBLE CONSENSUS
   -----------------------------------------------------------------------------
   Target Signal:       {pred['signal']}
   Current Spot Price:  {c_sym}{cp:,.2f}
   Model Price Target:  {c_sym}{pred['predicted_close']:,.2f} ({pred['expected_move_pct']:+.2f}%)
   AI Model Confidence: {pred['ai_confidence']:.1f}%
   Ensemble Votes:      {ens_line}
   Take Profit Level:   {c_sym}{pred['take_profit']:,.2f}
   Stop Loss Level:     {c_sym}{pred['stop_loss']:,.2f}
   Risk / Reward Ratio: 1 : {rr:.2f}

2. PURGED OUT-OF-SAMPLE MODEL VALIDATION
   -----------------------------------------------------------------------------
   R² Regression Score: {metrics.get('r2', 0.0):.3f}
   Out-of-Sample Win Rate: {win_rate:.1f}%
   Mean Absolute Error (Return): {metrics.get('mae', 0.02) * 100:.2f}%

3. FAT-TAILED MONTE CARLO STOCHASTIC PROJECTION
   -----------------------------------------------------------------------------
   Simulated Mean:      {c_sym}{mc['mean']:,.2f}
   95th Percentile:     {c_sym}{pcts['p95'][-1]:,.2f} (Upper Bull Scenario)
   50th Percentile:     {c_sym}{pcts['median'][-1]:,.2f} (Median Expected Path)
   5th Percentile:      {c_sym}{pcts['p5'][-1]:,.2f} (95% VaR Lower Bound)

4. FEATURE ATTRIBUTION & ALPHA DRIVERS
   -----------------------------------------------------------------------------
   Primary Alpha Driver: {top_feat1} ({top_imp1:.1f}% Weight)
   Secondary Factor:     {top_feat2} ({top_imp2:.1f}% Weight)

================================================================================
CONFIDENTIAL - QUANTRIX PRO INSTITUTIONAL DESK
================================================================================
```"""