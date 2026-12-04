import numpy as np
import pandas as pd


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute institutional, 100% stationary technical & microstructure features
    with ZERO lookahead bias (no backward-fill).
    Preserves all legacy feature names while adding trend-strength (ADX),
    volatility-squeeze (BB Width, Parkinson Vol), volume-flow (MFI, VWAP, OBV),
    and multi-horizon momentum features for ML models.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.loc[:, ~data.columns.duplicated()]

    def _col(name: str) -> pd.Series:
        s = data[name]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        return pd.to_numeric(s, errors="coerce")

    open_p = _col("Open")
    high = _col("High")
    low = _col("Low")
    close = _col("Close")
    volume = _col("Volume").fillna(0.0).clip(lower=0.0)
    eps = 1e-8

    # ------------------------------------------------------------------
    # 1. TREND & MOVING AVERAGE STRUCTURE (STATIONARY RATIOS)
    # ------------------------------------------------------------------
    sma10 = close.rolling(10, min_periods=1).mean()
    sma20 = close.rolling(20, min_periods=1).mean()
    sma50 = close.rolling(50, min_periods=1).mean()
    sma200 = close.rolling(200, min_periods=1).mean()

    data["SMA_10_Ratio"] = (close / (sma10 + eps)) - 1.0
    data["SMA_50_Ratio"] = (close / (sma50 + eps)) - 1.0
    data["SMA_200_Ratio"] = (close / (sma200 + eps)) - 1.0

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    data["EMA_20_50_Spread"] = (ema20 / (ema50 + eps)) - 1.0
    data["EMA_50_200_Spread"] = (ema50 / (ema200 + eps)) - 1.0

    # ------------------------------------------------------------------
    # 2. MOMENTUM & OSCILLATORS (WILDER RSI, MACD, STOCHASTIC, ADX)
    # ------------------------------------------------------------------
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    data["MACD_Norm"] = macd / (close + eps)
    data["MACD_Signal_Norm"] = macd_sig / (close + eps)
    data["MACD_Hist_Norm"] = (macd - macd_sig) / (close + eps)

    # Wilder-smoothed RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean()
    rs = gain / (loss + eps)
    data["RSI"] = 100.0 - (100.0 / (1.0 + rs))

    # Stochastic Oscillator (14, 3)
    low14 = low.rolling(14, min_periods=1).min()
    high14 = high.rolling(14, min_periods=1).max()
    stoch_k = ((close - low14) / ((high14 - low14) + eps)) * 100.0
    data["Stoch_K"] = stoch_k.clip(0.0, 100.0)
    data["Stoch_D"] = data["Stoch_K"].rolling(3, min_periods=1).mean()

    # ADX (14) — Trend Strength Regime Detector
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di = 100.0 * pd.Series(plus_dm, index=data.index).ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean() / (atr14 + eps)
    minus_di = 100.0 * pd.Series(minus_dm, index=data.index).ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean() / (atr14 + eps)
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + eps)).clip(0.0, 100.0)
    data["ADX_14"] = dx.ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean()

    # ------------------------------------------------------------------
    # 3. VOLATILITY, SQUEEZE & MEAN-REVERSION BANDS
    # ------------------------------------------------------------------
    std20 = close.rolling(20, min_periods=2).std().fillna(0.0)
    bb_upper = sma20 + (2.0 * std20)
    bb_lower = sma20 - (2.0 * std20)
    data["BB_PctB"] = ((close - bb_lower) / ((bb_upper - bb_lower) + eps)).clip(-1.0, 2.0)
    data["BB_Width"] = (bb_upper - bb_lower) / (sma20 + eps)
    data["ZScore_20"] = ((close - sma20) / (std20 + eps)).clip(-5.0, 5.0)

    returns = close.pct_change()
    data["Volatility"] = returns.rolling(14, min_periods=2).std()
    data["ATR_Pct"] = atr14 / (close + eps)

    # Parkinson Intraday Range Volatility (14D)
    hl_log_sq = (np.log((high + eps) / (low + eps))) ** 2
    data["Parkinson_Vol"] = np.sqrt((1.0 / (4.0 * np.log(2.0))) * hl_log_sq.rolling(14, min_periods=1).mean())

    # ------------------------------------------------------------------
    # 4. VOLUME, LIQUIDITY & INSTITUTIONAL FLOW (MFI, VWAP, OBV)
    # ------------------------------------------------------------------
    vol_ma20 = volume.rolling(20, min_periods=1).mean()
    data["Vol_Ratio"] = (volume / (vol_ma20 + eps)).clip(0.0, 20.0)

    typical_px = (high + low + close) / 3.0
    vwap_20 = (typical_px * volume).rolling(20, min_periods=1).sum() / (volume.rolling(20, min_periods=1).sum() + eps)
    data["VWAP_Ratio_20"] = (close / (vwap_20 + eps)) - 1.0

    # Money Flow Index (14) — Volume-Weighted RSI
    raw_mf = typical_px * volume
    tp_diff = typical_px.diff()
    pos_mf = pd.Series(np.where(tp_diff > 0, raw_mf, 0.0), index=data.index).rolling(14, min_periods=1).sum()
    neg_mf = pd.Series(np.where(tp_diff < 0, raw_mf, 0.0), index=data.index).rolling(14, min_periods=1).sum()
    mfi = 100.0 - (100.0 / (1.0 + (pos_mf / (neg_mf + eps))))
    data["MFI_14"] = mfi.clip(0.0, 100.0)

    # Stationary OBV Z-Score (20D)
    obv = (np.sign(close.diff().fillna(0.0)) * volume).cumsum()
    obv_mean = obv.rolling(20, min_periods=2).mean()
    obv_std = obv.rolling(20, min_periods=2).std()
    data["OBV_ZScore_20"] = ((obv - obv_mean) / (obv_std + eps)).clip(-5.0, 5.0)

    # ------------------------------------------------------------------
    # 5. MICROSTRUCTURE & MULTI-HORIZON RETURNS (ZERO LOOKAHEAD)
    # ------------------------------------------------------------------
    data["Gap_Pct"] = ((open_p - prev_close) / (prev_close + eps)).clip(-0.25, 0.25)
    data["Candle_Body_Pct"] = ((close - open_p) / ((high - low) + eps)).clip(-1.0, 1.0)

    data["Return_Lag1"] = returns.shift(1)
    data["Return_Lag2"] = returns.shift(2)
    data["Return_Lag5"] = returns.shift(5)
    data["Return_Lag10"] = returns.shift(10)
    data["Return_Lag21"] = returns.shift(21)

    data["Momentum_21"] = close.pct_change(21)
    data["Momentum_63"] = close.pct_change(63)

    # Strictly forward-only fill (NO .bfill() — eliminates lookahead leakage!)
    data = data.replace([np.inf, -np.inf], np.nan)
    return data.ffill().fillna(0.0)