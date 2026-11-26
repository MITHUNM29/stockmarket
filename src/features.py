"""Technical indicators, lag features and returns.

``build_features`` adds the classic indicators (SMA, EMA, RSI, MACD, Bollinger
Bands, lags, returns). ``MODEL_FEATURES`` lists the *scale-free* subset fed to
the models: raw price levels trend out of the training range (trees cannot
extrapolate), so models use ratios/oscillators instead of absolute prices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SMA_WINDOWS: tuple[int, ...] = (10, 20, 50)
EMA_SPANS: tuple[int, ...] = (12, 26)
LAG_DAYS: tuple[int, ...] = (1, 2, 3, 4, 5)

MODEL_FEATURES: list[str] = (
    ["log_return"]
    + [f"ret_lag_{k}" for k in LAG_DAYS]
    + ["rsi_14", "macd_norm", "macd_signal_norm", "macd_hist_norm", "bb_pct_b", "bb_bandwidth"]
    + [f"close_sma_{w}" for w in SMA_WINDOWS]
    + [f"close_ema_{s}" for s in EMA_SPANS]
    + ["sma_20_50_ratio", "volatility_10", "volatility_20", "hl_range", "oc_change", "volume_ratio"]
)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 - 100 / (1 + gain / loss)
    return rsi


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` extended with indicators, lag features and returns.

    Only past/current rows are used for every feature (no look-ahead).
    """
    out = df.copy()
    close = out["Close"]

    for w in SMA_WINDOWS:
        out[f"sma_{w}"] = close.rolling(w).mean()
        out[f"close_sma_{w}"] = close / out[f"sma_{w}"] - 1
    for s in EMA_SPANS:
        out[f"ema_{s}"] = close.ewm(span=s, adjust=False, min_periods=s).mean()
        out[f"close_ema_{s}"] = close / out[f"ema_{s}"] - 1
    out["sma_20_50_ratio"] = out["sma_20"] / out["sma_50"] - 1

    out["rsi_14"] = compute_rsi(close, 14)

    macd = out["ema_12"] - out["ema_26"]
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd"], out["macd_signal"], out["macd_hist"] = macd, signal, macd - signal
    out["macd_norm"] = macd / close
    out["macd_signal_norm"] = signal / close
    out["macd_hist_norm"] = out["macd_hist"] / close

    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    out["bb_mid"], out["bb_upper"], out["bb_lower"] = mid, mid + 2 * std, mid - 2 * std
    out["bb_pct_b"] = (close - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"])
    out["bb_bandwidth"] = (out["bb_upper"] - out["bb_lower"]) / mid

    out["daily_return"] = close.pct_change()
    out["log_return"] = np.log(close / close.shift(1))
    for k in LAG_DAYS:
        out[f"ret_lag_{k}"] = out["log_return"].shift(k)
        out[f"close_lag_{k}"] = close.shift(k)  # raw price lags (for EDA / reference)
    out["volatility_10"] = out["log_return"].rolling(10).std()
    out["volatility_20"] = out["log_return"].rolling(20).std()
    out["hl_range"] = (out["High"] - out["Low"]) / close
    out["oc_change"] = (close - out["Open"]) / out["Open"]
    out["volume_ratio"] = out["Volume"] / out["Volume"].rolling(20).mean().replace(0, np.nan)
    return out


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``target`` = next-day log return and ``next_close`` (the price we evaluate on)."""
    out = df.copy()
    out["next_close"] = out["Close"].shift(-1)
    out["target"] = np.log(out["next_close"] / out["Close"])
    return out
