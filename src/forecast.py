"""Recursive multi-day price forecasting and the Bullish / Bearish / Neutral signal."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.config import LOOKBACK
from src.features import MODEL_FEATURES, build_features
from src.pipeline import Artifacts

logger = logging.getLogger(__name__)


def forecast_prices(ohlcv: pd.DataFrame, model_name: str, art: Artifacts, horizon: int = 7) -> pd.DataFrame:
    """Forecast the next ``horizon`` business days recursively.

    Each step predicts a next-day log return, converts it to a price, appends a
    synthetic bar (O=H=L=C=forecast, Volume=20-day median) and recomputes all
    indicators before the next step. Errors compound with horizon, and the
    ``lower``/``upper`` band (±1σ of the last 60 daily returns, scaled by √k)
    is only a rough guide to that growing uncertainty.

    Returns:
        DataFrame indexed by date with ``forecast``, ``lower`` and ``upper``.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    model = art.models[model_name]
    hist = ohlcv[["Open", "High", "Low", "Close", "Volume"]].copy()
    sigma = float(np.log(hist["Close"]).diff().tail(60).std())
    dates = pd.bdate_range(hist.index[-1] + pd.Timedelta(days=1), periods=horizon)

    prices: list[float] = []
    for step, date in enumerate(dates, start=1):
        feats = build_features(hist).dropna(subset=MODEL_FEATURES)
        X_s = art.feature_scaler.transform(feats[MODEL_FEATURES].values)
        if model_name == "lstm":
            if len(X_s) < LOOKBACK:
                raise ValueError("Not enough history to build an LSTM window for forecasting.")
            pred_s = np.asarray(model(X_s[-LOOKBACK:][None, ...], training=False)).reshape(-1, 1)
            ret = float(art.target_scaler.inverse_transform(pred_s)[0, 0])
        else:
            ret = float(model.predict(X_s[-1:])[0])
        price = float(hist["Close"].iloc[-1] * np.exp(ret))
        prices.append(price)
        vol = float(hist["Volume"].tail(20).median())
        hist.loc[date] = [price, price, price, price, vol]

    k = np.arange(1, horizon + 1)
    fc = np.array(prices)
    out = pd.DataFrame({"forecast": fc, "lower": fc * np.exp(-sigma * np.sqrt(k)),
                        "upper": fc * np.exp(sigma * np.sqrt(k))}, index=dates)
    out.index.name = "Date"
    return out


def trend_signal(ohlcv: pd.DataFrame, forecast: pd.DataFrame, per_day_threshold: float = 0.0005) -> dict[str, Any]:
    """Combine predicted direction with the SMA(20)/SMA(50) crossover state.

    * direction score: +1 if the forecast end price is above the last close by more than
      ``per_day_threshold * horizon``, -1 if below by more than that, else 0
    * crossover score: +1 if SMA20 > SMA50 (golden-cross state), else -1
    * total >= 1 → Bullish, total <= -1 → Bearish, total == 0 (signals disagree) → Neutral
    """
    close = ohlcv["Close"]
    last = float(close.iloc[-1])
    horizon = len(forecast)
    change = float(forecast["forecast"].iloc[-1] / last - 1)
    thr = per_day_threshold * horizon
    direction = 1 if change > thr else -1 if change < -thr else 0
    sma20, sma50 = float(close.rolling(20).mean().iloc[-1]), float(close.rolling(50).mean().iloc[-1])
    crossover = 1 if sma20 > sma50 else -1
    total = direction + crossover
    label = "Bullish" if total >= 1 else "Bearish" if total <= -1 else "Neutral"
    return {
        "signal": label, "predicted_change_pct": change * 100, "last_close": last,
        "forecast_end": float(forecast["forecast"].iloc[-1]),
        "sma_20": sma20, "sma_50": sma50,
        "direction": {1: "Up", -1: "Down", 0: "Flat"}[direction],
        "crossover": "SMA20 above SMA50" if crossover > 0 else "SMA20 below SMA50",
        "score": total,
    }
