"""Cleaning, time-based splitting, scaling (no leakage) and sequence building."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.data_loader import OHLCV_COLUMNS

logger = logging.getLogger(__name__)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw OHLCV data.

    Steps: validate columns, coerce numerics, sort by date, drop duplicate
    dates, drop rows without a valid Close, forward-fill remaining gaps
    (forward only, so no future information is used) and zero-fill Volume.

    Raises:
        ValueError: if required columns are missing or no rows survive cleaning.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce").copy()
    out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.replace([np.inf, -np.inf], np.nan)

    n_before = len(out)
    out = out.dropna(subset=["Close"])
    out = out[out["Close"] > 0]
    n_missing = int(out.isna().sum().sum())
    out = out.ffill().dropna(subset=["Open", "High", "Low"])
    out["Volume"] = out["Volume"].fillna(0)
    if out.empty:
        raise ValueError("No valid rows remain after cleaning.")
    logger.info(
        "Cleaned data: %d -> %d rows, %d missing values forward-filled",
        n_before, len(out), n_missing,
    )
    return out


def time_split_index(n_rows: int, test_ratio: float = 0.2) -> int:
    """Return the first test position for a chronological split (no shuffling)."""
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")
    return int(n_rows * (1 - test_ratio))


def fit_scalers(
    X_train: pd.DataFrame | np.ndarray, y_train: pd.Series | np.ndarray
) -> tuple[MinMaxScaler, MinMaxScaler]:
    """Fit feature and target MinMax scalers on the TRAINING data only."""
    feature_scaler = MinMaxScaler().fit(np.asarray(X_train))
    target_scaler = MinMaxScaler().fit(np.asarray(y_train).reshape(-1, 1))
    return feature_scaler, target_scaler


def make_sequences(X_scaled: np.ndarray, end_positions: np.ndarray, lookback: int) -> np.ndarray:
    """Build LSTM windows of shape (n, lookback, n_features).

    Window ``k`` covers rows ``end_positions[k]-lookback+1 .. end_positions[k]``
    (inclusive) and therefore only contains information available at the end
    position.

    Raises:
        ValueError: if a window would start before row 0.
    """
    end_positions = np.asarray(end_positions)
    if len(end_positions) and end_positions.min() < lookback - 1:
        raise ValueError("Not enough history for the requested lookback window.")
    return np.stack([X_scaled[p - lookback + 1 : p + 1] for p in end_positions]) if len(
        end_positions
    ) else np.empty((0, lookback, X_scaled.shape[1]))
