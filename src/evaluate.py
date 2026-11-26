"""Regression metrics and model comparison helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE (%) and R² on price levels."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and the same length.")
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE (%)": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "R2": float(r2_score(y_true, y_pred)),
    }


def directional_accuracy(prev_close: np.ndarray, actual: np.ndarray, predicted: np.ndarray) -> float:
    """Share (%) of days where the predicted up/down move matches the real one."""
    return float(np.mean(np.sign(actual - prev_close) == np.sign(predicted - prev_close)) * 100)


def compare_models(
    prev_close: np.ndarray, actual: np.ndarray, predictions: dict[str, np.ndarray],
    labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build a comparison table (one row per model) incl. a naive baseline.

    The ``Naive (yesterday's close)`` row predicts ``Close[t+1] = Close[t]``. Any
    model that cannot beat it has no real predictive value beyond persistence.
    """
    labels = labels or {}
    rows = {}
    for name, pred in predictions.items():
        m = regression_metrics(actual, pred)
        m["Directional Acc. (%)"] = directional_accuracy(prev_close, actual, pred)
        rows[labels.get(name, name)] = m
    naive = regression_metrics(actual, prev_close)
    naive["Directional Acc. (%)"] = float("nan")
    rows["Naive (yesterday's close)"] = naive
    return pd.DataFrame(rows).T
