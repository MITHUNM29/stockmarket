"""Shared pipeline: dataset preparation, training, persistence, loading, prediction.

Modelling choice: every model predicts the **next-day log return** from
scale-free features; the predicted price is ``Close[t] * exp(predicted_return)``.
This avoids the classic pitfall of regressing raw price levels (trees cannot
extrapolate beyond the training range) while still being evaluated on prices.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (DATA_PROCESSED, LOOKBACK, MODEL_LABELS, MODEL_NAMES, MODELS_DIR,
                        REPORTS_DIR, SEED, TEST_RATIO, set_seed)
from src.evaluate import compare_models
from src.features import MODEL_FEATURES, add_target, build_features
from src.models import linear_regression as lr_mod
from src.models import lstm as lstm_mod
from src.models import random_forest as rf_mod
from src.preprocessing import clean_data, fit_scalers, make_sequences, time_split_index

logger = logging.getLogger(__name__)


class ArtifactsNotFoundError(Exception):
    """Raised when no saved models exist for a ticker."""


@dataclass
class Dataset:
    """Prepared, chronologically split modelling dataset."""

    ohlcv: pd.DataFrame      # cleaned raw OHLCV
    features: pd.DataFrame   # all engineered columns (for charts / forecasting)
    X: pd.DataFrame          # model features, rows with a valid target
    y: pd.Series             # next-day log return
    close: pd.Series         # Close[t]
    next_close: pd.Series    # Close[t+1] (evaluation target)
    target_dates: pd.Series  # date of t+1
    split_idx: int           # first test position

    @property
    def train_end_date(self) -> pd.Timestamp:
        return self.X.index[self.split_idx - 1]


def prepare_dataset(raw: pd.DataFrame, test_ratio: float = TEST_RATIO,
                    split_date: pd.Timestamp | str | None = None) -> Dataset:
    """Clean, engineer features and split chronologically.

    Args:
        split_date: if given, rows dated <= split_date are "train" (used by the app
            to evaluate saved models strictly on data they never saw).
    """
    ohlcv = clean_data(raw)
    feats = add_target(build_features(ohlcv))
    feats["target_date"] = feats.index.to_series().shift(-1)
    rows = feats.dropna(subset=MODEL_FEATURES + ["target"])
    if len(rows) < LOOKBACK + 30:
        raise ValueError(
            f"Only {len(rows)} usable rows after feature engineering; need at least "
            f"{LOOKBACK + 30}. Choose a longer date range."
        )
    if split_date is not None:
        split_idx = int(rows.index.searchsorted(pd.Timestamp(split_date), side="right"))
    else:
        split_idx = time_split_index(len(rows), test_ratio)
    return Dataset(
        ohlcv=ohlcv, features=feats, X=rows[MODEL_FEATURES], y=rows["target"],
        close=rows["Close"], next_close=rows["next_close"],
        target_dates=rows["target_date"], split_idx=split_idx,
    )


@dataclass
class Artifacts:
    """Trained models plus everything needed to reuse them."""

    ticker: str
    models: dict[str, Any]
    feature_scaler: Any
    target_scaler: Any
    metadata: dict[str, Any]


def predict_returns(name: str, model: Any, ds: Dataset, art_scalers: tuple[Any, Any],
                    positions: np.ndarray) -> np.ndarray:
    """Predict next-day log returns for dataset rows at ``positions`` (unscaled output)."""
    fscaler, tscaler = art_scalers
    X_s = fscaler.transform(ds.X.values)
    if name == "lstm":
        seq = make_sequences(X_s, positions, LOOKBACK)
        pred_s = model.predict(seq, verbose=0, batch_size=256).reshape(-1, 1)
        return tscaler.inverse_transform(pred_s).ravel()
    return np.asarray(model.predict(X_s[positions])).ravel()


def predict_test_prices(art: Artifacts, ds: Dataset) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Predict next-day Close for the test rows with every saved model.

    Returns:
        (frame with ``actual`` / ``prev_close`` indexed by target date,
         dict model_name -> predicted prices).
    """
    pos = np.arange(ds.split_idx, len(ds.X))
    prev_close = ds.close.values[pos]
    preds = {}
    for name, model in art.models.items():
        r = predict_returns(name, model, ds, (art.feature_scaler, art.target_scaler), pos)
        preds[name] = prev_close * np.exp(r)
    frame = pd.DataFrame({"prev_close": prev_close, "actual": ds.next_close.values[pos]},
                         index=pd.DatetimeIndex(ds.target_dates.values[pos], name="Date"))
    return frame, preds


def pick_best_model(results: pd.DataFrame) -> str:
    """Return the model key with the lowest test RMSE (naive baseline excluded)."""
    label_to_key = {v: k for k, v in MODEL_LABELS.items()}
    rows = results.loc[[l for l in results.index if l in label_to_key]]
    return label_to_key[rows["RMSE"].idxmin()]


def save_artifacts(art: Artifacts, results: pd.DataFrame | None = None) -> Path:
    """Write models (joblib / .keras), scalers and metadata to ``models/<TICKER>/``."""
    out = MODELS_DIR / art.ticker
    out.mkdir(parents=True, exist_ok=True)
    lr_mod.save_model(art.models["linear_regression"], out / "linear_regression.joblib")
    rf_mod.save_model(art.models["random_forest"], out / "random_forest.joblib")
    if "lstm" in art.models:
        lstm_mod.save_model(art.models["lstm"], out / "lstm.keras")
    joblib.dump(art.feature_scaler, out / "feature_scaler.joblib")
    joblib.dump(art.target_scaler, out / "target_scaler.joblib")
    meta = dict(art.metadata)
    if results is not None:
        meta["results"] = results.round(6).to_dict(orient="index")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    logger.info("Artifacts saved to %s", out)
    return out


def load_artifacts(ticker: str) -> Artifacts:
    """Load saved models/scalers/metadata for ``ticker``.

    Raises:
        ArtifactsNotFoundError: if nothing (or an incomplete set) was saved.
    """
    ticker = ticker.strip().upper()
    d = MODELS_DIR / ticker
    required = ["linear_regression.joblib", "random_forest.joblib", "lstm.keras",
                "feature_scaler.joblib", "target_scaler.joblib", "metadata.json"]
    if not d.exists() or any(not (d / f).exists() for f in required):
        raise ArtifactsNotFoundError(f"No trained models found for {ticker}. Run train.py first.")
    models = {
        "linear_regression": lr_mod.load_model(d / "linear_regression.joblib"),
        "random_forest": rf_mod.load_model(d / "random_forest.joblib"),
        "lstm": lstm_mod.load_model(d / "lstm.keras"),
    }
    return Artifacts(
        ticker=ticker, models=models,
        feature_scaler=joblib.load(d / "feature_scaler.joblib"),
        target_scaler=joblib.load(d / "target_scaler.joblib"),
        metadata=json.loads((d / "metadata.json").read_text()),
    )


def train_all(ticker: str, raw: pd.DataFrame, start: str, end: str, epochs: int = 100,
              source: str = "yfinance") -> tuple[Artifacts, pd.DataFrame, dict[str, np.ndarray], Dataset]:
    """Train LR, RF and LSTM, evaluate on the held-out 20 %, save everything.

    Returns:
        (artifacts, comparison table, test predictions, dataset).
    """
    set_seed(SEED)
    ds = prepare_dataset(raw)
    logger.info("Dataset: %d rows | train=%d test=%d | train ends %s",
                len(ds.X), ds.split_idx, len(ds.X) - ds.split_idx, ds.train_end_date.date())

    # Scalers are fitted on the training portion ONLY (no leakage).
    fscaler, tscaler = fit_scalers(ds.X.iloc[: ds.split_idx], ds.y.iloc[: ds.split_idx])
    X_s = fscaler.transform(ds.X.values)
    y_s = tscaler.transform(ds.y.values.reshape(-1, 1)).ravel()
    tr = slice(0, ds.split_idx)

    lr = lr_mod.train_linear_regression(X_s[tr], ds.y.values[tr])
    rf, rf_params, rf_cv = rf_mod.train_random_forest(X_s[tr], ds.y.values[tr])
    train_pos = np.arange(LOOKBACK - 1, ds.split_idx)
    lstm_model, hist = lstm_mod.train_lstm(make_sequences(X_s, train_pos, LOOKBACK),
                                           y_s[train_pos], epochs=epochs)

    meta = {
        "ticker": ticker, "start": str(start), "end": str(end), "source": source,
        "train_end_date": str(ds.train_end_date.date()), "n_train": ds.split_idx,
        "n_test": len(ds.X) - ds.split_idx, "lookback": LOOKBACK, "features": MODEL_FEATURES,
        "seed": SEED, "rf_best_params": rf_params, "rf_cv_rmse_return": rf_cv,
        "lstm_epochs_run": len(hist.history["loss"]),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    art = Artifacts(ticker, {"linear_regression": lr, "random_forest": rf, "lstm": lstm_model},
                    fscaler, tscaler, meta)

    frame, preds = predict_test_prices(art, ds)
    results = compare_models(frame["prev_close"].values, frame["actual"].values, preds, MODEL_LABELS)
    best = pick_best_model(results)
    art.metadata["best_model"] = best
    save_artifacts(art, results)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    for k, v in preds.items():
        out[f"pred_{k}"] = v
    out.to_csv(DATA_PROCESSED / f"{ticker}_test_predictions.csv")
    ds.features.to_csv(DATA_PROCESSED / f"{ticker}_features.csv")
    return art, results, preds, ds
