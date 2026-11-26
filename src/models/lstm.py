"""LSTM model: 60-day lookback, two stacked LSTM layers with dropout."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.config import LOOKBACK, SEED, set_seed

logger = logging.getLogger(__name__)


def build_lstm(n_features: int, lookback: int = LOOKBACK, units: tuple[int, int] = (64, 32),
               dropout: float = 0.2, learning_rate: float = 1e-3) -> Any:
    """Create and compile the 2-layer LSTM regression network."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers

    model = models.Sequential(
        [
            layers.Input(shape=(lookback, n_features)),
            layers.LSTM(units[0], return_sequences=True),
            layers.Dropout(dropout),
            layers.LSTM(units[1]),
            layers.Dropout(dropout),
            layers.Dense(16, activation="relu"),
            layers.Dense(1),
        ],
        name="lstm_stock_model",
    )
    model.compile(optimizer=optimizers.Adam(learning_rate), loss="mse")
    return model


def train_lstm(
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    epochs: int = 100,
    batch_size: int = 32,
    val_fraction: float = 0.1,
    patience: int = 10,
    seed: int = SEED,
) -> tuple[Any, Any]:
    """Train with EarlyStopping on a chronological validation tail (no shuffling).

    Args:
        X_seq: (n, lookback, n_features) scaled training windows.
        y_seq: (n,) scaled targets.

    Returns:
        (trained model with best weights restored, Keras History).
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping

    set_seed(seed)
    tf.keras.backend.clear_session()
    set_seed(seed)

    n_val = max(1, int(len(X_seq) * val_fraction))
    X_tr, X_val = X_seq[:-n_val], X_seq[-n_val:]
    y_tr, y_val = y_seq[:-n_val], y_seq[-n_val:]

    model = build_lstm(n_features=X_seq.shape[2], lookback=X_seq.shape[1])
    early = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=[early], shuffle=False, verbose=0,
    )
    logger.info(
        "LSTM trained: %d epochs run, best val_loss=%.6f",
        len(history.history["loss"]), min(history.history["val_loss"]),
    )
    return model, history


def save_model(model: Any, path: Path) -> None:
    """Save in the native ``.keras`` format."""
    model.save(path)


def load_model(path: Path) -> Any:
    """Load a ``.keras`` model."""
    import tensorflow as tf

    return tf.keras.models.load_model(path)
