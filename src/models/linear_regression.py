"""Linear Regression baseline (predicts next-day log return from scaled features)."""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)


def train_linear_regression(X_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
    """Fit an ordinary least-squares model on the (scaled) training set."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    logger.info("Linear Regression trained on %d samples", len(X_train))
    return model


def save_model(model: LinearRegression, path: Path) -> None:
    """Persist the model with joblib."""
    joblib.dump(model, path)


def load_model(path: Path) -> LinearRegression:
    """Load a joblib-persisted model."""
    return joblib.load(path)
