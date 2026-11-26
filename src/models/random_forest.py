"""Random Forest regressor with TimeSeriesSplit hyper-parameter tuning."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from src.config import SEED

logger = logging.getLogger(__name__)

PARAM_GRID: dict[str, list[Any]] = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, 10],
    "min_samples_leaf": [5, 10, 20],
    "max_features": ["sqrt", 0.5],
}


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
    param_grid: dict[str, list[Any]] | None = None,
) -> tuple[RandomForestRegressor, dict[str, Any], float]:
    """Tune with ``GridSearchCV`` + ``TimeSeriesSplit`` (folds respect time order).

    Returns:
        (best fitted model, best params, best CV RMSE).
    """
    cv = TimeSeriesSplit(n_splits=n_splits)
    search = GridSearchCV(
        RandomForestRegressor(random_state=seed, n_jobs=-1),
        param_grid=param_grid or PARAM_GRID,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    cv_rmse = float(-search.best_score_)
    logger.info("Random Forest best params=%s | CV RMSE=%.5f", search.best_params_, cv_rmse)
    return search.best_estimator_, dict(search.best_params_), cv_rmse


def save_model(model: RandomForestRegressor, path: Path) -> None:
    """Persist the model with joblib (compressed)."""
    joblib.dump(model, path, compress=3)


def load_model(path: Path) -> RandomForestRegressor:
    """Load a joblib-persisted model."""
    return joblib.load(path)
