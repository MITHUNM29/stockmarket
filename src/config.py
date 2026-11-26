"""Global configuration, paths, random seeding and logging setup."""
from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path

import numpy as np

SEED: int = 42
ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW: Path = ROOT / "data" / "raw"
DATA_PROCESSED: Path = ROOT / "data" / "processed"
MODELS_DIR: Path = ROOT / "models"
REPORTS_DIR: Path = ROOT / "reports"

DEFAULT_TICKER: str = "AAPL"
DEFAULT_YEARS: int = 5
TEST_RATIO: float = 0.2
LOOKBACK: int = 60
MODEL_NAMES: tuple[str, ...] = ("linear_regression", "random_forest", "lstm")
MODEL_LABELS: dict[str, str] = {
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "lstm": "LSTM",
}


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds for Python, NumPy and (if already imported) TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if "tensorflow" in sys.modules:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once with a consistent format."""
    if logging.getLogger().handlers:
        logging.getLogger().setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
