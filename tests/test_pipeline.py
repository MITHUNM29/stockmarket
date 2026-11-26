"""Sanity tests: no look-ahead leakage, chronological split, metrics, forecasting shape."""
import numpy as np
import pandas as pd
import pytest

from src.data_loader import DataNotFoundError, generate_synthetic_data, validate_ticker
from src.evaluate import regression_metrics
from src.features import MODEL_FEATURES, build_features
from src.pipeline import prepare_dataset
from src.preprocessing import clean_data, fit_scalers, make_sequences


@pytest.fixture(scope="module")
def raw():
    return generate_synthetic_data("2020-01-01", "2024-12-31")


def test_invalid_ticker():
    with pytest.raises(DataNotFoundError):
        validate_ticker("not a ticker!!")


def test_split_is_chronological_and_scaler_train_only(raw):
    ds = prepare_dataset(raw)
    assert ds.X.index[: ds.split_idx].max() < ds.X.index[ds.split_idx :].min()
    assert abs(ds.split_idx / len(ds.X) - 0.8) < 0.01
    fs, ts = fit_scalers(ds.X.iloc[: ds.split_idx], ds.y.iloc[: ds.split_idx])
    np.testing.assert_allclose(fs.data_min_, ds.X.iloc[: ds.split_idx].min().values)


def test_features_have_no_lookahead(raw):
    """Features at time t must not change when future rows are removed."""
    full = build_features(clean_data(raw))
    cut = build_features(clean_data(raw).iloc[:-50])
    pd.testing.assert_frame_equal(full.loc[cut.index, MODEL_FEATURES], cut[MODEL_FEATURES])


def test_sequences_shape_and_content():
    X = np.arange(100 * 3, dtype=float).reshape(100, 3)
    seq = make_sequences(X, np.array([59, 60]), 60)
    assert seq.shape == (2, 60, 3) and np.array_equal(seq[1][-1], X[60])
    with pytest.raises(ValueError):
        make_sequences(X, np.array([10]), 60)


def test_metrics_perfect_prediction():
    m = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert m["RMSE"] == 0 and m["R2"] == 1
