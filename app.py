"""Streamlit dashboard: Stock Market Price Prediction Using AI & ML.

Run with:  streamlit run app.py
Educational use only - not financial advice.
"""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import streamlit as st

from src.config import MODEL_LABELS, MODEL_NAMES, setup_logging
from src.data_loader import DataNotFoundError, default_date_range, download_stock_data, validate_ticker
from src.evaluate import compare_models
from src.forecast import forecast_prices, trend_signal
from src.pipeline import (ArtifactsNotFoundError, load_artifacts, predict_test_prices, prepare_dataset,
                          train_all)
from src import visualization as viz

setup_logging()
logger = logging.getLogger("app")
st.set_page_config(page_title="Stock Price Prediction (AI & ML)", page_icon="📈", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Downloading market data…")
def get_data(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Cached data download."""
    return download_stock_data(ticker, start, end)


@st.cache_resource(show_spinner="Loading saved models…")
def get_artifacts(ticker: str, trained_at: str | None = None):
    """Cached model loading (``trained_at`` busts the cache after retraining)."""
    return load_artifacts(ticker)


def _signal_badge(signal: str) -> str:
    return {"Bullish": "🟢 Bullish", "Bearish": "🔴 Bearish", "Neutral": "🟡 Neutral"}[signal]


# ---------------------------------------------------------------- sidebar
d_start, d_end = default_date_range()
with st.sidebar:
    st.header("Settings")
    ticker_in = st.text_input("Ticker symbol", value="AAPL", help="e.g. AAPL, MSFT, TSLA, RELIANCE.NS")
    start = st.date_input("Start date", value=d_start, max_value=date.today())
    end = st.date_input("End date", value=d_end, max_value=date.today())
    model_choice = st.selectbox("Model", ["Best model (auto)", *[MODEL_LABELS[m] for m in MODEL_NAMES], "Compare all"])
    horizon = st.radio("Forecast horizon", [7, 30], horizontal=True, format_func=lambda d: f"{d} days")
    retrain = st.button("🔁 (Re)train models for this ticker/range")
    st.caption("Educational project - not financial advice.")

st.title("📈 Stock Market Price Prediction Using AI & ML")

try:
    ticker = validate_ticker(ticker_in)
    data = get_data(ticker, start, end)
except DataNotFoundError as exc:
    st.error(f"⚠️ {exc}")
    st.stop()

# ---------------------------------------------------------------- models
if retrain:
    with st.spinner("Training Linear Regression, Random Forest and LSTM (can take a few minutes)…"):
        try:
            train_all(ticker, data, str(start), str(end), epochs=100)
            get_artifacts.clear()
            st.success("Training finished and models saved.")
        except ValueError as exc:
            st.error(f"Training failed: {exc}")
            st.stop()

try:
    art = get_artifacts(ticker)
except ArtifactsNotFoundError:
    st.info(f"No trained models for **{ticker}** yet. Click **(Re)train models** in the sidebar, "
            f"or run `python src/train.py --ticker {ticker}`.")
    st.subheader("Exploratory view")
    try:
        feats = prepare_dataset(data).features
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.plotly_chart(viz.price_ma_figure(feats), width="stretch")
    st.stop()

meta = art.metadata
st.caption(f"Models trained on **{meta['start']} → {meta['end']}** (train ends {meta['train_end_date']}, "
           f"source: {meta.get('source', 'yfinance')}). Metrics below use only data after the train end date.")
if meta.get("source") == "synthetic":
    st.warning("These models were trained on SYNTHETIC data (offline test). Results are not real.")

# ---------------------------------------------------------------- evaluation on unseen data
try:
    ds = prepare_dataset(data, split_date=meta["train_end_date"])
except ValueError as exc:
    st.error(str(exc))
    st.stop()
n_test = len(ds.X) - ds.split_idx
if n_test < 5:
    st.warning("The selected range has too little data after the models' training period to evaluate them. "
               "Extend the end date or retrain for this range.")
    st.stop()

frame, preds = predict_test_prices(art, ds)
results = compare_models(frame["prev_close"].values, frame["actual"].values, preds, MODEL_LABELS)
model_rows = [l for l in results.index if l in MODEL_LABELS.values()]
best_key = min(MODEL_NAMES, key=lambda k: results.loc[MODEL_LABELS[k], "RMSE"])

if model_choice == "Best model (auto)":
    active, shown = best_key, [best_key]
elif model_choice == "Compare all":
    active, shown = best_key, list(MODEL_NAMES)
else:
    active = next(k for k, v in MODEL_LABELS.items() if v == model_choice)
    shown = [active]

forecast = forecast_prices(ds.ohlcv, active, art, horizon)
sig = trend_signal(ds.ohlcv, forecast)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Last close", f"{sig['last_close']:,.2f}")
c2.metric(f"{horizon}-day forecast ({MODEL_LABELS[active]})", f"{sig['forecast_end']:,.2f}", f"{sig['predicted_change_pct']:+.2f}%")
c3.metric("Trend signal", _signal_badge(sig["signal"]))
c4.metric("Best model (RMSE)", MODEL_LABELS[best_key])
st.caption(f"Signal = predicted direction (**{sig['direction']}**) + moving-average state (**{sig['crossover']}**).")

tab_pred, tab_fc, tab_metrics, tab_eda = st.tabs(["Predictions", "Forecast", "Metrics", "EDA"])
with tab_pred:
    st.plotly_chart(viz.predictions_figure(frame, preds, shown), width="stretch")
    st.plotly_chart(viz.price_ma_figure(ds.features), width="stretch")
with tab_fc:
    st.plotly_chart(viz.forecast_figure(ds.ohlcv["Close"], forecast, MODEL_LABELS[active]), width="stretch")
    st.dataframe(forecast.round(2), width="stretch")
    st.caption("Forecasts are recursive, so uncertainty grows with the horizon. Weekends only are skipped (no holiday calendar).")
with tab_metrics:
    st.dataframe(results.style.format("{:.4f}").highlight_min(subset=["RMSE", "MAE", "MAPE (%)"], color="#c6efce", axis=0),
                 width="stretch")
    st.caption("The naive row (tomorrow = today) is the baseline to beat. R² on price levels is high for any "
               "persistence-like model, so compare RMSE/MAE against the baseline instead.")
with tab_eda:
    st.plotly_chart(viz.price_ma_figure(ds.features, "Closing price"), width="stretch")
    st.plotly_chart(viz.volume_figure(ds.features), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(viz.returns_figure(ds.features), width="stretch")
    b.plotly_chart(viz.correlation_figure(ds.features.dropna()), width="stretch")
    st.plotly_chart(viz.indicator_figure(ds.features), width="stretch")

st.markdown("---\n**Disclaimer:** educational project only. Predictions are statistical estimates, not financial advice.")
