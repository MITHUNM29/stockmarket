"""Interactive Plotly figures used by the Streamlit dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import MODEL_LABELS

PALETTE = {"linear_regression": "#ff7f0e", "random_forest": "#2ca02c", "lstm": "#d62728"}


def price_ma_figure(feats: pd.DataFrame, title: str = "Closing price & moving averages") -> go.Figure:
    """Close price with SMA 20/50 and Bollinger Bands."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=feats.index, y=feats["bb_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=feats.index, y=feats["bb_lower"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(120,120,120,0.15)", name="Bollinger Bands"))
    fig.add_trace(go.Scatter(x=feats.index, y=feats["Close"], name="Close", line=dict(color="#1f77b4")))
    for w, c in ((20, "#ff7f0e"), (50, "#9467bd")):
        fig.add_trace(go.Scatter(x=feats.index, y=feats[f"sma_{w}"], name=f"SMA {w}", line=dict(color=c, width=1.2)))
    fig.update_layout(title=title, hovermode="x unified", height=430, margin=dict(t=50, b=10))
    return fig


def volume_figure(feats: pd.DataFrame) -> go.Figure:
    """Daily traded volume."""
    fig = go.Figure(go.Bar(x=feats.index, y=feats["Volume"], marker_color="#7f7f7f", name="Volume"))
    fig.update_layout(title="Trading volume", height=300, margin=dict(t=50, b=10))
    return fig


def correlation_figure(feats: pd.DataFrame) -> go.Figure:
    """Correlation heatmap of core price/indicator columns."""
    cols = ["Open", "High", "Low", "Close", "Volume", "sma_20", "ema_12", "rsi_14", "macd", "bb_bandwidth", "daily_return"]
    corr = feats[cols].corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=cols, y=cols, zmin=-1, zmax=1, colorscale="RdBu",
                               text=np.round(corr.values, 2), texttemplate="%{text}"))
    fig.update_layout(title="Correlation heatmap", height=520, margin=dict(t=50, b=10))
    return fig


def returns_figure(feats: pd.DataFrame) -> go.Figure:
    """Distribution of daily returns."""
    fig = go.Figure(go.Histogram(x=feats["daily_return"].dropna() * 100, nbinsx=60, marker_color="#1f77b4"))
    fig.update_layout(title="Daily returns distribution", xaxis_title="Daily return (%)", height=320,
                      margin=dict(t=50, b=10))
    return fig


def indicator_figure(feats: pd.DataFrame) -> go.Figure:
    """RSI and MACD panels."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("RSI (14)", "MACD"))
    fig.add_trace(go.Scatter(x=feats.index, y=feats["rsi_14"], name="RSI"), row=1, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=1, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=1, col=1)
    fig.add_trace(go.Scatter(x=feats.index, y=feats["macd"], name="MACD"), row=2, col=1)
    fig.add_trace(go.Scatter(x=feats.index, y=feats["macd_signal"], name="Signal"), row=2, col=1)
    fig.add_trace(go.Bar(x=feats.index, y=feats["macd_hist"], name="Histogram", marker_color="#999"), row=2, col=1)
    fig.update_layout(height=480, margin=dict(t=50, b=10), hovermode="x unified")
    return fig


def predictions_figure(frame: pd.DataFrame, preds: dict[str, np.ndarray], selected: list[str]) -> go.Figure:
    """Actual vs predicted next-day close on the test period."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=frame.index, y=frame["actual"], name="Actual", line=dict(color="black", width=2)))
    for name in selected:
        fig.add_trace(go.Scatter(x=frame.index, y=preds[name], name=MODEL_LABELS[name],
                                 line=dict(color=PALETTE[name], width=1.4)))
    fig.update_layout(title="Actual vs predicted close (test set)", hovermode="x unified", height=430,
                      margin=dict(t=50, b=10), yaxis_title="Price")
    return fig


def forecast_figure(history: pd.Series, forecast: pd.DataFrame, model_label: str, tail: int = 120) -> go.Figure:
    """Recent history joined to the forecast with an uncertainty band."""
    hist = history.tail(tail)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast.index, y=forecast["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=forecast.index, y=forecast["lower"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(214,39,40,0.15)", name="≈ ±1σ range"))
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="History", line=dict(color="#1f77b4")))
    joined_x = [hist.index[-1], *forecast.index]
    joined_y = [hist.iloc[-1], *forecast["forecast"]]
    fig.add_trace(go.Scatter(x=joined_x, y=joined_y, name=f"Forecast ({model_label})",
                             line=dict(color="#d62728", dash="dash"), mode="lines+markers"))
    fig.update_layout(title=f"{len(forecast)}-day forecast", hovermode="x unified", height=430,
                      margin=dict(t=50, b=10), yaxis_title="Price")
    return fig
