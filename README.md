# 📈 Stock Market Price Prediction Using AI & ML

Predict next-day stock prices from historical OHLCV data with **Linear Regression**, a tuned **Random Forest** and a 2-layer **LSTM**, compare them on a chronological hold-out set, produce 7/30-day forecasts, and explore everything in an interactive **Streamlit** dashboard.

> ⚠️ **Disclaimer:** This project is for **educational purposes only** and is **not financial advice**. Markets are noisy and unpredictable; do not make investment decisions based on this software.

## Features
- Data via **yfinance** (default `AAPL`, last 5 years; any ticker / date range), CSV caching, clear errors for invalid tickers or empty data
- Features: SMA (10/20/50), EMA (12/26), RSI(14), MACD, Bollinger Bands, lag features, simple & log returns, volatility, volume ratio
- Cleaning (forward-fill only), **chronological 80/20 split (no shuffling)**, `MinMaxScaler` **fitted on train only**
- Models: Linear Regression · Random Forest (`GridSearchCV` + `TimeSeriesSplit`) · LSTM (60-day window, 2 LSTM layers + dropout, `EarlyStopping`)
- Metrics: RMSE, MAE, MAPE, R² (+ directional accuracy and a **naive baseline** row)
- Recursive 7/30-day forecasts with an approximate ±1σ band, and a **Bullish / Bearish / Neutral** signal
- Models saved to `models/<TICKER>/` (`.joblib` for sklearn, `.keras` for LSTM) and loaded by the app

## Setup
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # Python 3.10+
python src/train.py                                   # AAPL, last 5 years (needs internet)
streamlit run app.py
```
Training options: `python src/train.py --ticker MSFT --start 2019-01-01 --end 2024-12-31 --epochs 100`
Offline pipeline test only: `python src/train.py --synthetic --ticker SYNTH` (generated data, **not real prices**).
Tests: `pytest -q tests`. EDA: open `notebooks/01_eda.ipynb`.

In the dashboard, pick a ticker, date range, model (or *Best* / *Compare all*) and horizon. If no models exist for a ticker, press **(Re)train models** in the sidebar. Metrics shown in the app are computed only on data **after** the models' training end date, so they are always out-of-sample.

## Project structure
```
app.py                    Streamlit dashboard
src/config.py             paths, seed, logging
src/data_loader.py        yfinance download, cache, validation, synthetic generator (testing)
src/preprocessing.py      cleaning, time split, scalers, LSTM windows
src/features.py           technical indicators, lags, returns, target
src/models/               linear_regression.py, random_forest.py, lstm.py
src/evaluate.py           RMSE / MAE / MAPE / R², comparison table
src/pipeline.py           dataset prep, training orchestration, save/load, test prediction
src/forecast.py           recursive forecast + trend signal
src/visualization.py      Plotly figures
src/train.py              CLI: train + evaluate + save all models
tests/                    leakage / split / metric tests
notebooks/01_eda.ipynb    exploratory analysis
```

## Method
1. **Target.** Every model predicts the **next-day log return**; predicted price = `Close[t] · exp(return)`. Regressing raw price levels is a common trap: trees cannot extrapolate above the training range and R² is inflated by trend. Models therefore use scale-free features (price/SMA ratios, RSI, normalised MACD, %B, lagged returns, ...). Raw SMA/EMA/Bollinger columns are still computed for charts and the crossover signal.
2. **No leakage.** Split is chronological; scalers are fitted on the training rows only; every feature uses only past/current rows (verified by `tests/test_pipeline.py`); LSTM validation for EarlyStopping is the *last 10 % of the training period*, unshuffled.
3. **Forecast.** Predict one day, append a synthetic bar, recompute indicators, repeat. Errors compound with horizon.
4. **Trend signal.** direction score (forecast end vs last close, ±0.05 %/day threshold) + SMA20/SMA50 state (±1). Sum ≥ 1 → **Bullish**, ≤ -1 → **Bearish**, 0 (signals disagree) → **Neutral**.

## Sample results

### ⚠️ Pipeline check on *synthetic* data (the sandbox used to build this project has no access to Yahoo Finance)
Generated random-walk prices, 1,004 train / 251 test rows. **These are not market results.**

| Model | RMSE | MAE | MAPE (%) | R² | Dir. acc. (%) |
|---|---|---|---|---|---|
| Linear Regression | 2.4990 | 1.8958 | 1.2137 | 0.9612 | 51.4 |
| Random Forest | **2.4880** | **1.8742** | **1.2004** | **0.9615** | 52.2 |
| LSTM | 2.5190 | 1.9037 | 1.2192 | 0.9606 | 47.0 |
| *Naive (yesterday's close)* | 2.5039 | 1.8931 | 1.2126 | 0.9610 | - |

On a pure random walk nothing can beat the naive baseline by more than noise - exactly what we see, which is a useful sanity check that the pipeline does not leak future information.

### Your real AAPL results
Run `python src/train.py`; the table prints to the console and is saved to `reports/results_AAPL.md`. Paste it here.

## Model comparison (what to expect)
| Model | Strengths | Weaknesses |
|---|---|---|
| Linear Regression | fast, interpretable, hard to overfit | linear relationships only |
| Random Forest | non-linear, robust, tuned with time-aware CV | cannot extrapolate; weak on tiny signals |
| LSTM | models temporal sequences | data-hungry, slower, sensitive to seed/hyper-parameters |

With ~5 years of daily data, expect all three models to land **very close to the naive baseline** - that is normal for efficient markets. Judge models on RMSE/MAE *relative to the baseline* and on directional accuracy, not on R² of price levels (which is ~0.9+ for any persistence-like predictor).

## Limitations
- Daily returns are close to unpredictable; indicators carry little exploitable signal and past performance does not imply future results
- Only price/volume features: no news, fundamentals, macro data or sentiment
- Recursive multi-day forecasts compound errors; the ±1σ band is a rough heuristic, not a calibrated interval
- Forecast dates skip weekends only (no exchange-holiday calendar)
- One train/test split, no transaction costs or backtested trading strategy
- Results vary with ticker, period and (for the LSTM) hardware/TensorFlow version even with fixed seeds
- yfinance is an unofficial Yahoo Finance client and may be rate-limited or change

## Disclaimer
This software is provided for **educational and research purposes only**. It is **not financial, investment or trading advice**. The authors accept no liability for any losses.
