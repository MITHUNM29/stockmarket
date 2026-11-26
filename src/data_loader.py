"""Download (yfinance), cache and validate historical OHLCV data."""
from __future__ import annotations

import logging
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_RAW, DEFAULT_TICKER, DEFAULT_YEARS, SEED

logger = logging.getLogger(__name__)

OHLCV_COLUMNS: list[str] = ["Open", "High", "Low", "Close", "Volume"]
_TICKER_RE = re.compile(r"^[A-Z0-9.\-=^]{1,15}$")


class DataNotFoundError(Exception):
    """Raised when a ticker is invalid, unreachable, or returns no data."""


def validate_ticker(ticker: str) -> str:
    """Normalise and validate a ticker symbol.

    Raises:
        DataNotFoundError: if the symbol is empty or has illegal characters.
    """
    symbol = (ticker or "").strip().upper()
    if not _TICKER_RE.match(symbol):
        raise DataNotFoundError(f"Invalid ticker symbol: {ticker!r}")
    return symbol


def default_date_range(years: int = DEFAULT_YEARS) -> tuple[date, date]:
    """Return (start, end) covering the last ``years`` years up to today."""
    end = date.today()
    return end - timedelta(days=int(365.25 * years)), end


def _cache_path(ticker: str, start: date, end: date) -> Path:
    return DATA_RAW / f"{ticker}_{start.isoformat()}_{end.isoformat()}.csv"


def download_stock_data(
    ticker: str = DEFAULT_TICKER,
    start: date | str | None = None,
    end: date | str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch daily OHLCV data for ``ticker`` via yfinance (with a CSV cache).

    Args:
        ticker: Symbol such as ``"AAPL"``.
        start: Start date (inclusive). Defaults to 5 years ago.
        end: End date (inclusive). Defaults to today.
        use_cache: Reuse/write ``data/raw/<ticker>_<start>_<end>.csv``.

    Returns:
        DataFrame indexed by date with Open/High/Low/Close/Volume columns.

    Raises:
        DataNotFoundError: invalid ticker, network failure, or empty result.
    """
    symbol = validate_ticker(ticker)
    d_start, d_end = default_date_range()
    start_d = pd.to_datetime(start).date() if start else d_start
    end_d = pd.to_datetime(end).date() if end else d_end
    if start_d >= end_d:
        raise DataNotFoundError("Start date must be before end date.")

    cache = _cache_path(symbol, start_d, end_d)
    if use_cache and cache.exists():
        logger.info("Loading cached data from %s", cache)
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    try:
        import yfinance as yf

        logger.info("Downloading %s from %s to %s", symbol, start_d, end_d)
        raw = yf.download(
            symbol,
            start=start_d.isoformat(),
            end=(end_d + timedelta(days=1)).isoformat(),  # yfinance 'end' is exclusive
            auto_adjust=True,
            progress=False,
            threads=False,
        )
    except Exception as exc:  # network errors, yfinance internals, etc.
        raise DataNotFoundError(f"Could not download data for {symbol}: {exc}") from exc

    if raw is None or raw.empty:
        raise DataNotFoundError(
            f"No data returned for {symbol} between {start_d} and {end_d}. "
            "Check the ticker symbol and date range."
        )
    if isinstance(raw.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker)
        raw.columns = raw.columns.get_level_values(0)
    missing = [c for c in OHLCV_COLUMNS if c not in raw.columns]
    if missing:
        raise DataNotFoundError(f"Downloaded data for {symbol} lacks columns: {missing}")

    df = raw[OHLCV_COLUMNS].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    if use_cache:
        DATA_RAW.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache)
    return df


def generate_synthetic_data(
    start: date | str | None = None,
    end: date | str | None = None,
    seed: int = SEED,
    start_price: float = 150.0,
) -> pd.DataFrame:
    """Create a synthetic OHLCV series (regime-switching GBM).

    **For offline testing only.** The numbers are not real market data; this is
    used by ``train.py --synthetic`` to verify the pipeline without internet.
    """
    d_start, d_end = default_date_range()
    idx = pd.bdate_range(
        pd.to_datetime(start).date() if start else d_start,
        pd.to_datetime(end).date() if end else d_end,
    )
    rng = np.random.default_rng(seed)
    n = len(idx)
    regime = np.repeat(rng.choice([0.0006, -0.0003, 0.0002], size=n // 120 + 1), 120)[:n]
    vol = np.repeat(rng.choice([0.01, 0.018, 0.027], size=n // 60 + 1), 60)[:n]
    log_ret = regime + vol * rng.standard_normal(n)
    close = start_price * np.exp(np.cumsum(log_ret))
    open_ = np.r_[start_price, close[:-1]] * np.exp(0.002 * rng.standard_normal(n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    volume = (5e7 * np.exp(0.4 * rng.standard_normal(n)) * (1 + 20 * np.abs(log_ret))).astype("int64")
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx
    )
    df.index.name = "Date"
    return df
