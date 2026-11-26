"""CLI: download data, train all models, evaluate and save them.

Usage:
    python src/train.py                       # AAPL, last 5 years
    python src/train.py --ticker MSFT --start 2019-01-01 --end 2024-12-31
    python src/train.py --synthetic           # offline pipeline test (NOT real data)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.config import DEFAULT_TICKER, MODEL_LABELS, REPORTS_DIR, setup_logging  # noqa: E402
from src.data_loader import (DataNotFoundError, default_date_range, download_stock_data,  # noqa: E402
                             generate_synthetic_data, validate_ticker)
from src.pipeline import train_all  # noqa: E402

logger = logging.getLogger("train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d_start, d_end = default_date_range()
    p = argparse.ArgumentParser(description="Train stock price prediction models.")
    p.add_argument("--ticker", default=DEFAULT_TICKER)
    p.add_argument("--start", default=d_start.isoformat())
    p.add_argument("--end", default=d_end.isoformat())
    p.add_argument("--epochs", type=int, default=100, help="max LSTM epochs (EarlyStopping applies)")
    p.add_argument("--no-cache", action="store_true", help="ignore cached CSV data")
    p.add_argument("--synthetic", action="store_true",
                   help="use generated fake data (offline testing only, not real prices)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    setup_logging()
    args = parse_args(argv)
    try:
        ticker = validate_ticker(args.ticker)
        if args.synthetic:
            logger.warning("USING SYNTHETIC DATA - results are NOT real market results.")
            raw, source = generate_synthetic_data(args.start, args.end), "synthetic"
        else:
            raw, source = download_stock_data(ticker, args.start, args.end, use_cache=not args.no_cache), "yfinance"
        art, results, _, ds = train_all(ticker, raw, args.start, args.end, epochs=args.epochs, source=source)
    except DataNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    except ValueError as exc:
        logger.error("Data problem: %s", exc)
        return 1

    pd.set_option("display.width", 140)
    print(f"\n=== {ticker} test-set results ({ds.split_idx} train / {len(ds.X) - ds.split_idx} test rows, "
          f"train ends {ds.train_end_date.date()}, source={source}) ===")
    print(results.round(4).to_string())
    best = art.metadata["best_model"]
    print(f"\nBest model by RMSE: {MODEL_LABELS[best]}")

    REPORTS_DIR.mkdir(exist_ok=True)
    md = results.round(4).to_markdown() if _has_tabulate() else results.round(4).to_string()
    (REPORTS_DIR / f"results_{ticker}.md").write_text(
        f"# {ticker} results (source: {source})\n\nTrain ends {ds.train_end_date.date()}.\n\n{md}\n\n"
        f"Best model by RMSE: **{MODEL_LABELS[best]}**\n")
    return 0


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    sys.exit(main())
