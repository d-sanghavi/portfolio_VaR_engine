"""Market-data download (yfinance), local caching and return construction."""
from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"


def download_prices(tickers: list[str], start: str, end: str | None = None,
                    use_cache: bool = True) -> pd.DataFrame:
    """Adjusted daily closes, cached on disk per (tickers, start, end)."""
    import yfinance as yf

    tickers, end = sorted(set(tickers)), end or date.today().isoformat()
    key = hashlib.sha1(f"{'|'.join(tickers)}|{start}|{end}".encode()).hexdigest()[:16]
    path = CACHE_DIR / f"prices_{key}.pkl"
    if use_cache and path.exists():
        return pd.read_pickle(path)

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data - check tickers / internet connection.")
    close = raw["Close"]
    close = (close.to_frame(tickers[0]) if isinstance(close, pd.Series) else close).reindex(columns=tickers)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close = close.sort_index()
    CACHE_DIR.mkdir(exist_ok=True)
    close.to_pickle(path)
    return close


def load_prices(tickers: list[str], start: str, end: str | None = None, use_cache: bool = True,
                min_coverage: float = 0.95) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return (prices aligned on common days, {dropped ticker: reason})."""
    close = download_prices(tickers, start, end, use_cache).dropna(how="all")
    coverage = close.notna().mean()
    dropped = {t: "no data returned" if c == 0 else
               f"history starts {close[t].first_valid_index():%Y-%m-%d} (only {c:.0%} of window)"
               for t, c in coverage.items() if c < min_coverage}
    return close.drop(columns=list(dropped)).ffill(limit=3).dropna(), dropped


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def normalise_weights(weights) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError("Weights must sum to a positive number.")
    return w / w.sum()


def portfolio_returns(asset_returns: pd.DataFrame, weights) -> pd.Series:
    """Daily returns of a constant-weight (daily rebalanced) portfolio."""
    return pd.Series(asset_returns.to_numpy() @ normalise_weights(weights),
                     index=asset_returns.index, name="portfolio")


def horizon_returns(daily: pd.Series, horizon: int) -> pd.Series:
    """Overlapping compounded h-day returns."""
    return daily if horizon <= 1 else np.expm1(np.log1p(daily).rolling(horizon).sum().dropna())
