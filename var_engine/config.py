"""Static configuration: Nifty 50 universe, default portfolio, crash windows."""
from __future__ import annotations

# Nifty 50 constituents (Yahoo Finance tickers, NSE suffix ".NS").
# Index membership changes over time; any other NSE ticker can also be typed in the app.
NIFTY50_TICKERS: list[str] = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJAJFINSV.NS", "BAJFINANCE.NS", "BEL.NS", "BHARTIARTL.NS",
    "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS",
    "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HEROMOTOCO.NS",
    "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS", "INFY.NS",
    "ITC.NS", "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS",
    "M&M.NS", "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS",
    "SUNPHARMA.NS", "TATACONSUM.NS", "TATASTEEL.NS", "TCS.NS", "TECHM.NS",
    "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS", "TMPV.NS",
]

# Ten liquid large caps across sectors, all listed well before 2015 (needed for the COVID backtest).
DEFAULT_PORTFOLIO: list[str] = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
    "ITC.NS", "LT.NS", "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS",
]

DEFAULT_PORTFOLIO_VALUE = 1_000_000.0  # INR 10 lakh
TRADING_DAYS = 252

# Historic stress episodes on Indian equities used for the crash backtest.
CRASH_WINDOWS: dict[str, tuple[str, str]] = {
    "2016 Demonetisation": ("2016-11-08", "2016-12-31"),
    "2018 IL&FS / NBFC crisis": ("2018-09-01", "2018-10-31"),
    "2020 COVID crash": ("2020-02-20", "2020-04-30"),
    "2022 Rate-hike sell-off": ("2022-01-01", "2022-06-30"),
    "2024 Election-result day": ("2024-06-03", "2024-06-07"),
}

BACKTEST_DEFAULT_START = "2015-01-01"
