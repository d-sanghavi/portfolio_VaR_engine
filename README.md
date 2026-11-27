# Portfolio Value-at-Risk Engine — Nifty 50 / NSE

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://portfoliovarengine.streamlit.app/)

**Live demo:** https://portfoliovarengine.streamlit.app/

An interactive Streamlit app that downloads daily NSE prices with `yfinance` and measures the
downside risk of a Nifty 50 stock portfolio:

| Measure | Methods |
|---|---|
| **Value-at-Risk** (95% & 99%) | Historical simulation · Parametric variance–covariance (optional Cornish–Fisher) · Monte Carlo (normal or Student-t shocks, Cholesky-correlated) |
| **Expected Shortfall / CVaR** | For every method above |
| **Risk attribution** | Marginal & component VaR per stock (Euler allocation) |
| **Backtesting** | Rolling out-of-sample 1-day forecasts · Kupiec POF · Christoffersen independence · conditional coverage · Basel traffic light |
| **Crash stress test** | 2016 demonetisation · 2018 IL&FS · **2020 COVID crash** · 2022 rate-hike sell-off · 2024 election-result day |

## Screenshots

Default portfolio: 10 Nifty 50 large caps, equal weights, ₹10 lakh, last 5 years, backtest from 2015.

### Overview
Growth of the portfolio against its stocks, drawdown, return statistics and the correlation matrix.

![Overview tab](docs/screenshots/01-overview.png)

### VaR & ES
Historical, Parametric and Monte Carlo VaR and Expected Shortfall at 95% and 99%, the return and
simulated distributions with VaR lines, and each stock's share of portfolio VaR.

![VaR & ES tab](docs/screenshots/02-var-es.png)

### Backtest
Rolling out-of-sample 1-day VaR forecasts vs. realised losses since 2016, with Kupiec,
Christoffersen and Basel traffic-light results and breaches per calendar year.

![Backtest tab](docs/screenshots/03-backtest.png)

### Crash stress test
The 2020 COVID crash: VaR forecasts vs. realised losses, the worst day (23 Mar 2020, −12.34%), and
how far each method's VaR and ES under-stated it.

![Crash stress test tab](docs/screenshots/04-crash-stress-test.png)

### Methodology
The formulas and assumptions behind each method and test.

![Methodology tab](docs/screenshots/05-methodology.png)

## Setup

Requires Python 3.11+ (tested on 3.14, Windows).

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Then open http://localhost:8501. Use the sidebar to pick stocks (any Nifty 50 name, or type any
other NSE ticker), edit weights, set portfolio value, horizon, Monte Carlo settings and the
backtest window.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests check the estimators against closed-form answers on synthetic normal data (the three
VaR methods agree, ES > VaR, component VaR sums to total), and that the backtest is genuinely
out-of-sample and the coverage tests accept/reject correctly.

## Project layout

```
app.py                  Streamlit dashboard
var_engine/config.py    Nifty 50 tickers, default portfolio, crash windows
var_engine/data.py      yfinance download + disk cache (data_cache/), returns, portfolio returns
var_engine/risk.py      Historical / Parametric / Monte Carlo VaR & ES, component VaR
var_engine/backtest.py  Rolling forecasts, Kupiec, Christoffersen, Basel zones, crash summary
var_engine/plots.py     Plotly figures
tests/                  pytest suite
```

## Notes & assumptions

* **Why two date ranges?** The main analysis defaults to the last 5 years. The last 5 years do not
  include March 2020, so the backtest downloads its own history (from 2015 by default) — each
  day's VaR uses only the preceding window, so COVID-crash forecasts are genuinely out-of-sample.
* Stocks with less than 95% price coverage in a window (e.g. recent listings like JIOFIN) are
  dropped from that window with a warning and weights are re-normalised.
* Portfolio weights are held constant (daily rebalancing). Prices are dividend/split adjusted.
* Nifty 50 membership changes over time; the ticker list in `config.py` is a current snapshot and
  the backtest has survivorship bias.
* Downloads are cached in `data_cache/`; use **Re-download data** in the sidebar to refresh.

*Educational project — not investment advice.*
