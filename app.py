"""Streamlit dashboard for the Nifty 50 Portfolio VaR Engine.

Run:  streamlit run app.py
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from var_engine import plots
from var_engine.backtest import (BACKTEST_METHODS, backtest_summary, crash_summary,
                                 rolling_var_forecasts)
from var_engine.config import (BACKTEST_DEFAULT_START, CRASH_WINDOWS, DEFAULT_PORTFOLIO,
                               DEFAULT_PORTFOLIO_VALUE, NIFTY50_TICKERS, TRADING_DAYS)
from var_engine.data import (horizon_returns, load_prices, normalise_weights, portfolio_returns,
                             simple_returns)
from var_engine.risk import component_var, compute_all

st.set_page_config(page_title="Nifty 50 Portfolio VaR Engine", page_icon="📉", layout="wide")


# --------------------------------------------------------------------------- cached work
@st.cache_data(show_spinner="Downloading prices from Yahoo Finance…", ttl=6 * 3600)
def get_prices(tickers: tuple[str, ...], start: str, refresh_token: int):
    return load_prices(list(tickers), start, use_cache=refresh_token == 0)


@st.cache_data(show_spinner="Running VaR models…")
def get_var_table(rets: pd.DataFrame, weights: tuple, horizon: int, value: float,
                  n_sims: int, dist: str, cf: bool):
    return compute_all(rets, np.array(weights), (0.95, 0.99), horizon, value, n_sims, dist, cf)


@st.cache_data(show_spinner="Running rolling backtest (one forecast per trading day)…")
def get_backtest(rets: pd.DataFrame, weights: tuple, alpha: float, window: int,
                 methods: tuple, mc_sims: int, mc_dist: str):
    return rolling_var_forecasts(rets, np.array(weights), alpha, window, methods, mc_sims, mc_dist)


def short(t: str) -> str:
    return t.removesuffix(".NS")


def fmt_inr(x: float) -> str:
    return f"₹{x:,.0f}"


st.session_state.setdefault("refresh", 0)

with st.sidebar:
    st.title("📉 VaR Engine")
    st.caption("Nifty 50 / NSE portfolio risk")
    st.subheader("Portfolio")
    universe = sorted(set(NIFTY50_TICKERS) | set(DEFAULT_PORTFOLIO))
    tickers = st.multiselect("Stocks (Nifty 50)", universe, default=DEFAULT_PORTFOLIO,
                             format_func=short)
    extra = st.text_input("Other NSE tickers (comma-separated)", placeholder="e.g. DMART, PIDILITIND")
    for x in filter(None, map(str.strip, extra.upper().split(","))):
        t = x if "." in x or x.startswith("^") else f"{x}.NS"
        if t not in tickers:
            tickers.append(t)

    if not tickers:
        st.warning("Pick at least one stock.")
        st.stop()

    w_df = pd.DataFrame({"Ticker": [short(t) for t in tickers],
                         "Weight": [round(1 / len(tickers), 4)] * len(tickers)})
    w_df = st.data_editor(w_df, hide_index=True, disabled=["Ticker"], width="stretch",
                          key=f"weights_{'|'.join(tickers)}",
                          column_config={"Weight": st.column_config.NumberColumn(
                              min_value=0.0, max_value=1.0, step=0.01, format="%.4f")})
    raw_w = w_df["Weight"].fillna(0).to_numpy(dtype=float)
    if raw_w.sum() <= 0:
        st.error("Weights must sum to more than zero.")
        st.stop()
    if not np.isclose(raw_w.sum(), 1.0):
        st.caption(f"Weights sum to {raw_w.sum():.3f} — normalised to 100%.")
    weights_all = pd.Series(normalise_weights(raw_w), index=tickers)

    value = st.number_input("Portfolio value (₹)", min_value=10_000.0,
                            value=DEFAULT_PORTFOLIO_VALUE, step=100_000.0, format="%.0f")

    st.subheader("Model settings")
    start = st.date_input("Analysis start", value=date.today() - timedelta(days=5 * 365),
                          max_value=date.today() - timedelta(days=180))
    horizon = st.select_slider("Horizon (trading days)", options=[1, 5, 10, 20], value=1)
    focus = st.radio("Confidence shown on charts", [0.95, 0.99], index=1, horizontal=True,
                     format_func=lambda a: f"{a:.0%}")
    n_sims = st.select_slider("Monte Carlo simulations", [1_000, 5_000, 10_000, 25_000, 50_000],
                              value=10_000)
    dist = st.radio("Monte Carlo shocks", ["normal", "t"], horizontal=True,
                    format_func=lambda d: "Normal" if d == "normal" else "Student-t (fat tails)")
    cf = st.checkbox("Cornish-Fisher adjustment (parametric)", value=False,
                     help="Adjusts the normal quantile for the portfolio's skew and kurtosis.")

    st.subheader("Backtest")
    bt_start = st.date_input("Backtest data start", value=date.fromisoformat(BACKTEST_DEFAULT_START),
                             help="Needs to start ≥1 window before 2020 to test the COVID crash.")
    bt_alpha = st.radio("Backtest confidence", [0.95, 0.99], index=1, horizontal=True,
                        format_func=lambda a: f"{a:.0%}")
    window = st.select_slider("Estimation window (days)", [125, 250, 500, 750], value=250)
    bt_methods = st.multiselect("Methods", BACKTEST_METHODS,
                                default=["Historical", "Parametric", "Parametric EWMA"],
                                help="Monte Carlo runs one simulation per day — slower.")
    bt_mc_sims = st.select_slider("Backtest MC simulations / day", [500, 1_000, 2_000, 5_000],
                                  value=1_000)

    if st.button("🔄 Re-download data", width="stretch"):
        st.session_state.refresh += 1
        st.cache_data.clear()


# --------------------------------------------------------------------------- data
try:
    prices, dropped = get_prices(tuple(sorted(tickers)), start.isoformat(), st.session_state.refresh)
except Exception as exc:  # network / yfinance failures
    st.error(f"Could not download prices: {exc}")
    st.stop()

for t, why in dropped.items():
    st.warning(f"**{short(t)}** excluded from the analysis: {why}.")
if prices.shape[1] == 0 or len(prices) < 60:
    st.error("Not enough price history for the selected stocks / dates.")
    st.stop()

kept = list(prices.columns)
w = normalise_weights(weights_all.reindex(kept).to_numpy())
rets = simple_returns(prices)
port = portfolio_returns(rets, w)
table, sims = get_var_table(rets, tuple(w), horizon, value, n_sims, dist, cf)

# --------------------------------------------------------------------------- header + KPIs
st.title("Portfolio Value-at-Risk Engine")
st.caption(f"{len(kept)} NSE stocks · {rets.index[0]:%d %b %Y} – {rets.index[-1]:%d %b %Y} "
           f"({len(rets):,} trading days) · {horizon}-day horizon · portfolio {fmt_inr(value)}")

row = table.set_index(["Method", "Confidence"])
c1, c2, c3, c4 = st.columns(4)
c1.metric("Historical VaR 99%", fmt_inr(row.loc[("Historical", "99%"), "VaR (₹)"]),
          f"{row.loc[('Historical', '99%'), 'VaR (%)']:.2%} of value", delta_color="off", delta_arrow="off")
c2.metric("Expected Shortfall 99%", fmt_inr(row.loc[("Historical", "99%"), "ES (₹)"]),
          f"{row.loc[('Historical', '99%'), 'ES (%)']:.2%} of value", delta_color="off", delta_arrow="off")
ann_vol = port.std() * np.sqrt(TRADING_DAYS)
ann_ret = (1 + port).prod() ** (TRADING_DAYS / len(port)) - 1
c3.metric("Annualised volatility", f"{ann_vol:.1%}")
c4.metric("Annualised return (CAGR)", f"{ann_ret:.1%}")

tab_over, tab_var, tab_bt, tab_crash, tab_method = st.tabs(
    ["Overview", "VaR & ES", "Backtest", "Crash stress test", "Methodology"])

# --------------------------------------------------------------------------- overview
with tab_over:
    st.plotly_chart(plots.normalised_prices(prices, port), width="stretch")
    a, b = st.columns(2)
    with a:
        st.plotly_chart(plots.drawdown(port), width="stretch")
        stats_df = pd.DataFrame({
            "Mean daily return": [port.mean()], "Daily volatility": [port.std()],
            "Skewness": [port.skew()], "Excess kurtosis": [port.kurt()],
            "Worst day": [port.min()], "Best day": [port.max()],
        }).T.rename(columns={0: "Portfolio"})
        st.dataframe(stats_df.style.format("{:.4f}"), width="stretch")
    with b:
        st.plotly_chart(plots.correlation_heatmap(rets), width="stretch")

# --------------------------------------------------------------------------- VaR & ES
with tab_var:
    show = table.drop(columns="alpha").copy()
    st.dataframe(show.style.format({"VaR (%)": "{:.2%}", "ES (%)": "{:.2%}",
                                    "VaR (₹)": "₹{:,.0f}", "ES (₹)": "₹{:,.0f}"}),
                 hide_index=True, width="stretch")
    st.caption(f"Read as: with {focus:.0%} confidence, the portfolio should not lose more than VaR "
               f"over {horizon} trading day(s); ES is the average loss on the days it does.")
    st.plotly_chart(plots.var_es_bars(table, value), width="stretch")
    a, b = st.columns(2)
    with a:
        st.plotly_chart(plots.return_histogram(horizon_returns(port, horizon), table, focus, horizon),
                        width="stretch")
    with b:
        st.plotly_chart(plots.mc_distribution(sims, table, horizon), width="stretch")
    comp = component_var(w, rets.cov().to_numpy(), focus, kept, value, horizon)
    a, b = st.columns([3, 2])
    with a:
        st.plotly_chart(plots.component_bars(comp), width="stretch")
    with b:
        comp_show = comp.copy()
        comp_show.index = [short(t) for t in comp_show.index]
        st.dataframe(comp_show.style.format({"Weight": "{:.1%}", "Marginal VaR": "{:.4f}",
                                             "Component VaR (%)": "{:.3%}",
                                             "Component VaR (₹)": "₹{:,.0f}",
                                             "Contribution": "{:.1%}"}), width="stretch")

# --------------------------------------------------------------------------- backtest data
bt_ready = False
if bt_methods:
    try:
        bt_prices, bt_dropped = get_prices(tuple(sorted(kept)), bt_start.isoformat(),
                                           st.session_state.refresh)
        bt_kept = list(bt_prices.columns)
        bt_w = normalise_weights(weights_all.reindex(bt_kept).to_numpy())
        bt_rets = simple_returns(bt_prices)
        if len(bt_rets) > window + 50:
            fc = get_backtest(bt_rets, tuple(bt_w), bt_alpha, window, tuple(bt_methods),
                              bt_mc_sims, dist)
            bt_ready = True
    except Exception as exc:
        st.warning(f"Backtest failed: {exc}")

# --------------------------------------------------------------------------- backtest
with tab_bt:
    if not bt_methods:
        st.info("Select at least one backtest method in the sidebar.")
    elif not bt_ready:
        st.error("Backtest could not run — not enough history for the window, or download failed.")
    else:
        for t, why in bt_dropped.items():
            st.warning(f"Backtest excludes **{short(t)}** ({why}); weights re-normalised.")
        st.caption(f"Each day's {bt_alpha:.0%} 1-day VaR is estimated on the previous {window} "
                   f"trading days only (no look-ahead). {fc.index[0]:%d %b %Y} – "
                   f"{fc.index[-1]:%d %b %Y}, {len(fc):,} forecasts.")
        summ = backtest_summary(fc, bt_alpha, bt_methods)
        st.dataframe(summ.style.format({"Expected breaches": "{:.1f}", "Breach rate": "{:.2%}",
                                        "Kupiec p-value": "{:.3f}",
                                        "Independence p-value": "{:.3f}",
                                        "Cond. coverage p-value": "{:.3f}"}),
                     hide_index=True, width="stretch")
        st.caption("Kupiec: is the breach *rate* right? Christoffersen: are breaches independent "
                   "(not clustered)? p < 0.05 rejects the model. Basel zone uses the binomial "
                   "cut-offs (green < 95%, red ≥ 99.99% cumulative probability).")
        sel = st.multiselect("Lines to plot (breach markers follow the first)", bt_methods,
                             default=bt_methods[:2], key="bt_plot")
        st.plotly_chart(plots.backtest_chart(fc, sel, bt_alpha, shade=CRASH_WINDOWS),
                        width="stretch")

        yearly = pd.DataFrame({m: -fc["Actual"] > fc[f"{m} VaR"] for m in bt_methods}
                              ).groupby(fc.index.year).sum()
        yearly["Trading days"] = fc.groupby(fc.index.year).size()
        yearly["Expected"] = (yearly["Trading days"] * (1 - bt_alpha)).round(1)
        st.markdown("**Breaches per calendar year**")
        st.dataframe(yearly.style.format({"Expected": "{:.1f}"}), width="stretch")

# --------------------------------------------------------------------------- crash stress
with tab_crash:
    if not bt_ready:
        st.info("Run a backtest (sidebar) to see crash results.")
    else:
        avail = {k: v for k, v in CRASH_WINDOWS.items()
                 if pd.Timestamp(v[1]) >= fc.index[0] and pd.Timestamp(v[0]) <= fc.index[-1]}
        if not avail:
            st.warning("No crash episode falls inside the backtest period — move the backtest start earlier.")
        else:
            names = list(avail)
            default = names.index("2020 COVID crash") if "2020 COVID crash" in names else 0
            ep = st.selectbox("Episode", names, index=default)
            s, e = avail[ep]
            pad_s = (pd.Timestamp(s) - pd.Timedelta(days=30)).isoformat()
            pad_e = (pd.Timestamp(e) + pd.Timedelta(days=30)).isoformat()
            st.plotly_chart(plots.backtest_chart(
                fc.loc[pad_s:pad_e], bt_methods, bt_alpha,
                title=f"{ep}: {bt_alpha:.0%} VaR forecasts vs. realised losses",
                shade={ep: (s, e)}), width="stretch")

            cs = crash_summary(fc, avail, bt_alpha, value, bt_methods)
            one = cs[cs["Episode"] == ep]
            worst = one.iloc[0]
            k1, k2, k3 = st.columns(3)
            k1.metric("Worst day", str(worst["Worst day"]), f"-{worst['Worst loss (%)']:.2%}")
            k2.metric("Worst-day loss", fmt_inr(worst["Worst loss (₹)"]))
            k3.metric("Trading days in episode", int(worst["Days"]))
            fmt = {"Expected": "{:.2f}", "Worst loss (%)": "{:.2%}", "VaR that day (%)": "{:.2%}",
                   "ES that day (%)": "{:.2%}", "Avg loss on breach days (%)": "{:.2%}",
                   "Worst loss (₹)": "₹{:,.0f}", "Shortfall vs VaR (₹)": "₹{:,.0f}"}
            st.dataframe(one.drop(columns="Episode").style.format(fmt, na_rep="–"),
                         hide_index=True, width="stretch")
            st.markdown(
                "**Reading this:** a well-calibrated model should breach about "
                f"{1 - bt_alpha:.0%} of days on average, but crashes cluster breaches. Methods "
                "estimated on a calm 1-year window (Historical, equal-weight Parametric) react "
                "slowly; EWMA re-weights recent volatility and recovers faster. ES on the worst "
                "day vs. the realised loss shows how much tail risk the model under-stated.")
            with st.expander("All episodes"):
                st.dataframe(cs.style.format(fmt, na_rep="–"), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- methodology
with tab_method:
    st.markdown(r"""
### Data
Daily dividend/split-adjusted closes from Yahoo Finance (`yfinance`, tickers with `.NS`).
Simple returns; the portfolio is constant-weight (rebalanced daily), so
$r_{p,t} = w^\top r_t$. Stocks with < 95% price coverage in the window are dropped.

### Historical VaR
The empirical $(1-\alpha)$ quantile of past portfolio returns (overlapping compounded
$h$-day returns for $h>1$): $\text{VaR}_\alpha = -q_{1-\alpha}(r_p)$.
No distributional assumption, but only "knows" losses that are in the window.

### Parametric (variance–covariance) VaR
$\mu_p = w^\top\mu,\ \sigma_p = \sqrt{w^\top\Sigma w}$,
$\text{VaR}_\alpha = z_\alpha\,\sigma_p\sqrt h - \mu_p h$,
$\text{ES}_\alpha = \sigma_p\sqrt h\,\dfrac{\varphi(z_\alpha)}{1-\alpha} - \mu_p h$.
Optional **Cornish–Fisher** replaces $z_\alpha$ with a skew/kurtosis-adjusted quantile.
**EWMA** (RiskMetrics, $\lambda=0.94$) is used in the backtest:
$\sigma_t^2 = \lambda\sigma_{t-1}^2 + (1-\lambda)r_{t-1}^2$.

### Monte Carlo VaR
Correlated shocks $r = \mu + Lz$ with $LL^\top=\Sigma$ (Cholesky). $z$ is standard normal or
multivariate Student-t (df fitted to the portfolio, scaled to unit variance). Daily
portfolio returns are compounded over $h$ days; VaR/ES are read off the simulated distribution.

### Expected Shortfall (CVaR)
$\text{ES}_\alpha = -\mathbb E[r_p \mid r_p \le -\text{VaR}_\alpha]$ — the average loss in the
worst $(1-\alpha)$ of cases. Sub-additive (coherent), unlike VaR; Basel FRTB uses ES 97.5%.

### Component VaR
Euler allocation of parametric VaR: $\text{CVaR}_i = w_i \cdot z_\alpha (\Sigma w)_i / \sigma_p$;
components sum to total VaR.

### Backtesting
Rolling window of $N$ days → forecast for day $t+1$ only. A *breach* is a realised loss above VaR.
* **Kupiec POF** — LR test that breach rate $= 1-\alpha$ ($\chi^2_1$).
* **Christoffersen** — LR test that a breach today doesn't make one tomorrow more likely ($\chi^2_1$);
  combined conditional coverage is $\chi^2_2$.
* **Basel traffic light** — binomial zones (for 99%/250 days: 0–4 green, 5–9 yellow, 10+ red).

*Educational tool — not investment advice.*
""")
