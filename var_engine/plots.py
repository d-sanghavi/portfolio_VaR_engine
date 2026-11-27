"""Plotly figures. Colours use a fixed CVD-validated categorical order; each method keeps its
colour everywhere."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
METHOD_COLORS = dict(zip(["Historical", "Parametric", "Parametric EWMA", "Monte Carlo"], SERIES))
METHOD_DASH = {"Historical": "solid", "Parametric": "dash", "Parametric EWMA": "dot",
               "Monte Carlo": "dashdot"}
MUTED, CRITICAL = "#898781", "#d03b3b"
SEQ = {"95%": "#86b6ef", "99%": "#1c5cab"}  # ordinal pair
DIVERGING = [[0.0, "#e34948"], [0.5, "#f0efec"], [1.0, "#2a78d6"]]


def _layout(fig: go.Figure, title: str, height: int = 420, ytitle: str = "", xtitle: str = "",
            pct_y: bool = False, pct_x: bool = False, hover: str = "closest") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=16)), height=height,
        margin=dict(l=10, r=10, t=50, b=10), hovermode=hover,
        legend=dict(orientation="h", yanchor="top", y=-0.2 if xtitle else -0.12, x=0),
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif'))
    fig.update_xaxes(title=xtitle, showgrid=False, tickformat=".1%" if pct_x else None)
    fig.update_yaxes(title=ytitle, zeroline=False, tickformat=".1%" if pct_y else None)
    return fig


def _legend_line(fig: go.Figure, name: str, color: str, dash: str = "solid"):
    """Legend entry for a vertical reference line (add_vline has no legend)."""
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name,
                             line=dict(color=color, width=2, dash=dash)))


def normalised_prices(prices: pd.DataFrame, port_returns: pd.Series) -> go.Figure:
    """Stocks recessive in grey; the portfolio is the one highlighted line."""
    norm = prices / prices.iloc[0] * 100
    fig = go.Figure([go.Scatter(x=norm.index, y=norm[c], name=c.removesuffix(".NS"),
                                line=dict(color=MUTED, width=1), opacity=0.45,
                                hovertemplate="%{y:.1f}", showlegend=False) for c in norm])
    growth = pd.concat([pd.Series([100.0], index=prices.index[:1]), (1 + port_returns).cumprod() * 100])
    fig.add_trace(go.Scatter(x=growth.index, y=growth, name="Portfolio",
                             line=dict(color=SERIES[0], width=2.5), hovertemplate="%{y:.1f}"))
    fig.add_hline(y=100, line=dict(color=MUTED, width=1))
    return _layout(fig, "Growth of ₹100 — portfolio (blue) vs. its stocks (grey)", 440, "Value (₹)")


def drawdown(port_returns: pd.Series) -> go.Figure:
    wealth = (1 + port_returns).cumprod()
    dd = wealth / wealth.cummax() - 1
    fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", name="Drawdown",
                               line=dict(color=SERIES[0], width=1.5),
                               fillcolor="rgba(42,120,214,0.18)", hovertemplate="%{y:.1%}"))
    return _layout(fig, f"Portfolio drawdown (max {dd.min():.1%})", 300, pct_y=True, hover="x unified")


def return_histogram(sample: pd.Series, table: pd.DataFrame, alpha: float,
                     horizon: int) -> go.Figure:
    fig = go.Figure(go.Histogram(x=sample, nbinsx=120, name="Observed returns", opacity=0.6,
                                 marker=dict(color=MUTED),
                                 hovertemplate="%{x:.2%}: %{y} days<extra></extra>"))
    for _, row in table[np.isclose(table["alpha"], alpha)].iterrows():
        m, color, dash = row["Method"], METHOD_COLORS[row["Method"]], METHOD_DASH[row["Method"]]
        fig.add_vline(x=-row["VaR (%)"], line=dict(color=color, width=2, dash=dash))
        _legend_line(fig, f"{m} VaR {-row['VaR (%)']:.2%}", color, dash)
    fig.update_layout(bargap=0.02)
    return _layout(fig, f"Distribution of {horizon}-day portfolio returns with {alpha:.0%} VaR",
                   420, "Days", "Return", pct_x=True)


def correlation_heatmap(asset_returns: pd.DataFrame) -> go.Figure:
    c = asset_returns.corr()
    labels = [t.removesuffix(".NS") for t in c.columns]
    fig = go.Figure(go.Heatmap(z=c.values, x=labels, y=labels, zmin=-1, zmax=1,
                               colorscale=DIVERGING, xgap=2, ygap=2,
                               text=np.round(c.values, 2), texttemplate="%{text}",
                               hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
    fig = _layout(fig, "Return correlation", 460)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def var_es_bars(table: pd.DataFrame, value: float) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=("Value-at-Risk", "Expected Shortfall (CVaR)"))
    for i, metric in enumerate(["VaR", "ES"], start=1):
        for conf, color in SEQ.items():
            sub = table[table["Confidence"] == conf]
            fig.add_trace(go.Bar(
                x=sub["Method"], y=sub[f"{metric} (₹)"], name=conf, marker_color=color,
                legendgroup=conf, showlegend=i == 1, textposition="outside",
                text=[f"{v:.2%}" for v in sub[f"{metric} (%)"]], customdata=sub[f"{metric} (%)"],
                hovertemplate=f"{metric} {conf} %{{x}}: ₹%{{y:,.0f}} (%{{customdata:.2%}})<extra></extra>",
            ), row=1, col=i)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig = _layout(fig, f"Loss estimates on a ₹{value:,.0f} portfolio", 420, "Loss (₹)")
    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
    return fig


def mc_distribution(sims: np.ndarray, table: pd.DataFrame, horizon: int) -> go.Figure:
    fig = go.Figure(go.Histogram(x=sims, nbinsx=150, name="Simulated returns", opacity=0.6,
                                 marker=dict(color=MUTED),
                                 hovertemplate="%{x:.2%}: %{y}<extra></extra>"))
    for _, row in table[table["Method"] == "Monte Carlo"].iterrows():
        color, conf = SEQ[row["Confidence"]], row["Confidence"]
        for metric, dash in (("VaR", "solid"), ("ES", "dot")):
            fig.add_vline(x=-row[f"{metric} (%)"], line=dict(color=color, width=2, dash=dash))
            _legend_line(fig, f"{metric} {conf}: {-row[f'{metric} (%)']:.2%}", color, dash)
    return _layout(fig, f"Monte Carlo: {len(sims):,} simulated {horizon}-day portfolio returns",
                   420, "Simulations", "Return", pct_x=True)


def component_bars(comp: pd.DataFrame) -> go.Figure:
    comp = comp.sort_values("Contribution")
    fig = go.Figure(go.Bar(x=comp["Contribution"], y=[t.removesuffix(".NS") for t in comp.index],
                           orientation="h", marker_color=SERIES[0], textposition="outside",
                           text=[f"{v:.1%}" for v in comp["Contribution"]], customdata=comp["Weight"],
                           hovertemplate="%{y}: %{x:.1%} of VaR (weight %{customdata:.1%})<extra></extra>"))
    fig = _layout(fig, "Share of portfolio VaR by stock (parametric, Euler allocation)",
                  max(300, 32 * len(comp) + 100))
    fig.update_xaxes(tickformat=".0%", showgrid=True, range=[0, comp["Contribution"].max() * 1.2])
    return fig


def backtest_chart(fc: pd.DataFrame, methods: list[str], alpha: float, title: str | None = None,
                   height: int = 480, shade: dict | None = None) -> go.Figure:
    """Realised losses vs. VaR lines; breach markers are for the first method."""
    fig = go.Figure(go.Bar(x=fc.index, y=-fc["Actual"], name="Realised daily loss",
                           marker_color=MUTED, opacity=0.55, hovertemplate="%{y:.2%}"))
    for m in methods:
        fig.add_trace(go.Scatter(x=fc.index, y=fc[f"{m} VaR"], name=f"{m} VaR",
                                 line=dict(color=METHOD_COLORS[m], width=2, dash=METHOD_DASH[m]),
                                 hovertemplate="%{y:.2%}"))
    if methods:
        br = fc[-fc["Actual"] > fc[f"{methods[0]} VaR"]]
        fig.add_trace(go.Scatter(x=br.index, y=-br["Actual"], mode="markers",
                                 name=f"Breach of {methods[0]} VaR ({len(br)})",
                                 marker=dict(symbol="x", size=9, color=CRITICAL),
                                 hovertemplate="breach %{y:.2%}"))
    for i, (name, (s, e)) in enumerate((shade or {}).items()):  # alternate rows so labels don't collide
        fig.add_vrect(x0=s, x1=e, fillcolor=MUTED, opacity=0.12, line_width=0,
                      annotation_text=name, annotation_position="top left", annotation_font_size=10,
                      annotation_yshift=-14 * (i % 2))
    fig.update_layout(bargap=0)
    return _layout(fig, title or f"Rolling 1-day {alpha:.0%} VaR forecasts vs. realised losses",
                   height, "Loss (positive = money lost)", pct_y=True, hover="x unified")
