"""Rolling out-of-sample VaR backtesting and coverage tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from .data import normalise_weights, portfolio_returns
from .risk import fit_t_df, historical_var, simulate_portfolio_returns

BACKTEST_METHODS = ("Historical", "Parametric", "Parametric EWMA", "Monte Carlo")


def rolling_var_forecasts(asset_returns: pd.DataFrame, weights, alpha: float = 0.99,
                          window: int = 250, methods=BACKTEST_METHODS, mc_sims: int = 2_000,
                          mc_dist: str = "normal", ewma_lambda: float = 0.94,
                          seed: int = 7) -> pd.DataFrame:
    """1-day-ahead VaR/ES forecasts using only data strictly before each day.

    Columns: ``Actual`` plus ``<method> VaR`` / ``<method> ES`` (positive loss fractions).
    """
    w = normalise_weights(weights)
    port = portfolio_returns(asset_returns, w)
    out = pd.DataFrame({"Actual": port})
    z = stats.norm.ppf(1 - alpha)
    k_es = stats.norm.pdf(z) / (1 - alpha)
    roll = port.rolling(window)

    if "Historical" in methods:
        out["Historical VaR"] = -roll.quantile(1 - alpha).shift(1)
        out["Historical ES"] = roll.apply(
            lambda x: -x[x <= np.quantile(x, 1 - alpha)].mean(), raw=True).shift(1)
    if "Parametric" in methods:
        # Constant weights: sqrt(w' S w) equals the std of the portfolio series.
        m, s = roll.mean(), roll.std()
        out["Parametric VaR"] = (-(m + z * s)).shift(1)
        out["Parametric ES"] = (s * k_es - m).shift(1)
    if "Parametric EWMA" in methods:
        # RiskMetrics zero-mean EWMA variance, same burn-in as the rolling methods.
        s = np.sqrt(port.pow(2).ewm(alpha=1 - ewma_lambda, adjust=False).mean())
        s.iloc[:window] = np.nan
        out["Parametric EWMA VaR"] = (-z * s).shift(1)
        out["Parametric EWMA ES"] = (s * k_es).shift(1)
    if "Monte Carlo" in methods:
        arr, pvals = asset_returns.to_numpy(), port.to_numpy()
        res = np.full((len(port), 2), np.nan)
        rng = np.random.default_rng(seed)
        for t in range(window, len(port)):
            win = arr[t - window:t]
            df = fit_t_df(pvals[t - window:t]) if mc_dist == "t" else 5.0
            res[t] = historical_var(simulate_portfolio_returns(
                w, win.mean(0), np.cov(win, rowvar=False), 1, mc_sims, mc_dist, df,
                int(rng.integers(1 << 31))), alpha)
        out["Monte Carlo VaR"], out["Monte Carlo ES"] = res.T

    return out.dropna()


def kupiec_pof(n: int, x: int, alpha: float) -> dict:
    """Kupiec (1995) proportion-of-failures likelihood-ratio test."""
    p, phat = 1 - alpha, x / n if n else 0.0
    lr = float(-2 * (xlogy(n - x, 1 - p) + xlogy(x, p) - xlogy(n - x, 1 - phat) - xlogy(x, phat)))
    return {"LR_pof": lr, "p_pof": float(stats.chi2.sf(lr, 1))}


def christoffersen_ind(breaches) -> dict:
    """Christoffersen (1998) independence test on the breach indicator sequence."""
    b = np.asarray(breaches, dtype=int)
    (n00, n01), (n10, n11) = np.bincount(b[:-1] * 2 + b[1:], minlength=4).reshape(2, 2)
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    lr = float(max(-2 * (ll0 - ll1), 0.0))
    return {"LR_ind": lr, "p_ind": float(stats.chi2.sf(lr, 1)), "clustered_breaches": int(n11)}


def basel_traffic_light(x: int, n: int, alpha: float = 0.99) -> str:
    """Basel zones via the binomial CDF (alpha=0.99, n=250: green 0-4, yellow 5-9, red 10+)."""
    cdf = stats.binom.cdf(x, n, 1 - alpha)
    return "Green" if cdf < 0.95 else "Yellow" if cdf < 0.9999 else "Red"


def _methods(fc: pd.DataFrame, methods):
    return methods or [c.removesuffix(" VaR") for c in fc.columns if c.endswith(" VaR")]


def backtest_summary(fc: pd.DataFrame, alpha: float, methods=None) -> pd.DataFrame:
    rows = []
    for m in _methods(fc, methods):
        br = -fc["Actual"] > fc[f"{m} VaR"]
        n, x = len(br), int(br.sum())
        kp, ci = kupiec_pof(n, x, alpha), christoffersen_ind(br)
        rows.append({
            "Method": m, "Days": n, "Expected breaches": round(n * (1 - alpha), 1),
            "Actual breaches": x, "Breach rate": x / n if n else np.nan,
            "Kupiec p-value": kp["p_pof"], "Independence p-value": ci["p_ind"],
            "Cond. coverage p-value": float(stats.chi2.sf(kp["LR_pof"] + ci["LR_ind"], 2)),
            "Basel zone": basel_traffic_light(x, n, alpha),
            "Kupiec verdict": "Pass" if kp["p_pof"] >= 0.05 else "Reject",
        })
    return pd.DataFrame(rows)


def crash_summary(fc: pd.DataFrame, windows: dict[str, tuple[str, str]], alpha: float,
                  value: float = 1.0, methods=None) -> pd.DataFrame:
    """Per crash window and method: breaches, worst loss vs its VaR / ES forecast."""
    rows = []
    for name, (start, end) in windows.items():
        sub = fc.loc[start:end]
        if sub.empty:
            continue
        loss = -sub["Actual"]
        day = loss.idxmax()
        for m in _methods(fc, methods):
            br, var_day = loss > sub[f"{m} VaR"], sub.at[day, f"{m} VaR"]
            rows.append({
                "Episode": name, "Method": m, "Days": len(sub), "Breaches": int(br.sum()),
                "Expected": round(len(sub) * (1 - alpha), 2), "Worst day": day.date(),
                "Worst loss (%)": loss.max(), "VaR that day (%)": var_day,
                "ES that day (%)": sub.at[day, f"{m} ES"],
                "Avg loss on breach days (%)": loss[br].mean() if br.any() else np.nan,
                "Worst loss (₹)": loss.max() * value,
                "Shortfall vs VaR (₹)": (loss.max() - var_day) * value,
            })
    return pd.DataFrame(rows)
