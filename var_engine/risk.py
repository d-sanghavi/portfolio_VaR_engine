"""Value-at-Risk and Expected Shortfall estimators.

``alpha`` is the confidence level (0.95 / 0.99). VaR and ES are positive loss fractions of
portfolio value; ``horizon`` is in trading days; portfolios are constant-weight.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from .data import horizon_returns, normalise_weights, portfolio_returns


class RiskResult(NamedTuple):
    var: float
    es: float


def historical_var(returns, alpha: float) -> RiskResult:
    """Empirical VaR and ES of a return sample."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    q = np.quantile(r, 1 - alpha)
    return RiskResult(-q, -r[r <= q].mean())


def _cornish_fisher_z(z, skew: float, exkurt: float):
    return (z + (z**2 - 1) * skew / 6 + (z**3 - 3 * z) * exkurt / 24
            - (2 * z**3 - 5 * z) * skew**2 / 36)


def parametric_var(weights, mu, cov, alpha: float, horizon: int = 1, skew: float = 0.0,
                   exkurt: float = 0.0, cornish_fisher: bool = False) -> RiskResult:
    """Variance-covariance VaR/ES from daily mu and cov; optional Cornish-Fisher quantile."""
    w = normalise_weights(weights)
    mu_p = float(w @ np.asarray(mu, dtype=float)) * horizon
    sigma_p = float(np.sqrt(w @ np.asarray(cov, dtype=float) @ w * horizon))
    z = stats.norm.ppf(1 - alpha)
    if not cornish_fisher:
        return RiskResult(-(mu_p + z * sigma_p), sigma_p * stats.norm.pdf(z) / (1 - alpha) - mu_p)
    # Moments of an h-day sum of iid returns; ES = mean of adjusted quantiles over the tail.
    s, k = skew / np.sqrt(horizon), exkurt / horizon
    tail = _cornish_fisher_z(stats.norm.ppf(np.linspace(1e-6, 1 - alpha, 2000)), s, k)
    return RiskResult(-(mu_p + _cornish_fisher_z(z, s, k) * sigma_p), -(mu_p + tail.mean() * sigma_p))


def _safe_cholesky(cov) -> np.ndarray:
    cov = np.asarray(cov, dtype=float)
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(cov)
        return np.linalg.cholesky(vecs @ np.diag(np.clip(vals, 1e-12, None)) @ vecs.T)


def fit_t_df(returns) -> float:
    """Student-t degrees of freedom fitted to a return series, clipped to [2.5, 100]."""
    return float(np.clip(stats.t.fit(np.asarray(returns, dtype=float))[0], 2.5, 100.0))


def simulate_portfolio_returns(weights, mu, cov, horizon: int = 1, n_sims: int = 10_000,
                               dist: str = "normal", df: float = 5.0,
                               seed: int | None = 42) -> np.ndarray:
    """Simulated h-day portfolio returns from correlated normal or unit-variance t shocks."""
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal' or 't'")
    rng = np.random.default_rng(seed)
    w = normalise_weights(weights)
    z = rng.standard_normal((n_sims, horizon, len(w)))
    if dist == "t":
        z *= np.sqrt((df - 2) / rng.chisquare(df, size=(n_sims, horizon, 1)))
    port_daily = (np.asarray(mu, dtype=float) + z @ _safe_cholesky(cov).T) @ w
    return np.prod(1 + port_daily, axis=1) - 1


def monte_carlo_var(weights, mu, cov, alpha: float, horizon: int = 1, n_sims: int = 10_000,
                    dist: str = "normal", df: float = 5.0, seed: int | None = 42,
                    sims: np.ndarray | None = None) -> RiskResult:
    if sims is None:
        sims = simulate_portfolio_returns(weights, mu, cov, horizon, n_sims, dist, df, seed)
    return historical_var(sims, alpha)


def component_var(weights, cov, alpha: float, tickers=None, value: float = 1.0,
                  horizon: int = 1) -> pd.DataFrame:
    """Parametric (zero-mean) marginal and component VaR - Euler allocation."""
    w = normalise_weights(weights)
    cov = np.asarray(cov, dtype=float) * horizon
    marginal = -stats.norm.ppf(1 - alpha) * (cov @ w) / np.sqrt(w @ cov @ w)
    component = w * marginal
    return pd.DataFrame({
        "Weight": w, "Marginal VaR": marginal, "Component VaR (%)": component,
        "Component VaR (₹)": component * value, "Contribution": component / component.sum(),
    }, index=tickers).sort_values("Contribution", ascending=False)


def compute_all(asset_returns: pd.DataFrame, weights, alphas=(0.95, 0.99), horizon: int = 1,
                value: float = 1.0, n_sims: int = 10_000, dist: str = "normal",
                cornish_fisher: bool = False, seed: int | None = 42):
    """All methods x confidence levels -> (tidy table, Monte Carlo h-day return sample)."""
    w = normalise_weights(weights)
    mu, cov = asset_returns.mean().to_numpy(), asset_returns.cov().to_numpy()
    port = portfolio_returns(asset_returns, w)
    hist_sample = horizon_returns(port, horizon)
    df = fit_t_df(port) if dist == "t" else 5.0
    sims = simulate_portfolio_returns(w, mu, cov, horizon, n_sims, dist, df, seed)

    rows = []
    for a in alphas:
        for m, r in {
            "Historical": historical_var(hist_sample, a),
            "Parametric": parametric_var(w, mu, cov, a, horizon, stats.skew(port),
                                         stats.kurtosis(port), cornish_fisher),
            "Monte Carlo": historical_var(sims, a),
        }.items():
            rows.append({"Method": m, "Confidence": f"{a:.0%}", "alpha": a,
                         "VaR (%)": r.var, "ES (%)": r.es,
                         "VaR (₹)": r.var * value, "ES (₹)": r.es * value})
    return pd.DataFrame(rows), sims
