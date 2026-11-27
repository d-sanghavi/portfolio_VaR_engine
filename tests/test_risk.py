import numpy as np
import pandas as pd
import pytest
from scipy import stats

from var_engine.risk import (component_var, compute_all, historical_var, monte_carlo_var,
                             parametric_var)

SIGMA = 0.01


@pytest.fixture(scope="module")
def normal_assets():
    rng = np.random.default_rng(0)
    corr = np.array([[1, 0.5, 0.3], [0.5, 1, 0.4], [0.3, 0.4, 1]])
    vols = np.array([0.012, 0.015, 0.010])
    cov = np.outer(vols, vols) * corr
    data = rng.multivariate_normal(np.zeros(3), cov, size=200_000)
    return pd.DataFrame(data, columns=list("ABC")), cov


def test_parametric_closed_form():
    r = parametric_var([1.0], [0.0], [[SIGMA**2]], 0.99)
    assert r.var == pytest.approx(2.326348 * SIGMA, rel=1e-5)
    assert r.es == pytest.approx(SIGMA * stats.norm.pdf(2.326348) / 0.01, rel=1e-4)


def test_parametric_horizon_scaling():
    one = parametric_var([1.0], [0.0], [[SIGMA**2]], 0.95, horizon=1)
    ten = parametric_var([1.0], [0.0], [[SIGMA**2]], 0.95, horizon=10)
    assert ten.var == pytest.approx(one.var * np.sqrt(10))


def test_cornish_fisher_reduces_to_normal_without_skew_kurtosis():
    a = parametric_var([1.0], [0.0], [[SIGMA**2]], 0.99)
    b = parametric_var([1.0], [0.0], [[SIGMA**2]], 0.99, cornish_fisher=True)
    assert b.var == pytest.approx(a.var, rel=1e-6)
    assert b.es == pytest.approx(a.es, rel=1e-2)


def test_cornish_fisher_fat_tails_increase_99_var():
    a = parametric_var([1.0], [0.0], [[SIGMA**2]], 0.99)
    b = parametric_var([1.0], [0.0], [[SIGMA**2]], 0.99, skew=-0.5, exkurt=4,
                       cornish_fisher=True)
    assert b.var > a.var


def test_historical_matches_normal_quantile():
    rng = np.random.default_rng(1)
    r = rng.normal(0, SIGMA, 500_000)
    res = historical_var(r, 0.99)
    assert res.var == pytest.approx(2.326348 * SIGMA, rel=0.02)
    assert res.es > res.var


def test_three_methods_agree_on_normal_data(normal_assets):
    rets, cov = normal_assets
    table, sims = compute_all(rets, [0.4, 0.3, 0.3], n_sims=200_000, value=1e6)
    assert len(table) == 6 and len(sims) == 200_000
    for conf, grp in table.groupby("Confidence"):
        v = grp.set_index("Method")["VaR (%)"]
        assert v.max() / v.min() < 1.05, conf
    t = table.set_index(["Method", "Confidence"])
    for m in ("Historical", "Parametric", "Monte Carlo"):
        assert t.loc[(m, "99%"), "VaR (%)"] > t.loc[(m, "95%"), "VaR (%)"]
        assert (t.loc[m, "ES (%)"] > t.loc[m, "VaR (%)"]).all()


def test_mc_student_t_fatter_than_normal(normal_assets):
    _, cov = normal_assets
    w = [1 / 3] * 3
    n = monte_carlo_var(w, np.zeros(3), cov, 0.99, n_sims=200_000, dist="normal")
    t = monte_carlo_var(w, np.zeros(3), cov, 0.99, n_sims=200_000, dist="t", df=4)
    assert t.es > n.es


def test_component_var_sums_to_total(normal_assets):
    _, cov = normal_assets
    w = np.array([0.5, 0.3, 0.2])
    comp = component_var(w, cov, 0.99, tickers=list("ABC"))
    total = parametric_var(w, np.zeros(3), cov, 0.99).var
    assert comp["Component VaR (%)"].sum() == pytest.approx(total)
    assert comp["Contribution"].sum() == pytest.approx(1.0)
