import numpy as np
import pandas as pd
import pytest

from var_engine.backtest import (backtest_summary, basel_traffic_light, christoffersen_ind,
                                 crash_summary, kupiec_pof, rolling_var_forecasts)


@pytest.fixture(scope="module")
def synthetic_assets():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2018-01-01", periods=1500)
    data = rng.normal(0, 0.01, size=(1500, 2))
    return pd.DataFrame(data, index=idx, columns=["X", "Y"])


def test_kupiec_accepts_correct_rate():
    assert kupiec_pof(1000, 10, 0.99)["p_pof"] > 0.9


def test_kupiec_rejects_too_many_breaches():
    assert kupiec_pof(1000, 35, 0.99)["p_pof"] < 0.001


def test_kupiec_handles_zero_breaches():
    out = kupiec_pof(250, 0, 0.99)
    assert np.isfinite(out["LR_pof"])


def test_christoffersen_detects_clustering():
    independent = np.zeros(1000, dtype=int)
    independent[::100] = 1
    clustered = np.zeros(1000, dtype=int)
    clustered[500:510] = 1
    assert christoffersen_ind(independent)["p_ind"] > 0.05
    assert christoffersen_ind(clustered)["p_ind"] < 0.001


def test_basel_zones():
    assert basel_traffic_light(4, 250) == "Green"
    assert basel_traffic_light(5, 250) == "Yellow"
    assert basel_traffic_light(9, 250) == "Yellow"
    assert basel_traffic_light(10, 250) == "Red"


def test_rolling_forecasts_are_out_of_sample_and_calibrated(synthetic_assets):
    fc = rolling_var_forecasts(synthetic_assets, [0.5, 0.5], alpha=0.95, window=250,
                               mc_sims=1000)
    assert fc.index[0] > synthetic_assets.index[249]
    summ = backtest_summary(fc, 0.95)
    assert set(summ["Method"]) == {"Historical", "Parametric", "Parametric EWMA", "Monte Carlo"}
    for rate in summ["Breach rate"]:
        assert 0.03 < rate < 0.075


def test_forecast_does_not_use_same_day_return(synthetic_assets):
    """Inject a huge loss on one day; that day's forecast must not react to it."""
    shocked = synthetic_assets.copy()
    day = shocked.index[800]
    shocked.loc[day] = -0.5
    a = rolling_var_forecasts(synthetic_assets, [0.5, 0.5], 0.99, methods=("Parametric",))
    b = rolling_var_forecasts(shocked, [0.5, 0.5], 0.99, methods=("Parametric",))
    assert a.loc[day, "Parametric VaR"] == pytest.approx(b.loc[day, "Parametric VaR"])
    nxt = shocked.index[801]
    assert b.loc[nxt, "Parametric VaR"] > a.loc[nxt, "Parametric VaR"]


def test_crash_summary(synthetic_assets):
    fc = rolling_var_forecasts(synthetic_assets, [0.5, 0.5], 0.99, methods=("Historical",))
    out = crash_summary(fc, {"test": ("2020-01-01", "2020-03-31"),
                             "outside": ("1990-01-01", "1990-02-01")}, 0.99)
    assert list(out["Episode"].unique()) == ["test"]
