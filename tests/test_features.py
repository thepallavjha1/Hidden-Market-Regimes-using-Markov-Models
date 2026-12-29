"""Feature construction on simulated prices (simulated data is allowed only in tests/)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_config  # noqa: E402
from src.features import build_features  # noqa: E402

CFG = load_config()


def _sim(n=300, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-09-01", periods=n)
    close = 8000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    nifty = pd.DataFrame({"date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
                          "close": close, "turnover": rng.uniform(1e4, 3e4, n)})
    vix = pd.DataFrame({"date": dates, "close": rng.uniform(10, 30, n)})
    return nifty, vix


def test_returns_and_rv():
    nifty, vix = _sim()
    f = build_features(nifty, vix, CFG)
    r = np.log(nifty.close / nifty.close.shift(1)).values
    assert np.allclose(f["r"].values[1:], r[1:])
    t = 100
    for n in (5, 20, 60):
        expect = np.sqrt(252 / n * np.sum(r[t - n + 1:t + 1] ** 2))
        assert np.isclose(f[f"rv{n}"].iloc[t], expect)
    assert np.allclose(f["abs_r"].dropna(), np.abs(f["r"].dropna()))


def test_drawdown_and_turnover():
    nifty, vix = _sim()
    f = build_features(nifty, vix, CFG)
    t = 150
    c = nifty.close.values
    assert np.isclose(f["drawdown"].iloc[t], c[t] / c[t - 59:t + 1].max() - 1)
    tv = nifty.turnover.values
    assert np.isclose(f["turnover_dev"].iloc[t], np.log(tv[t]) - np.log(tv[t - 19:t + 1].mean()))
    assert (f["drawdown"].dropna() <= 0).all()


def test_vix_not_forward_filled():
    nifty, vix = _sim()
    vix = vix.drop(index=[120])
    f = build_features(nifty, vix, CFG)
    assert np.isnan(f["vix"].iloc[120])
    assert np.isnan(f["vix_change"].iloc[120]) and np.isnan(f["vix_change"].iloc[121])
    assert np.isclose(f["vix_change"].iloc[122], f["vix"].iloc[122] - f["vix"].iloc[121])
