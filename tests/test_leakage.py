"""Leakage and purging checks on simulated data (checks 6-7)."""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import forecasting as F  # noqa: E402
from src import identification as I  # noqa: E402
from src.data import load_config  # noqa: E402
from src.features import build_features, study_sample  # noqa: E402


def small_cfg():
    cfg = copy.deepcopy(load_config())
    cfg["stage1"]["n_starts"] = 2
    cfg["stage1"]["em_max_iter"] = 100
    cfg["stage2"]["logistic_C"] = [0.1, 1]
    cfg["stage2"]["xgb_grid"] = {"max_depth": [2], "learning_rate": [0.1], "n_estimators": [50], "min_child_weight": [5]}
    cfg["stage2"]["min_positives"] = 3
    cfg["rolling"]["last_test"] = "2019Q2"
    cfg["n_jobs"] = 1
    return cfg


def sim_raw(seed=0, end="2019-12-31"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-09-01", end)
    n = len(dates)
    P = np.array([[0.98, 0.02], [0.06, 0.94]])
    s = np.zeros(n, int)
    for t in range(1, n):
        s[t] = rng.choice(2, p=P[s[t - 1]])
    r = np.array([0.0004, -0.001])[s] + np.array([0.008, 0.022])[s] * rng.normal(size=n)
    close = 8000 * np.exp(np.cumsum(r))
    nifty = pd.DataFrame({"date": dates, "open": close, "high": close * 1.005, "low": close * 0.995, "close": close,
                          "turnover": np.exp(10 + 0.3 * s + 0.2 * rng.normal(size=n))})
    vix = pd.DataFrame({"date": dates, "close": 12 + 10 * s + rng.normal(0, 1, n)})
    return nifty, vix


def alter_after(nifty, vix, t, seed=99):
    rng = np.random.default_rng(seed)
    n2, v2 = nifty.copy(), vix.copy()
    m = n2.date > t
    f = np.exp(np.cumsum(rng.normal(0, 0.05, m.sum())))
    for c in ("open", "high", "low", "close"):
        n2.loc[m, c] = n2.loc[m, c] * f
    n2.loc[m, "turnover"] *= rng.uniform(0.2, 5, m.sum())
    v2.loc[v2.date > t, "close"] = rng.uniform(5, 80, (v2.date > t).sum())
    return n2, v2


def pipeline(nifty, vix, cfg):
    feat = study_sample(build_features(nifty, vix, cfg), cfg)
    blk = I.make_blocks(feat.index, cfg, cfg["rolling"]["train_years"], False)[0]
    spec = I.default_spec(cfg, 2)
    b = I.run_block(0, blk, feat, spec, cfg)
    out = F.run_block(b["frame"], feat, F.default_target(cfg), cfg, cfg["seed"])
    return feat, b["frame"], out["pred"], blk


@pytest.fixture(scope="module")
def runs():
    cfg = small_cfg()
    nifty, vix = sim_raw()
    base = pipeline(nifty, vix, cfg)
    test_days = base[3]["test"]
    t = test_days[len(test_days) // 2]
    alt = pipeline(*alter_after(nifty, vix, t), cfg)
    return cfg, base, alt, t


def test_features_unchanged_before_t(runs):
    _, base, alt, t = runs
    a, b = base[0].loc[:t], alt[0].loc[:t]
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(base[0]["r"].loc[t:].values[1:], alt[0]["r"].loc[t:].values[1:])


def test_filtered_probabilities_unchanged_before_t(runs):
    _, base, alt, t = runs
    fa, fb = base[1].set_index("date").loc[:t], alt[1].set_index("date").loc[:t]
    cols = [c for c in fa.columns if c.startswith(("p_", "lab_", "q", "ls_"))]
    pd.testing.assert_frame_equal(fa[cols], fb[cols])


def test_predictions_unchanged_before_t(runs):
    _, base, alt, t = runs
    pa = base[2][base[2].date <= t].drop(columns=["y"]).reset_index(drop=True)
    pb = alt[2][alt[2].date <= t].drop(columns=["y"]).reset_index(drop=True)
    assert len(pa) > 0
    pd.testing.assert_frame_equal(pa, pb)


@pytest.mark.parametrize("h,d", [(5, 1), (10, 1), (20, 1), (5, 3)])
def test_purging(runs, h, d):
    """No training label may depend on a day inside the test block."""
    cfg, base, _, _ = runs
    feat, frame, _, blk = base
    target = {"source": "hmm", "h": h, "min_duration": d}
    train, test, _ = F.block_dataset(frame, feat, target, cfg)
    pos = feat.index.get_indexer(train["date"])
    first_test = feat.index.get_loc(blk["test"][0])
    # label of day t uses H on days t+1 .. t+h+d-1
    assert pos.max() + h + d - 1 < first_test
    # and the same purge holds between inner folds
    for tr, va in F._inner_folds(train, feat.index, cfg["stage2"]["inner_folds"], h + d - 1):
        if len(tr):
            assert pos[tr].max() + h + d - 1 < pos[va[0]]


def test_model_free_target_uses_training_quantile_only(runs):
    cfg, base, _, _ = runs
    feat, frame, _, _ = base
    tgt = {"source": "model_free", "h": 5, "min_duration": 1}
    H1 = F.high_state(frame, feat, tgt, cfg)
    feat2 = feat.copy()
    test_mask = frame["segment"].values != "train"
    feat2.loc[frame.loc[test_mask, "date"], "rv5"] *= 10       # change only post-training data
    H2 = F.high_state(frame, feat2, tgt, cfg)
    tr = frame["segment"].values == "train"
    assert np.array_equal(H1[tr], H2[tr])
