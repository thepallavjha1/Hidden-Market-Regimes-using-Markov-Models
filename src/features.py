"""Table 1 features and descriptive statistics.

Every value dated t uses only data up to and including the close of day t.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.data import cfg_path, load_raw


def build_features(nifty: pd.DataFrame, vix: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return a date-indexed frame with all features. Rolling windows are backward-looking."""
    f = cfg["features"]
    df = nifty.set_index("date").sort_index()
    out = pd.DataFrame(index=df.index)
    out["close"] = df["close"]
    out["r"] = np.log(df["close"]).diff()
    out["abs_r"] = out["r"].abs()
    for n in f["rv_windows"]:
        out[f"rv{n}"] = np.sqrt(f["annualisation"] / n * (out["r"] ** 2).rolling(n, min_periods=n).sum())
    out["ln_rv5"] = np.log(out["rv5"])
    w = f["drawdown_window"]
    out["drawdown"] = df["close"] / df["close"].rolling(w, min_periods=w).max() - 1
    tw = f["turnover_window"]
    out["turnover"] = df["turnover"]
    out["turnover_dev"] = np.log(df["turnover"]) - np.log(df["turnover"].rolling(tw, min_periods=tw).mean())
    v = vix.set_index("date")["close"].reindex(out.index)      # no forward fill
    out["vix"] = v
    out["vix_change"] = v.diff()                                 # NaN if either day is missing
    return out


def study_sample(feat: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    return feat.loc[d["study_start"]:d["study_end"]].copy()


def descriptive(feat: pd.DataFrame, cfg: dict) -> dict:
    r = feat["r"].dropna()
    out = {}
    for name, x in [("r", r), ("abs_r", feat["abs_r"]), ("rv5", feat["rv5"]), ("rv20", feat["rv20"]),
                    ("rv60", feat["rv60"]), ("drawdown", feat["drawdown"]), ("vix", feat["vix"]),
                    ("vix_change", feat["vix_change"]), ("turnover_dev", feat["turnover_dev"])]:
        x = x.dropna()
        jb = stats.jarque_bera(x)
        out[name] = {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std()),
                     "skew": float(stats.skew(x)), "kurt": float(stats.kurtosis(x, fisher=False)),
                     "min": float(x.min()), "max": float(x.max()),
                     "jb_stat": float(jb.statistic), "jb_p": float(jb.pvalue)}
    lb = {}
    for name, x in [("r", r), ("r2", r ** 2)]:
        t = acorr_ljungbox(x, lags=[10, 20])
        lb[name] = {str(int(k)): {"stat": float(row.lb_stat), "p": float(row.lb_pvalue)} for k, row in t.iterrows()}
    out["ljung_box"] = lb
    return out


def run(cfg: dict, force: bool = False) -> pd.DataFrame:
    proc = cfg_path(cfg, "processed")
    fpath = proc / "features.parquet"
    dpath = cfg_path(cfg, "results") / "descriptive.json"
    if fpath.exists() and dpath.exists() and not force:
        print("features: loading saved features")
        return pd.read_parquet(fpath)
    nifty, vix = load_raw(cfg)
    feat = build_features(nifty, vix, cfg)
    sample = study_sample(feat, cfg)
    core = ["r", "abs_r", "rv5", "rv20", "rv60", "ln_rv5", "drawdown", "turnover_dev"]
    missing = sample[core].isna().sum()
    if missing.any():
        raise RuntimeError(f"missing values in study sample: {missing[missing > 0].to_dict()}")
    vix_gaps = sample.index[sample[["vix", "vix_change"]].isna().any(axis=1)]
    sample.to_parquet(fpath)
    desc = descriptive(sample, cfg)
    desc["n_days"] = int(len(sample))
    desc["vix_gap_days"] = [str(d.date()) for d in vix_gaps]
    desc["sample"] = [str(sample.index[0].date()), str(sample.index[-1].date())]
    dpath.write_text(json.dumps(desc, indent=2), encoding="utf-8")
    print(f"features: {len(sample)} study days, {len(vix_gaps)} days with missing VIX level/change")
    return sample
