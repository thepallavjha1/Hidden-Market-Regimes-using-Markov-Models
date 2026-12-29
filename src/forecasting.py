"""Stage 2: target construction, benchmarks, learners and the H3 test."""
from __future__ import annotations

import json
import pickle
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src import evaluation as E
from src.data import cfg_path

MODELS = ["base", "logit_rv", "hmm_implied", "logit_F0", "logit_F1", "xgb_F0", "xgb_F1"]


def default_target(cfg: dict) -> dict:
    return {"source": "hmm", "h": cfg["stage2"]["horizon"], "min_duration": 1}


# ============================================================================ target
def high_state(frame: pd.DataFrame, feat: pd.DataFrame, target: dict, cfg: dict) -> np.ndarray:
    """H_t for every row of a block frame, using only this block's information.
    hmm: filtered probability of regime K above 0.5 (block parameters).
    model_free: RV5 above the given percentile of its training-window distribution."""
    if target["source"] == "hmm":
        return (frame["p_hmm"].values > cfg["stage2"]["prob_threshold"]).astype(int)
    rv5 = feat["rv5"].reindex(frame["date"]).values
    thr = np.quantile(rv5[frame["segment"].values == "train"], cfg["robustness"]["model_free_percentile"])
    return (rv5 > thr).astype(int)


def entry_labels(H: np.ndarray, h: int, d: int) -> np.ndarray:
    """y_t = 1 if the high state starts a run of at least d days at some t+k, 1 <= k <= h.
    NaN where the label would need data beyond the end of H."""
    n = len(H)
    y = np.full(n, np.nan)
    # ok[j] = 1 if H[j..j+d-1] are all 1
    ok = np.zeros(n, bool)
    for j in range(n - d + 1):
        ok[j] = H[j:j + d].all()
    for t in range(n):
        if t + h + d - 1 >= n:
            break
        y[t] = float(ok[t + 1:t + h + 1].any())
    return y


def block_dataset(frame: pd.DataFrame, feat: pd.DataFrame, target: dict, cfg: dict):
    """Return (train, test) frames for one block with features, label and at-risk filter.
    The last ``h + d - 1`` days of the training window are purged."""
    s2 = cfg["stage2"]
    f = frame.reset_index(drop=True)
    h, d = target["h"], target["min_duration"]
    purge = h + d - 1
    H = high_state(f, feat, target, cfg)
    y = entry_labels(H, h, d)
    cols = s2["features_F0"] + s2["features_F1_extra"]
    X = feat.reindex(f["date"]).reset_index(drop=True)
    X["p_high"] = f["p_hmm"].values
    df = pd.concat([f[["date", "segment", "block"]], X[[c for c in cols if c != "p_high"]], X[["p_high"]]], axis=1)
    df["H"], df["y"], df[f"q"] = H, y, f[f"q{h}"].values
    seg = f["segment"].values
    last_train = np.where(seg == "train")[0].max()
    keep = (df["H"] == 0) & df["y"].notna() & df[cols].notna().all(axis=1)
    train = df[keep & (seg == "train") & (np.arange(len(df)) <= last_train - purge)]
    test = df[keep & (seg == "test")]
    n_vix_dropped = int(((df["H"] == 0) & df["y"].notna() & (seg == "test") & df[cols].isna().any(axis=1)).sum())
    # entries in the test block (H switches from 0 to 1), counting only runs of length >= d
    ent = []
    for i in np.where(seg == "test")[0]:
        if i > 0 and H[i] == 1 and H[i - 1] == 0 and i + d - 1 < len(H) and H[i:i + d].all():
            ent.append(f["date"].iloc[i])
    return train.reset_index(drop=True), test.reset_index(drop=True), {"entries": ent, "vix_dropped": n_vix_dropped}


# ============================================================================ learners
def _inner_folds(train: pd.DataFrame, feat_index: pd.DatetimeIndex, k: int, purge: int):
    """k time-ordered folds: train on all earlier chunks (purged), validate on the next chunk."""
    n = len(train)
    edges = np.linspace(0, n, k + 2).astype(int)
    pos = feat_index.get_indexer(train["date"])
    for i in range(1, k + 1):
        va = np.arange(edges[i], edges[i + 1])
        if len(va) == 0:
            continue
        first_va = pos[va[0]]
        tr = np.where((np.arange(n) < edges[i]) & (pos <= first_va - 1 - purge))[0]
        yield tr, va


class _Const:
    def __init__(self, p):
        self.p = float(p)

    def predict_proba(self, X):
        return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])


class _ScaledLogit:
    """L2 logistic regression with standardisation fitted on the training data only."""

    def __init__(self, C, seed):
        self.C, self.seed = C, seed

    def fit(self, X, y):
        if len(np.unique(y)) < 2:
            self.m = _Const(np.mean(y))
            return self
        self.mu, self.sd = X.mean(axis=0), X.std(axis=0)
        self.sd[self.sd == 0] = 1
        self.m = LogisticRegression(C=self.C, l1_ratio=0, solver="lbfgs", max_iter=5000, random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m.fit((X - self.mu) / self.sd, y)
        return self

    def predict(self, X):
        if isinstance(self.m, _Const):
            return self.m.predict_proba(X)[:, 1]
        return self.m.predict_proba((X - self.mu) / self.sd)[:, 1]


class _XGB:
    def __init__(self, params, seed):
        self.params, self.seed = params, seed

    def fit(self, X, y):
        from xgboost import XGBClassifier

        if len(np.unique(y)) < 2:
            self.m = _Const(np.mean(y))
            return self
        self.m = XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_jobs=1,
                               random_state=self.seed, tree_method="hist", **self.params)
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]

    def gain(self, names):
        if isinstance(self.m, _Const):
            return {n: 0.0 for n in names}
        g = self.m.get_booster().get_score(importance_type="gain")
        return {n: float(g.get(f"f{i}", 0.0)) for i, n in enumerate(names)}


def _grid(kind: str, cfg: dict):
    s2 = cfg["stage2"]
    if kind == "logit":
        return [{"C": c} for c in s2["logistic_C"]]
    g = s2["xgb_grid"]
    keys = list(g)
    return [{**dict(zip(keys, v)), **s2["xgb_fixed"]} for v in product(*[g[k] for k in keys])]


def _make(kind: str, hp: dict, seed: int):
    return _ScaledLogit(hp["C"], seed) if kind == "logit" else _XGB(hp, seed)


def tune_fit_predict(kind: str, cols: list[str], train: pd.DataFrame, test: pd.DataFrame,
                     feat_index: pd.DatetimeIndex, purge: int, cfg: dict, seed: int) -> dict:
    """Tune on inner folds by log loss, choose the F1 threshold on pooled inner predictions,
    refit on the whole (purged) training set and predict the test block."""
    Xtr, ytr = train[cols].values.astype(float), train["y"].values.astype(int)
    Xte = test[cols].values.astype(float)
    folds = list(_inner_folds(train, feat_index, cfg["stage2"]["inner_folds"], purge))
    best = None
    for hp in _grid(kind, cfg):
        losses, pooled_p, pooled_y = [], [], []
        for tr, va in folds:
            if len(tr) == 0:
                continue
            p = _make(kind, hp, seed).fit(Xtr[tr], ytr[tr]).predict(Xtr[va])
            p = np.clip(p, 1e-6, 1 - 1e-6)
            losses.append(log_loss(ytr[va], p, labels=[0, 1]))
            pooled_p.append(p)
            pooled_y.append(ytr[va])
        score = np.mean(losses) if losses else np.inf
        if best is None or score < best[0]:
            best = (score, hp, pooled_p, pooled_y)
    _, hp, pp, py = best
    thr = E.best_f1_threshold(np.concatenate(pp), np.concatenate(py)) if pp else np.inf
    m = _make(kind, hp, seed).fit(Xtr, ytr)
    out = {"pred": m.predict(Xte), "threshold": thr, "hp": hp, "inner_logloss": float(best[0])}
    if kind == "xgb":
        out["gain"] = m.gain(cols)
    return out


def run_block(frame: pd.DataFrame, feat: pd.DataFrame, target: dict, cfg: dict, seed: int) -> dict:
    s2 = cfg["stage2"]
    train, test, info = block_dataset(frame, feat, target, cfg)
    purge = target["h"] + target["min_duration"] - 1
    F0 = s2["features_F0"]
    F1 = F0 + s2["features_F1_extra"]
    rate = float(train["y"].mean()) if len(train) else np.nan
    res = test[["date", "block", "y"]].copy()
    meta = {"block": str(frame["block"].iloc[0]), "n_train": int(len(train)), "n_pos_train": int(train["y"].sum()),
            "train_rate": rate, "n_test": int(len(test)), "entries": [str(e.date()) for e in info["entries"]],
            "vix_dropped": info["vix_dropped"], "thresholds": {}, "hp": {}, "gain": {}}
    res["base"] = rate
    res["hmm_implied"] = test["q"].values
    meta["thresholds"]["base"] = np.inf
    meta["thresholds"]["hmm_implied"] = E.best_f1_threshold(train["q"].values, train["y"].values) if len(train) else np.inf
    meta["fallback"] = bool(train["y"].sum() < s2["min_positives"])
    specs = {"logit_rv": ("logit", s2["benchmark_rv_features"]), "logit_F0": ("logit", F0),
             "logit_F1": ("logit", F1), "xgb_F0": ("xgb", F0), "xgb_F1": ("xgb", F1)}
    for name, (kind, cols) in specs.items():
        if meta["fallback"] or len(test) == 0:
            res[name] = rate
            meta["thresholds"][name] = np.inf
            continue
        o = tune_fit_predict(kind, cols, train, test, feat.index, purge, cfg, seed)
        res[name] = o["pred"]
        meta["thresholds"][name] = o["threshold"]
        meta["hp"][name] = o["hp"]
        if "gain" in o:
            meta["gain"][name] = o["gain"]
    for m in MODELS:
        res[f"alarm_{m}"] = res[m].values >= meta["thresholds"][m]
    return {"pred": res, "meta": meta}


def run_all(blocks: dict, feat: pd.DataFrame, target: dict, cfg: dict, cache: Path | None = None) -> dict:
    done = {}
    if cache is not None and cache.exists():
        done = pickle.loads(cache.read_bytes())
    names = [n for n in blocks if n not in done]
    print(f"stage 2: {len(names)} of {len(blocks)} blocks to fit (target {target})", flush=True)
    # Each block's seed depends only on its position in the full block list (j mod 8, as in an
    # uninterrupted run), so a resumed run gives exactly the same results.
    pos = {n: j for j, n in enumerate(blocks)}
    for k in range(0, len(names), 8):
        part = names[k:k + 8]
        out = Parallel(n_jobs=cfg["n_jobs"])(
            delayed(run_block)(blocks[n]["frame"], feat, target, cfg, cfg["seed"] + 17 * (pos[n] % 8))
            for n in part)
        for n, o in zip(part, out):
            done[n] = o
            print(f"  block {n}: {o['meta']['n_test']} test days at risk, {o['meta']['n_pos_train']} training positives",
                  flush=True)
        if cache is not None:
            cache.write_bytes(pickle.dumps(done))
    return {n: done[n] for n in blocks}


# ============================================================================ evaluation
def lead_times(pred: pd.DataFrame, entries: list[pd.Timestamp], feat_index: pd.DatetimeIndex, model: str, h: int):
    pos = pd.Series(feat_index.get_indexer(pred["date"]), index=pred.index)
    alarm = pred[f"alarm_{model}"].values
    leads, warned = [], 0
    for e in entries:
        pe = feat_index.get_loc(e)
        w = np.where((pos.values >= pe - h) & (pos.values <= pe - 1) & alarm)[0]
        if len(w):
            warned += 1
            leads.append(int(pe - pos.values[w].min()))
    return {"mean_lead": float(np.mean(leads)) if leads else np.nan, "warned_entries": warned,
            "n_entries": len(entries)}


def evaluate(out: dict, feat: pd.DataFrame, target: dict, cfg: dict, subset=None, test_mode: str = "gw") -> dict:
    """Pooled metrics, bootstrap CIs, and the H3 decision."""
    bs, a = cfg["bootstrap"], cfg["alpha"]
    pred = pd.concat([o["pred"] for o in out.values()], ignore_index=True)
    entries = [pd.Timestamp(e) for o in out.values() for e in o["meta"]["entries"]]
    if subset is not None:
        m = subset(pred["date"])
        pred = pred[m].reset_index(drop=True)
        entries = [e for e in entries if subset(pd.DatetimeIndex([e]))[0]]
    y = pred["y"].values.astype(int)
    h = target["h"]
    res = {"n_at_risk": int(len(pred)), "n_events": int(y.sum()), "event_rate": float(y.mean()),
           "n_entries": len(entries), "models": {}}
    bs_base = E.brier(pred["base"].values, y)
    for m_ in MODELS:
        p = pred[m_].values
        bsc = E.brier(p, y)
        am = E.alarm_metrics(pred[f"alarm_{m_}"].values, y)
        res["models"][m_] = {"brier": bsc, "bss": 1 - bsc / bs_base, "pr_auc": E.pr_auc(p, y), "roc_auc": E.roc_auc(p, y),
                             **am, **lead_times(pred, entries, feat.index, m_, h),
                             "reliability": E.reliability(p, y, cfg["stage2"]["calibration_bins"])}
    # bootstrap CIs (Brier, PR-AUC) for every model
    P = pred[MODELS].values

    def stat(d, idx):
        yy, pp = d[0][idx], d[1][idx]
        b = [np.mean((pp[:, j] - yy) ** 2) for j in range(pp.shape[1])]
        pr = [E.pr_auc(pp[:, j], yy) for j in range(pp.shape[1])]
        return b + pr

    draws = E.block_bootstrap(stat, (y, P), len(y), bs["reps"], bs["block_length"], cfg["seed"] + 23, cfg["n_jobs"])
    k = len(MODELS)
    for j, m_ in enumerate(MODELS):
        res["models"][m_]["brier_ci"] = E.percentile_ci(draws[:, j], a)
        res["models"][m_]["pr_auc_ci"] = E.percentile_ci(draws[:, k + j][np.isfinite(draws[:, k + j])], a)
    # H3: Brier(F1) - Brier(F0) per learner
    tests, pv = {}, []
    lags = max(h - 1, E.nw_lags(len(y)))
    for learner in ["logit", "xgb"]:
        d = (pred[f"{learner}_F1"].values - y) ** 2 - (pred[f"{learner}_F0"].values - y) ** 2
        if test_mode == "gw":
            t = E.gw_test(d, lags, a)
        else:  # expanding window: GW invalid, use the block bootstrap
            dr = E.block_bootstrap(lambda dd, idx: float(np.mean(dd[idx])), d, len(d), bs["reps"],
                                   bs["block_length"], cfg["seed"] + 29, cfg["n_jobs"])
            p_b = float(min(1.0, 2 * min(np.mean(dr <= 0), np.mean(dr >= 0))))
            t = {"mean": float(d.mean()), "ci": E.percentile_ci(dr, a), "p": p_b, "n": len(d), "method": "bootstrap"}
        tests[learner] = t
        pv.append(t["p"])
    adj, rej = E.holm(pv, a)
    for (learner, t), pa, rj in zip(tests.items(), adj, rej):
        t["p_holm"] = pa
        t["significant_lower"] = bool(rj and t["mean"] < 0)
    res["h3"] = {"tests": tests, "supported": bool(any(t["significant_lower"] for t in tests.values())), "lags": lags}
    return res


def fallback_count(out: dict) -> dict:
    fb = [n for n, o in out.items() if o["meta"]["fallback"]]
    return {"n_blocks_fallback": len(fb), "blocks": fb,
            "vix_dropped_test_days": int(sum(o["meta"]["vix_dropped"] for o in out.values()))}


# ============================================================================ entry point
def run(cfg: dict, force: bool = False) -> dict:
    from src import identification as I
    from src.features import run as load_features

    res_dir = cfg_path(cfg, "results")
    s_path, p_path = res_dir / "stage2_summary.json", res_dir / "stage2_predictions.parquet"
    if s_path.exists() and p_path.exists() and not force:
        print("forecast: loading saved Stage 2 results")
        return json.loads(s_path.read_text(encoding="utf-8"))
    feat = load_features(cfg)
    I.run(cfg, False)                       # ensures Stage 1 exists
    blocks = load_primary_blocks(cfg)
    cache = cfg_path(cfg, "processed") / "cache_stage2_primary.pkl"
    if force:
        cache.unlink(missing_ok=True)
    target = default_target(cfg)
    out = run_all(blocks, feat, target, cfg, cache)
    pred = pd.concat([o["pred"] for o in out.values()], ignore_index=True)
    pred.to_parquet(p_path)
    summ = evaluate(out, feat, target, cfg)
    summ["target"] = target
    summ["fallback"] = fallback_count(out)
    summ["meta"] = {n: o["meta"] for n, o in out.items()}
    s_path.write_text(json.dumps(summ, indent=2, default=_json_default), encoding="utf-8")
    print(f"H3 supported: {summ['h3']['supported']}; high-volatility entries in test period: {summ['n_entries']}")
    return summ


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def load_primary_blocks(cfg: dict) -> dict:
    """Rebuild the per-block frames from the saved Stage 1 daily file."""
    daily = pd.read_parquet(cfg_path(cfg, "results") / "stage1_daily.parquet")
    return {n: {"frame": g.reset_index(drop=True)} for n, g in daily.groupby("block", sort=False)}
