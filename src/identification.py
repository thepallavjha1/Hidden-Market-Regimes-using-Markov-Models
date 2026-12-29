"""Stage 1: rolling regime identification, choice of K, H1 and H2."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score

from src import evaluation as E
from src import models as M
from src.data import cfg_path
from src.features import run as load_features

PROB_MODELS = ["msr", "hmm", "gmm", "hmm_r", "gmm_r"]
LABEL_MODELS = ["msr", "hmm", "gmm", "km", "hmm_r", "gmm_r", "km_r"]
LS_MODELS = ["msr", "hmm_r", "gmm_r", "garch"]      # one-step log scores of r_t
EXT_DAYS = 30                                       # filter beyond each test block (>= max h + min duration)


# ============================================================================ blocks
def make_blocks(dates: pd.DatetimeIndex, cfg: dict, train_years: int, expanding: bool) -> list[dict]:
    first = pd.Period(cfg["rolling"]["first_test"], freq="Q")
    last = pd.Period(cfg["rolling"]["last_test"], freq="Q")
    out = []
    q = first
    while q <= last:
        ts, te = q.start_time, q.end_time.normalize()
        tr0 = pd.Timestamp(cfg["data"]["study_start"]) if expanding else ts - pd.DateOffset(years=train_years)
        tr = dates[(dates >= tr0) & (dates < ts)]
        te_d = dates[(dates >= ts) & (dates <= te)]
        out.append({"name": str(q), "train": tr, "test": te_d})
        q += 1
    return out


def default_spec(cfg: dict, K: int) -> dict:
    return {"K": K, "dist": "gauss", "train_years": cfg["rolling"]["train_years"], "expanding": False}


# ============================================================================ choice of K
def choose_K(feat: pd.DataFrame, cfg: dict) -> dict:
    s1 = cfg["stage1"]
    blk = make_blocks(feat.index, cfg, cfg["rolling"]["train_years"], False)[0]
    tr = feat.loc[blk["train"]]
    X = np.column_stack([tr["r"].values * s1["return_scale"], tr["ln_rv5"].values])
    rows = {}
    for K in s1["k_candidates"]:
        p = M.fit_hmm(X, K, s1["n_starts"], cfg["seed"], s1["em_max_iter"], s1["em_tol"])
        log_xi, _, _ = M.hmm_filter(p, X)
        lab = log_xi.argmax(axis=1)
        share = np.bincount(lab, minlength=K) / len(lab)
        dur = [E.avg_spell(lab, j) for j in range(K)]
        bic = -2 * p["loglik"] + M.n_params_hmm(K, 2) * np.log(len(X))
        ok = bool(np.all(share >= s1["min_regime_share"]) and np.all(np.nan_to_num(dur) >= s1["min_avg_duration"]))
        rows[K] = {"bic": float(bic), "loglik": p["loglik"], "share": share.tolist(), "avg_duration": dur,
                   "passes": ok}
    passing = [K for K in rows if rows[K]["passes"]]
    K = min(passing, key=lambda k: rows[k]["bic"]) if passing else s1["fallback_k"]
    return {"K": int(K), "candidates": {str(k): v for k, v in rows.items()}, "window": blk["name"]}


# ============================================================================ one block
def _fit_models(tr: pd.DataFrame, spec: dict, cfg: dict, seed: int) -> dict:
    s1 = cfg["stage1"]
    sc, K = s1["return_scale"], spec["K"]
    r = tr["r"].values * sc
    X2 = np.column_stack([r, tr["ln_rv5"].values])
    X1 = r[:, None]
    A1 = (tr["abs_r"].values * sc)[:, None]
    n, it, tol = s1["n_starts"], s1["em_max_iter"], s1["em_tol"]
    out = {}
    if spec["dist"] == "t":
        out["msr"] = M.fit_em(X1, K, "t", False, n, seed, it, tol)      # t-HMM on returns (phi = 0)
        out["hmm"] = M.fit_em(X2, K, "t", False, n, seed + 1, it, tol)
        out["gmm"] = M.fit_em(X2, K, "t", True, n, seed + 2, it, tol)
        out["hmm_r"] = M.fit_em(X1, K, "t", False, n, seed + 3, it, tol)
        out["gmm_r"] = M.fit_em(X1, K, "t", True, n, seed + 4, it, tol)
    else:
        out["msr"] = M.fit_msr(r, K, n, seed, it)
        out["hmm"] = M.fit_hmm(X2, K, n, seed + 1, it, tol)
        out["gmm"] = M.fit_gmm(X2, K, n, seed + 2, it, tol)
        out["hmm_r"] = M.fit_hmm(X1, K, n, seed + 3, it, tol)
        out["gmm_r"] = M.fit_gmm(X1, K, n, seed + 4, it, tol)
    out["km"] = M.fit_kmeans(X2, r, K, n, seed + 5)
    out["km_r"] = M.fit_kmeans(A1, r, K, n, seed + 6)
    out["garch"] = M.fit_garch(r)
    return out


def _degenerate(params: dict, lab_train: np.ndarray, K: int, min_share: float) -> bool:
    share = np.bincount(lab_train, minlength=K) / max(len(lab_train), 1)
    return bool(np.any(share < min_share))


def run_block(i: int, blk: dict, feat: pd.DataFrame, spec: dict, cfg: dict) -> dict:
    s1 = cfg["stage1"]
    sc, K = s1["return_scale"], spec["K"]
    seed = cfg["seed"] + 1000 * i
    tr = feat.loc[blk["train"]]
    params = _fit_models(tr, spec, cfg, seed)

    # span filtered with this block's parameters: training window, test block, extension
    pos_end = feat.index.get_loc(blk["test"][-1])
    span = feat.loc[blk["train"][0]:feat.index[min(pos_end + EXT_DAYS, len(feat) - 1)]]
    seg = np.where(span.index < blk["test"][0], "train", np.where(span.index <= blk["test"][-1], "test", "ext"))
    r = span["r"].values * sc
    X2 = np.column_stack([r, span["ln_rv5"].values])
    X1 = r[:, None]
    A1 = (span["abs_r"].values * sc)[:, None]
    lc = M.units_correction(sc)
    df = pd.DataFrame({"date": span.index, "segment": seg, "block": blk["name"]})

    # MSR: output aligned with span[1:]
    if spec["dist"] == "t":
        lx, _, ll = M.hmm_filter(params["msr"], X1)
    else:
        lx, _, ll = M.msr_filter(params["msr"], r)
        lx = np.vstack([np.full((1, K), np.nan), lx])
        ll = np.concatenate([[np.nan], ll])
    lab = np.where(np.isnan(lx[:, 0]), -1, np.nan_to_num(lx, nan=0.0).argmax(1))
    df["p_msr"], df["lab_msr"], df["ls_msr"] = np.exp(lx[:, -1]), lab, ll + lc

    for m, X in [("hmm", X2), ("hmm_r", X1)]:
        lx, _, ll = M.hmm_filter(params[m], X)
        df[f"p_{m}"], df[f"lab_{m}"] = np.exp(lx[:, -1]), lx.argmax(1)
        if m == "hmm_r":
            df["ls_hmm_r"] = ll + lc
        if m == "hmm":
            P = params["hmm"]["transmat"]
            for h in sorted(set([cfg["stage2"]["horizon"]] + cfg["stage2"]["robustness_horizons"])):
                df[f"q{h}"] = M.implied_entry_prob(lx, P, h)
            df["p_low_hmm"] = np.exp(lx[:, 0])
    for m, X in [("gmm", X2), ("gmm_r", X1)]:
        lx, _, ll = M.gmm_filter(params[m], X)
        df[f"p_{m}"], df[f"lab_{m}"] = np.exp(lx[:, -1]), lx.argmax(1)
        if m == "gmm_r":
            df["ls_gmm_r"] = ll + lc
    df["lab_km"] = M.kmeans_assign(params["km"], X2)
    df["lab_km_r"] = M.kmeans_assign(params["km_r"], A1)
    df["ls_garch"] = M.garch_logscore(params["garch"], r, int((seg == "train").sum())) + lc

    trm = df["segment"].values == "train"
    log = {}
    for m in LABEL_MODELS + ["garch"]:
        lg = dict(params[m].get("log", {}))
        if m in LABEL_MODELS:
            lab = df.loc[trm, f"lab_{m}"].values
            lab = lab[lab >= 0].astype(int)
            lg["degenerate"] = _degenerate(params[m], lab, K, s1["degenerate_min_share"])
        log[m] = lg
    slim = {m: _to_lists({k: v for k, v in p.items() if k != "log"}) for m, p in params.items()}
    print(f"  block {blk['name']} done", flush=True)
    return {"name": blk["name"], "frame": df, "params": slim, "log": log}


def _to_lists(d: dict) -> dict:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def run_rolling(feat: pd.DataFrame, spec: dict, cfg: dict, cache: Path | None = None) -> dict:
    """Fit all blocks (cached per block so an interruption loses little)."""
    blocks = make_blocks(feat.index, cfg, spec["train_years"], spec["expanding"])
    done = {}
    if cache is not None and cache.exists():
        done = pickle.loads(cache.read_bytes())
    todo = [(i, b) for i, b in enumerate(blocks) if b["name"] not in done]
    print(f"rolling fits: {len(todo)} of {len(blocks)} blocks to estimate (spec {spec})", flush=True)
    batch = max(1, 8)
    for k in range(0, len(todo), batch):
        part = todo[k:k + batch]
        res = Parallel(n_jobs=cfg["n_jobs"])(delayed(run_block)(i, b, feat, spec, cfg) for i, b in part)
        for r_ in res:
            done[r_["name"]] = r_
        if cache is not None:
            cache.write_bytes(pickle.dumps(done))
    return {b["name"]: done[b["name"]] for b in blocks}


# ============================================================================ out-of-sample panel
def oos_panel(blocks: dict, feat: pd.DataFrame) -> pd.DataFrame:
    """Test-day rows from every block, with next-day return."""
    test = pd.concat([b["frame"][b["frame"].segment == "test"] for b in blocks.values()], ignore_index=True)
    r_next = feat["r"].shift(-1)
    test["r"] = feat["r"].reindex(test.date).values
    test["r_next"] = r_next.reindex(test.date).values
    return test


# ============================================================================ H1 (a): bootstrap LR
def _lr_rep(seed: int, ar: dict, y0: float, n: int, K: int, dist: str, cfg: dict) -> dict:
    s1 = cfg["stage1"]
    rng = np.random.default_rng(seed)
    if dist == "t":
        from scipy import stats as st
        y = ar["mu"] + np.sqrt(ar["scale"]) * st.t.rvs(ar["nu"], size=n, random_state=rng)
        try:
            l1 = M.fit_em(y[:, None], 1, "t", True, 1, seed, s1["em_max_iter"], s1["em_tol"])["loglik"]
            l2 = M.fit_em(y[:, None], K, "t", False, s1["n_starts"], seed, s1["em_max_iter"], s1["em_tol"])["loglik"]
            return {"lr": 2 * (l2 - l1), "failed": False}
        except Exception:
            return {"lr": np.nan, "failed": True}
    y = M.simulate_ar1(ar, y0, n, rng)
    l1 = M.fit_ar1(y)["loglik"]
    try:
        l2 = M.fit_msr(y, K, s1["n_starts"], seed, s1["em_max_iter"])["loglik"]
        return {"lr": 2 * (l2 - l1), "failed": False}
    except Exception:
        return {"lr": np.nan, "failed": True}


def h1_lr_bootstrap(feat: pd.DataFrame, cfg: dict, dist: str = "gauss") -> dict:
    """Parametric bootstrap LR test of one against two regimes on the full sample."""
    s1 = cfg["stage1"]
    y = feat["r"].values * s1["return_scale"]
    K = 2
    if dist == "t":
        p1 = M.fit_em(y[:, None], 1, "t", True, 1, cfg["seed"], s1["em_max_iter"], s1["em_tol"])
        p2 = M.fit_em(y[:, None], K, "t", False, s1["n_starts"], cfg["seed"], s1["em_max_iter"], s1["em_tol"])
        null = {"mu": float(p1["means"][0, 0]), "scale": float(p1["covars"][0, 0, 0]), "nu": float(p1["nus"][0])}
        l1, l2 = p1["loglik"], p2["loglik"]
    else:
        null = M.fit_ar1(y)
        p2 = M.fit_msr(y, K, s1["n_starts"], cfg["seed"], s1["em_max_iter"])
        l1, l2 = null["loglik"], p2["loglik"]
    lr = 2 * (l2 - l1)
    B = cfg["h1"]["lr_bootstrap_reps"]
    seeds = np.random.SeedSequence(cfg["seed"] + 7).generate_state(B)
    print(f"H1(a) bootstrap: LR = {lr:.2f}; {B} replications ({dist})", flush=True)
    # Replications run in chunks and are saved after each chunk, so an interruption keeps finished
    # work. Each replication has its own fixed seed, so resuming gives the same result.
    cache = cfg_path(cfg, "processed") / ("cache_lr_boot_gauss.json" if dist == "gauss" else "cache_rob_lr_boot_t.json")
    res = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else []
    if res:
        print(f"  resuming: {len(res)} of {B} replications already saved", flush=True)
    step = cfg["h1"]["lr_checkpoint_every"]
    for start in range(len(res), B, step):
        part = Parallel(n_jobs=cfg["n_jobs"])(
            delayed(_lr_rep)(int(s), null, float(y[0]), len(y), K, dist, cfg) for s in seeds[start:start + step])
        res += [{"lr": float(r["lr"]), "failed": bool(r["failed"])} for r in part]
        cache.write_text(json.dumps(res), encoding="utf-8")
        print(f"  {len(res)} of {B} replications done", flush=True)
    lrs = np.array([r["lr"] for r in res])
    failed = int(sum(r["failed"] for r in res))
    ok = lrs[np.isfinite(lrs)]
    count = int(np.sum(ok >= lr))
    p = (1 + count) / (len(ok) + 1)
    return {"lr": float(lr), "loglik_1": float(l1), "loglik_2": float(l2), "B": int(B), "failed_fits": failed,
            "count_ge": count, "p": float(p), "null": null, "dist": dist,
            "boot_quantiles": {q: float(np.quantile(ok, q)) for q in (0.5, 0.9, 0.95, 0.99)} if len(ok) else {},
            "alt_params": _to_lists({k: v for k, v in p2.items() if k != "log"})}


# ============================================================================ evaluation of Stage 1
def stage1_tests(oos: pd.DataFrame, blocks: dict, feat: pd.DataFrame, spec: dict, cfg: dict,
                 lr: dict | None, subset: np.ndarray | None = None, ls_test: str = "gw") -> dict:
    """H1(b), MSR vs GARCH, H2, regime descriptives. ``subset``: boolean mask of oos rows."""
    K = spec["K"]
    bs, a = cfg["bootstrap"], cfg["alpha"]
    o = oos if subset is None else oos[subset].reset_index(drop=True)
    o = o[np.isfinite(o["r_next"])].reset_index(drop=True)
    n_years = len(o) / 252
    hi, lo = K - 1, 0
    out = {"n_test_days": int(len(o))}

    # ---- H1 (b): MSR variance ratio
    lab = o["lab_msr"].values.astype(int)
    rn = o["r_next"].values
    vr = E.variance_ratio(lab, rn, hi, lo)
    draws = E.block_bootstrap(lambda d, idx: E.variance_ratio(d[0][idx], d[1][idx], hi, lo), (lab, rn), len(o),
                              bs["reps"], bs["block_length"], cfg["seed"] + 11, cfg["n_jobs"])
    ci = E.percentile_ci(draws, a)
    h1b = bool(ci[0] > 1)
    out["h1b"] = {"vr": vr, "ci": ci, "supported": h1b, "n_high": int((lab == hi).sum()), "n_low": int((lab == lo).sum()),
                  "boot_nan": int(np.isnan(draws).sum())}
    if lr is not None:
        out["h1a"] = {"lr": lr["lr"], "p": lr["p"], "rejects": bool(lr["p"] < a), "failed_fits": lr["failed_fits"]}
        out["h1_supported"] = bool(out["h1a"]["rejects"] and h1b)

    # ---- MSR vs GARCH predictive log score
    d = (o["ls_msr"] - o["ls_garch"]).values
    gw = E.gw_test(d, None, a)
    out["msr_vs_garch"] = {**gw, "mean_ls_msr": float(o["ls_msr"].mean()), "mean_ls_garch": float(o["ls_garch"].mean()),
                           "garch_better": bool(gw["mean"] < 0)}

    # ---- H2
    d = (o["ls_hmm_r"] - o["ls_gmm_r"]).values
    if ls_test == "gw":
        gw = E.gw_test(d, None, a)
    else:  # expanding window: GW not valid, block-bootstrap interval for the mean difference
        dr = E.block_bootstrap(lambda dd, idx: float(np.mean(dd[idx])), d, len(d), bs["reps"],
                               bs["block_length"], cfg["seed"] + 31, cfg["n_jobs"])
        gw = {"mean": float(d.mean()), "ci": E.percentile_ci(dr, a), "n": len(d), "method": "bootstrap",
              "p": float(min(1.0, 2 * min(np.mean(dr <= 0), np.mean(dr >= 0))))}
    ls_ok = bool(gw["mean"] > 0 and gw["p"] < a)
    short = {m: E.short_spells_per_year(o[f"lab_{m}"].values.astype(int), n_years, cfg["stage1"]["short_spell_days"])
             for m in ["hmm_r", "gmm_r", "km_r"]}
    fewer = bool(short["hmm_r"] < short["gmm_r"] and short["hmm_r"] < short["km_r"])
    sep = {}
    for other in ["gmm_r", "km_r"]:
        la, lb = o["lab_hmm_r"].values.astype(int), o[f"lab_{other}"].values.astype(int)

        def f(dd, idx, la=la, lb=lb):
            va = E.variance_ratio(la[idx], dd[idx], hi, lo)
            vb = E.variance_ratio(lb[idx], dd[idx], hi, lo)
            return np.log(va) - np.log(vb)

        point = np.log(E.variance_ratio(la, rn, hi, lo)) - np.log(E.variance_ratio(lb, rn, hi, lo))
        dr = E.block_bootstrap(f, rn, len(o), bs["reps"], bs["block_length"], cfg["seed"] + 13, cfg["n_jobs"])
        c = E.percentile_ci(dr, a)
        sep[other] = {"diff_log_vr": float(point), "ci": c, "not_weaker": bool(not (c[1] < 0)),
                      "vr_hmm_r": E.variance_ratio(la, rn, hi, lo), f"vr_{other}": E.variance_ratio(lb, rn, hi, lo)}
    not_weaker = all(v["not_weaker"] for v in sep.values())
    # cumulative log score difference for the figure is recomputed in reporting
    out["h2"] = {"ls_diff": gw, "ls_condition": ls_ok, "short_spells_per_year": short, "fewer_short": fewer,
                 "separation": sep, "separation_condition": not_weaker,
                 "supported": bool(ls_ok and fewer and not_weaker)}

    # ---- regime descriptives (test period, real-time labels)
    desc = {}
    for m in LABEL_MODELS:
        lab = o[f"lab_{m}"].values.astype(int)
        r = o["r"].values
        sw = int(np.sum(lab[1:] != lab[:-1]))
        desc[m] = {
            "mean": [float(r[lab == j].mean() * 252) if np.any(lab == j) else np.nan for j in range(K)],
            "vol": [float(r[lab == j].std(ddof=1) * np.sqrt(252)) if np.sum(lab == j) > 1 else np.nan for j in range(K)],
            "share": [float(np.mean(lab == j)) for j in range(K)],
            "avg_spell": [E.avg_spell(lab, j) for j in range(K)],
            "switches_per_year": sw / n_years,
            "transitions": E.empirical_transitions(lab, K).tolist(),
        }
    out["regimes"] = desc
    return out


def stability_ari(blocks: dict) -> dict:
    """Adjusted Rand index between labels that successive windows assign to the same dates."""
    names = list(blocks)
    out = {}
    for m in LABEL_MODELS:
        vals = []
        for a_, b_ in zip(names[:-1], names[1:]):
            fa = blocks[a_]["frame"].set_index("date")
            fb = blocks[b_]["frame"].set_index("date")
            fa = fa[fa.segment != "ext"]
            fb = fb[fb.segment != "ext"]
            common = fa.index.intersection(fb.index)
            la, lb = fa.loc[common, f"lab_{m}"].values, fb.loc[common, f"lab_{m}"].values
            keep = (la >= 0) & (lb >= 0)
            vals.append(adjusted_rand_score(la[keep], lb[keep]))
        out[m] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "per_pair": [float(v) for v in vals]}
    return out


def reference_episodes(feat: pd.DataFrame, cfg: dict) -> pd.Series:
    """Model-free retrospective reference: 21-day centred RV above its full-sample 80th percentile."""
    rc = cfg["reference"]
    w = rc["centred_rv_window"]
    rv = np.sqrt(252 / w * (feat["r"] ** 2).rolling(w, center=True, min_periods=w).sum())
    return (rv > rv.quantile(rc["percentile"])).astype(float).where(rv.notna())


def detection_delay(oos: pd.DataFrame, feat: pd.DataFrame, K: int, cfg: dict) -> dict:
    ref = reference_episodes(feat, cfg)
    dates = oos.date.values
    refo = ref.reindex(oos.date).values
    prev = ref.shift(1).reindex(oos.date).values
    starts = np.where((refo == 1) & (prev == 0))[0]
    out = {"n_episodes": int(len(starts)), "episode_starts": [str(pd.Timestamp(dates[i]).date()) for i in starts]}
    for m in LABEL_MODELS:
        lab = oos[f"lab_{m}"].values
        delays, missed = [], 0
        for s in starts:
            e = s
            while e + 1 < len(refo) and refo[e + 1] == 1:
                e += 1
            hit = np.where(lab[s:e + 1] == K - 1)[0]
            if len(hit):
                delays.append(int(hit[0]))
            else:
                missed += 1
        out[m] = {"mean_delay": float(np.mean(delays)) if delays else np.nan,
                  "median_delay": float(np.median(delays)) if delays else np.nan,
                  "missed": missed, "delays": delays}
    return out


# ============================================================================ entry point
def load_or_run(cfg: dict, force: bool = False) -> dict:
    res_dir = cfg_path(cfg, "results")
    s_path = res_dir / "stage1_summary.json"
    if s_path.exists() and not force:
        return json.loads(s_path.read_text(encoding="utf-8"))
    return run(cfg, force)


def run(cfg: dict, force: bool = False) -> dict:
    res_dir = cfg_path(cfg, "results")
    s_path, d_path, p_path = res_dir / "stage1_summary.json", res_dir / "stage1_daily.parquet", res_dir / "stage1_params.json"
    lr_path = res_dir / "h1_lr_bootstrap.json"
    if s_path.exists() and d_path.exists() and not force:
        print("identify: loading saved Stage 1 results")
        return json.loads(s_path.read_text(encoding="utf-8"))
    feat = load_features(cfg)
    cache = cfg_path(cfg, "processed") / "cache_stage1_primary.pkl"
    kpath = cfg_path(cfg, "processed") / "cache_k_choice.json"
    if force:
        for p in (cache, kpath, lr_path, cfg_path(cfg, "processed") / "cache_lr_boot_gauss.json"):
            p.unlink(missing_ok=True)
    if kpath.exists():
        kc = json.loads(kpath.read_text(encoding="utf-8"))
    else:
        kc = choose_K(feat, cfg)
        kpath.write_text(json.dumps(kc, indent=2), encoding="utf-8")
    print(f"K = {kc['K']} ({kc['candidates']})", flush=True)
    spec = default_spec(cfg, kc["K"])
    blocks = run_rolling(feat, spec, cfg, cache)
    daily = pd.concat([b["frame"] for b in blocks.values()], ignore_index=True)
    daily.to_parquet(d_path)
    p_path.write_text(json.dumps({"K_choice": kc, "spec": spec,
                                  "blocks": {n: {"params": b["params"], "log": b["log"]} for n, b in blocks.items()}},
                                 indent=1, default=float), encoding="utf-8")
    if lr_path.exists():
        lr = json.loads(lr_path.read_text(encoding="utf-8"))
    else:
        lr = h1_lr_bootstrap(feat, cfg)
        lr_path.write_text(json.dumps(lr, indent=2, default=float), encoding="utf-8")
    oos = oos_panel(blocks, feat)
    summ = stage1_tests(oos, blocks, feat, spec, cfg, lr)
    summ["K"] = kc["K"]
    summ["stability_ari"] = stability_ari(blocks)
    summ["detection_delay"] = detection_delay(oos, feat, kc["K"], cfg)
    summ["fit_log"] = fit_log_summary(blocks)
    s_path.write_text(json.dumps(summ, indent=2, default=float), encoding="utf-8")
    print(f"H1 supported: {summ['h1_supported']} | H2 supported: {summ['h2']['supported']}")
    return summ


def fit_log_summary(blocks: dict) -> dict:
    out = {}
    for m in LABEL_MODELS + ["garch"]:
        f = sum(b["log"][m].get("failed", 0) for b in blocks.values())
        nc = sum(b["log"][m].get("not_converged", 0) for b in blocks.values())
        dg = [n for n, b in blocks.items() if b["log"][m].get("degenerate", False)]
        out[m] = {"failed_starts": int(f), "not_converged_starts": int(nc), "degenerate_blocks": dg}
    return out
