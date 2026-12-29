"""Metrics, statistical tests and the moving-block bootstrap."""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


# ============================================================================ tests
def nw_lags(n: int) -> int:
    """Newey-West rule of thumb floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def hac_se(x: np.ndarray, lags: int) -> float:
    """HAC (Bartlett kernel) standard error of the mean of x."""
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(max(s, 0) / n))


def gw_test(d: np.ndarray, lags: int | None = None, alpha: float = 0.05) -> dict:
    """Giacomini-White unconditional test of E[d_t] = 0 (two-sided), HAC standard errors."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    lags = nw_lags(n) if lags is None else lags
    se = hac_se(d, lags)
    m = float(d.mean())
    t = m / se if se > 0 else np.nan
    p = float(2 * stats.norm.sf(abs(t))) if np.isfinite(t) else np.nan
    z = stats.norm.ppf(1 - alpha / 2)
    return {"mean": m, "se": se, "t": float(t), "p": p, "ci": [m - z * se, m + z * se], "n": n, "lags": lags}


def holm(pvals: list[float], alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Holm step-down adjusted p-values and rejections."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj.tolist(), (adj <= alpha).tolist()


# ============================================================================ bootstrap
def block_indices(n: int, block: int, rng) -> np.ndarray:
    """One moving-block bootstrap resample of 0..n-1."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=nb)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def _boot_chunk(fn, data, n, block, seeds):
    out = []
    for s in seeds:
        idx = block_indices(n, block, np.random.default_rng(s))
        out.append(fn(data, idx))
    return out


def block_bootstrap(fn, data, n: int, reps: int, block: int, seed: int, n_jobs: int = -1) -> np.ndarray:
    """Apply ``fn(data, idx)`` to ``reps`` moving-block resamples. Returns array (reps, ...)."""
    ss = np.random.SeedSequence(seed).generate_state(reps)
    chunks = np.array_split(ss, max(1, min(reps, 8 * 4)))
    res = Parallel(n_jobs=n_jobs)(delayed(_boot_chunk)(fn, data, n, block, c) for c in chunks)
    return np.array([r for ch in res for r in ch], dtype=float)


def percentile_ci(draws: np.ndarray, alpha: float = 0.05) -> list:
    d = draws[np.isfinite(draws)] if draws.ndim == 1 else draws
    return [float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))]


# ============================================================================ regime statistics
def variance_ratio(label: np.ndarray, r_next: np.ndarray, hi: int, lo: int = 0) -> float:
    a = r_next[label == hi]
    b = r_next[label == lo]
    if len(a) < 2 or len(b) < 2 or np.var(b) == 0:
        return np.nan
    return float(np.var(a, ddof=1) / np.var(b, ddof=1))


def spells(label: np.ndarray) -> list[tuple[int, int]]:
    """List of (state, length) runs."""
    out = []
    if len(label) == 0:
        return out
    start = 0
    for i in range(1, len(label) + 1):
        if i == len(label) or label[i] != label[start]:
            out.append((int(label[start]), i - start))
            start = i
    return out


def short_spells_per_year(label: np.ndarray, n_years: float, min_len: int) -> float:
    return sum(1 for _, L in spells(label) if L < min_len) / n_years


def avg_spell(label: np.ndarray, state: int) -> float:
    L = [l for s, l in spells(label) if s == state]
    return float(np.mean(L)) if L else np.nan


def empirical_transitions(label: np.ndarray, K: int) -> np.ndarray:
    M = np.zeros((K, K))
    for a, b in zip(label[:-1], label[1:]):
        M[a, b] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return M / M.sum(axis=1, keepdims=True)


# ============================================================================ forecast metrics
def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def pr_auc(p, y) -> float:
    y = np.asarray(y)
    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def roc_auc(p, y) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def best_f1_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """Threshold maximising F1 (alarm when p >= threshold). If y has no positives: no alarms."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    if y.sum() == 0:
        return np.inf
    cand = np.unique(p)
    best_t, best_f = np.inf, -1.0
    for t in cand:
        a = p >= t
        tp = np.sum(a & (y == 1))
        f = 2 * tp / (a.sum() + y.sum()) if (a.sum() + y.sum()) else 0.0
        if f > best_f:
            best_f, best_t = f, t
    return float(best_t)


def alarm_metrics(alarm: np.ndarray, y: np.ndarray) -> dict:
    alarm, y = np.asarray(alarm, bool), np.asarray(y, int)
    tp = int(np.sum(alarm & (y == 1)))
    fp = int(np.sum(alarm & (y == 0)))
    fn = int(np.sum(~alarm & (y == 1)))
    tn = int(np.sum(~alarm & (y == 0)))
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    far = fp / (fp + tn) if fp + tn else np.nan
    return {"precision": prec, "recall": rec, "f1": f1, "false_alarm_rate": far,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def reliability(p: np.ndarray, y: np.ndarray, bins: int) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    mean_p, freq, n = [], [], []
    for b in range(bins):
        m = k == b
        n.append(int(m.sum()))
        mean_p.append(float(p[m].mean()) if m.any() else np.nan)
        freq.append(float(y[m].mean()) if m.any() else np.nan)
    ece = float(np.nansum(np.array(n) / len(p) * np.abs(np.array(mean_p) - np.array(freq))))
    return {"mean_pred": mean_p, "obs_freq": freq, "n": n, "ece": ece}
