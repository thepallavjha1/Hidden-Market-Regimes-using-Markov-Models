"""Regime models: MSR, Gaussian HMM, GMM, K-Means, GARCH(1,1)-t, Student-t HMM/mixture,
plus the log-space forward filter used for every real-time result.

Conventions
-----------
* Returns enter the models multiplied by ``scale`` (config: stage1.return_scale).
  Log densities returned by the filters are in scaled units; add ``log(scale)``
  per observation to express them for decimal returns (see ``units_correction``).
* After every fit regimes are ordered by return volatility: index K-1 is the
  high-volatility regime.
* hmmlearn's ``predict``/``predict_proba`` are never used: they are Viterbi and
  smoothed (two-sided) estimates.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import optimize, special

LOG2PI = np.log(2 * np.pi)


# ============================================================================ filter
def logsumexp_rows(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def clean_transmat(P: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Remove floating-point noise from a transition matrix.

    Optimisers (e.g. statsmodels) can return entries such as -3e-15 where the true value is 0;
    log() of such an entry is NaN and would poison the whole filter. Entries below -tol are a
    genuine error and raise.
    """
    P = np.asarray(P, dtype=float)
    if not np.all(np.isfinite(P)) or P.min() < -tol:
        raise ValueError(f"invalid transition matrix (min entry {P.min():.3g})")
    P = np.clip(P, 0.0, None)
    return P / P.sum(axis=1, keepdims=True)


def forward_filter(logB: np.ndarray, P: np.ndarray, pi0: np.ndarray):
    """Hamilton/forward filter in log space.

    logB : (T, K) log emission densities log f_j(x_t | past).
    P    : (K, K) transition matrix, P[i, j] = Pr(S_{t+1}=j | S_t=i).
    pi0  : (K,) distribution of S_1 before observing x_1.
    Returns (log_xi, log_pred, loglik_t): filtered log probs (T,K), one-step predicted
    log probs (T,K) and log p(x_t | x_{1:t-1}) (T,).
    """
    T, K = logB.shape
    P = clean_transmat(P)
    with np.errstate(divide="ignore"):
        logP = np.log(P)
        lp = np.log(pi0)
    log_xi = np.empty((T, K))
    log_pred = np.empty((T, K))
    ll = np.empty(T)
    for t in range(T):
        if t > 0:
            lp = logsumexp_rows(log_xi[t - 1][:, None] + logP, axis=0)
        log_pred[t] = lp
        a = lp + logB[t]
        c = logsumexp_rows(a[None, :], axis=1)[0]
        ll[t] = c
        log_xi[t] = a - c
    return log_xi, log_pred, ll


def stationary(P: np.ndarray) -> np.ndarray:
    K = P.shape[0]
    A = np.vstack([P.T - np.eye(K), np.ones(K)])
    b = np.zeros(K + 1)
    b[-1] = 1
    pi = np.linalg.lstsq(A, b, rcond=None)[0]
    pi = np.clip(pi, 1e-12, None)
    return pi / pi.sum()


def units_correction(scale: float) -> float:
    """Add to each scaled-unit log density to obtain the density of decimal returns."""
    return float(np.log(scale))


# ============================================================================ densities
def mvn_logpdf(X: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """(T, K) log densities of multivariate normals."""
    T, d = X.shape
    K = means.shape[0]
    out = np.empty((T, K))
    for j in range(K):
        L = np.linalg.cholesky(covs[j])
        z = np.linalg.solve(L, (X - means[j]).T)
        out[:, j] = -0.5 * (d * LOG2PI + np.sum(z ** 2, axis=0)) - np.sum(np.log(np.diag(L)))
    return out


def mvt_logpdf(X: np.ndarray, means: np.ndarray, covs: np.ndarray, nus: np.ndarray) -> np.ndarray:
    """(T, K) log densities of multivariate t with scale matrices ``covs``."""
    T, d = X.shape
    K = means.shape[0]
    out = np.empty((T, K))
    for j in range(K):
        L = np.linalg.cholesky(covs[j])
        z = np.linalg.solve(L, (X - means[j]).T)
        delta = np.sum(z ** 2, axis=0)
        nu = nus[j]
        out[:, j] = (special.gammaln((nu + d) / 2) - special.gammaln(nu / 2) - d / 2 * np.log(nu * np.pi)
                     - np.sum(np.log(np.diag(L))) - (nu + d) / 2 * np.log1p(delta / nu))
    return out


def emission_logB(params: dict, X: np.ndarray) -> np.ndarray:
    if params.get("dist", "gauss") == "t":
        return mvt_logpdf(X, params["means"], params["covars"], params["nus"])
    return mvn_logpdf(X, params["means"], params["covars"])


# ============================================================================ ordering
def _perm_hmm(params: dict, order: np.ndarray) -> dict:
    p = dict(params)
    for key in ("means", "covars", "weights", "startprob", "nus", "mu", "sigma2"):
        if key in p and p[key] is not None:
            p[key] = np.asarray(p[key])[order]
    if "transmat" in p and p["transmat"] is not None:
        p["transmat"] = np.asarray(p["transmat"])[np.ix_(order, order)]
    return p


def order_by_vol(params: dict) -> dict:
    """Reorder states so that return volatility increases with the state index."""
    if "sigma2" in params:                 # MSR
        vol = np.asarray(params["sigma2"])
    else:
        covs = np.asarray(params["covars"])
        vol = covs[:, 0, 0].copy()
        if params.get("dist") == "t":     # variance of a t = scale * nu/(nu-2)
            nus = np.asarray(params["nus"])
            vol = vol * np.where(nus > 2, nus / (nus - 2), 1e6)
    order = np.argsort(vol, kind="stable")
    return _perm_hmm(params, order)


# ============================================================================ HMM (hmmlearn)
def fit_hmm(X: np.ndarray, K: int, n_starts: int, seed: int, max_iter: int, tol: float) -> dict:
    """Gaussian HMM, full covariance, best of ``n_starts`` random starts (hmmlearn EM)."""
    from hmmlearn.hmm import GaussianHMM

    rng = np.random.default_rng(seed)
    best, log = None, {"failed": 0, "not_converged": 0}
    for s in range(n_starts):
        m = GaussianHMM(n_components=K, covariance_type="full", n_iter=max_iter, tol=tol,
                        random_state=int(rng.integers(1 << 31)), init_params="stc", params="stmc")
        idx = rng.choice(len(X), size=K, replace=False)
        m.means_ = X[idx] + rng.normal(0, 0.1, size=(K, X.shape[1])) * X.std(axis=0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X)
                ll = m.score(X)
        except Exception:
            log["failed"] += 1
            continue
        if not np.isfinite(ll):
            log["failed"] += 1
            continue
        if not m.monitor_.converged:
            log["not_converged"] += 1
        if best is None or ll > best[0]:
            best = (ll, m)
    if best is None:
        raise RuntimeError("all HMM starts failed")
    ll, m = best
    covs = m.covars_ if m.covariance_type == "full" else np.array([np.diag(c) for c in m.covars_])
    params = {"kind": "hmm", "dist": "gauss", "K": K, "means": m.means_.copy(), "covars": np.array(covs),
              "transmat": m.transmat_.copy(), "startprob": m.startprob_.copy(), "loglik": float(ll),
              "converged": bool(m.monitor_.converged)}
    params = order_by_vol(params)
    params["log"] = log
    return params


def hmm_filter(params: dict, X: np.ndarray, pi0: np.ndarray | None = None):
    P = params["transmat"]
    pi0 = stationary(P) if pi0 is None else pi0
    return forward_filter(emission_logB(params, X), P, pi0)


def n_params_hmm(K: int, d: int, tied: bool = False) -> int:
    trans = 0 if tied else K * (K - 1)
    return (K - 1) + trans + K * d + K * d * (d + 1) // 2


# ============================================================================ GMM (sklearn)
def fit_gmm(X: np.ndarray, K: int, n_starts: int, seed: int, max_iter: int, tol: float) -> dict:
    from sklearn.mixture import GaussianMixture

    g = GaussianMixture(n_components=K, covariance_type="full", n_init=n_starts, max_iter=max_iter,
                        tol=tol, random_state=seed, reg_covar=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.fit(X)
    w = g.weights_.copy()
    params = {"kind": "gmm", "dist": "gauss", "K": K, "means": g.means_.copy(), "covars": g.covariances_.copy(),
              "weights": w, "transmat": np.tile(w, (K, 1)), "loglik": float(g.score(X) * len(X)),
              "converged": bool(g.converged_)}
    params = order_by_vol(params)
    params["transmat"] = np.tile(params["weights"], (K, 1))
    params["log"] = {"failed": 0, "not_converged": int(not g.converged_)}
    return params


def gmm_filter(params: dict, X: np.ndarray):
    """Static mixture: posterior uses x_t only; predictive density is the mixture density."""
    logB = emission_logB(params, X)
    a = logB + np.log(params["weights"])
    ll = logsumexp_rows(a, axis=1)
    log_xi = a - ll[:, None]
    log_pred = np.tile(np.log(params["weights"]), (len(X), 1))
    return log_xi, log_pred, ll


# ============================================================================ K-Means
def fit_kmeans(X: np.ndarray, r_scaled: np.ndarray, K: int, n_starts: int, seed: int) -> dict:
    """K-Means on standardised X. Clusters ordered by volatility of training returns."""
    from sklearn.cluster import KMeans

    mu, sd = X.mean(axis=0), X.std(axis=0)
    km = KMeans(n_clusters=K, n_init=n_starts, random_state=seed).fit((X - mu) / sd)
    lab = km.labels_
    vol = np.array([np.std(r_scaled[lab == j]) if np.any(lab == j) else np.inf for j in range(K)])
    order = np.argsort(vol, kind="stable")
    return {"kind": "kmeans", "K": K, "mu": mu, "sd": sd, "centres": km.cluster_centers_[order],
            "log": {"failed": 0, "not_converged": 0}}


def kmeans_assign(params: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - params["mu"]) / params["sd"]
    d = ((Z[:, None, :] - params["centres"][None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


# ============================================================================ MSR (statsmodels)
def _msr_model(y: np.ndarray, K: int):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    return MarkovRegression(y[1:], k_regimes=K, trend="c", exog=y[:-1, None], switching_exog=False,
                            switching_variance=True)


def _msr_random_start(mod, y: np.ndarray, K: int, rng) -> np.ndarray:
    names = mod.param_names
    P = np.empty((K, K))
    for i in range(K):
        stay = rng.uniform(0.7, 0.99)
        rest = rng.dirichlet(np.ones(K - 1)) * (1 - stay) if K > 1 else []
        P[i] = np.insert(rest, i, stay)
    var = np.var(y)
    sig = np.sort(var * np.exp(rng.uniform(-1.5, 1.5, size=K)))
    mus = rng.normal(np.mean(y), np.std(y) / 3, size=K)
    sp = []
    for n in names:
        if n.startswith("p["):
            i, j = n[2:-1].split("->")
            sp.append(P[int(i), int(j)])
        elif n.startswith("const"):
            sp.append(mus[int(n[6:-1])])
        elif n.startswith("sigma2"):
            sp.append(sig[int(n[7:-1])])
        else:
            sp.append(rng.normal(0, 0.05))
    return np.array(sp)


def fit_msr(y: np.ndarray, K: int, n_starts: int, seed: int, max_iter: int) -> dict:
    """Markov switching regression on scaled returns ``y``: switching mean and variance,
    lagged return as non-switching regressor. Best of ``n_starts`` starts."""
    rng = np.random.default_rng(seed)
    mod = _msr_model(y, K)
    best, log = None, {"failed": 0, "not_converged": 0}
    for s in range(n_starts):
        sp = mod.start_params if s == 0 else _msr_random_start(mod, y, K, rng)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = mod.fit(start_params=sp, em_iter=20, maxiter=max_iter, disp=False)
            ll = res.llf
        except Exception:
            log["failed"] += 1
            continue
        if not np.isfinite(ll):
            log["failed"] += 1
            continue
        if not res.mle_retvals.get("converged", True):
            log["not_converged"] += 1
        if best is None or ll > best[0]:
            best = (ll, res)
    if best is None:
        raise RuntimeError("all MSR starts failed")
    ll, res = best
    pr = dict(zip(mod.param_names, res.params))
    P = clean_transmat(np.asarray(res.regime_transition)[:, :, 0].T)   # statsmodels stores [to, from]
    params = {"kind": "msr", "K": K, "mu": np.array([pr[f"const[{j}]"] for j in range(K)]),
              "phi": float([v for k, v in pr.items() if k.startswith("x1")][0]), "sigma2": np.array([pr[f"sigma2[{j}]"] for j in range(K)]),
              "transmat": P, "loglik": float(ll), "converged": bool(res.mle_retvals.get("converged", True))}
    params = order_by_vol(params)
    params["log"] = log
    return params


def msr_logB(params: dict, y: np.ndarray) -> np.ndarray:
    """(T-1, K) log densities of y_t given y_{t-1}, t = 1..T-1."""
    m = params["mu"][None, :] + params["phi"] * y[:-1, None]
    s2 = params["sigma2"][None, :]
    return -0.5 * (LOG2PI + np.log(s2) + (y[1:, None] - m) ** 2 / s2)


def msr_filter(params: dict, y: np.ndarray):
    """Filter for observations y[1:], conditional on y[0]. Output aligned with y[1:]."""
    P = params["transmat"]
    return forward_filter(msr_logB(params, y), P, stationary(P))


def fit_ar1(y: np.ndarray) -> dict:
    """One-regime Gaussian AR(1) by OLS (= conditional MLE)."""
    X = np.column_stack([np.ones(len(y) - 1), y[:-1]])
    b, *_ = np.linalg.lstsq(X, y[1:], rcond=None)
    e = y[1:] - X @ b
    s2 = float(np.mean(e ** 2))
    ll = float(-0.5 * len(e) * (LOG2PI + np.log(s2) + 1))
    return {"c": float(b[0]), "phi": float(b[1]), "sigma2": s2, "loglik": ll}


def simulate_ar1(p: dict, y0: float, n: int, rng) -> np.ndarray:
    y = np.empty(n)
    y[0] = y0
    e = rng.normal(0, np.sqrt(p["sigma2"]), size=n)
    for t in range(1, n):
        y[t] = p["c"] + p["phi"] * y[t - 1] + e[t]
    return y


# ============================================================================ GARCH(1,1)-t
def fit_garch(y: np.ndarray) -> dict:
    from arch import arch_model

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = arch_model(y, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off")
    return {"kind": "garch", "params": res.params.to_dict(), "loglik": float(res.loglikelihood),
            "converged": bool(res.convergence_flag == 0), "log": {"failed": 0, "not_converged": int(res.convergence_flag != 0)}}


def garch_logscore(params: dict, y: np.ndarray, n_train: int) -> np.ndarray:
    """One-step predictive log density of each y_t with fixed parameters (scaled units).
    The variance recursion starts from the mean squared residual of the first ``n_train``
    observations (the training window), so no later data enter any value."""
    p = params["params"]
    mu, om, al, be, nu = p["mu"], p["omega"], p["alpha[1]"], p["beta[1]"], p["nu"]
    e = y - mu
    s2 = np.empty(len(y))
    s2[0] = np.mean(e[:n_train] ** 2)
    for t in range(1, len(y)):
        s2[t] = om + al * e[t - 1] ** 2 + be * s2[t - 1]
    sig = np.sqrt(s2)
    z = e / sig
    return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            - np.log(sig) - (nu + 1) / 2 * np.log1p(z ** 2 / (nu - 2)))


# ============================================================================ custom EM (Student-t robustness)
def _fb_batch(logB: np.ndarray, P: np.ndarray, pi0: np.ndarray):
    """Scaled forward-backward for a batch of S parameter sets.
    logB (S,T,K), P (S,K,K), pi0 (S,K). Returns gamma (S,T,K), xi_sum (S,K,K), loglik (S,)."""
    S, T, K = logB.shape
    m = logB.max(axis=2, keepdims=True)
    B = np.exp(logB - m)
    alpha = np.empty((S, T, K))
    c = np.empty((S, T))
    a = pi0 * B[:, 0]
    c[:, 0] = a.sum(axis=1)
    alpha[:, 0] = a / c[:, 0, None]
    for t in range(1, T):
        a = np.einsum("si,sij->sj", alpha[:, t - 1], P) * B[:, t]
        c[:, t] = a.sum(axis=1)
        alpha[:, t] = a / c[:, t, None]
    beta = np.empty((S, T, K))
    beta[:, -1] = 1.0
    xi_sum = np.zeros((S, K, K))
    for t in range(T - 2, -1, -1):
        bb = B[:, t + 1] * beta[:, t + 1]
        beta[:, t] = np.einsum("sij,sj->si", P, bb) / c[:, t + 1, None]
        xi_sum += alpha[:, t, :, None] * P * (bb / c[:, t + 1, None])[:, None, :]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=2, keepdims=True)
    ll = np.log(c).sum(axis=1) + m[:, :, 0].sum(axis=1)
    return gamma, xi_sum, ll


def _nu_update(nu_old, d, g, u, logu):
    """ECM update of the t degrees of freedom for one state."""
    Nj = g.sum()
    const = 1 + np.sum(g * (logu - u)) / Nj + special.digamma((nu_old + d) / 2) - np.log((nu_old + d) / 2)
    f = lambda nu: -special.digamma(nu / 2) + np.log(nu / 2) + const
    lo, hi = 2.1, 200.0
    if f(lo) * f(hi) > 0:
        return hi if f(hi) > 0 else lo
    return optimize.brentq(f, lo, hi)


def fit_em(X: np.ndarray, K: int, dist: str, tied: bool, n_starts: int, seed: int,
           max_iter: int, tol: float) -> dict:
    """EM for an HMM (tied=False) or mixture (tied=True: all transition rows equal) with
    Gaussian or Student-t states, full covariance. All starts are run as one batch."""
    rng = np.random.default_rng(seed)
    T, d = X.shape
    S = n_starts
    var = np.cov(X.T).reshape(d, d)
    means = np.stack([X[rng.choice(T, K, replace=False)] for _ in range(S)])
    covs = np.tile(var, (S, K, 1, 1)) * np.exp(rng.uniform(-1, 1, size=(S, K, 1, 1)))
    nus = np.full((S, K), 8.0)
    P = np.empty((S, K, K))
    for s in range(S):
        for i in range(K):
            stay = 1.0 / K if tied else rng.uniform(0.7, 0.99)
            P[s, i] = np.full(K, (1 - stay) / max(K - 1, 1))
            P[s, i, i] = stay
        if tied:
            P[s] = np.full((K, K), 1.0 / K)
    pi0 = np.full((S, K), 1.0 / K)
    prev = np.full(S, -np.inf)
    active = np.ones(S, bool)
    ll = prev.copy()
    for it in range(max_iter):
        logB = np.stack([mvt_logpdf(X, means[s], covs[s], nus[s]) if dist == "t" else
                         mvn_logpdf(X, means[s], covs[s]) for s in range(S)])
        if tied:
            a = logB + np.log(P[:, 0])[:, None, :]
            ll = logsumexp_rows(a, axis=2).sum(axis=1)
            gamma = np.exp(a - logsumexp_rows(a, axis=2)[:, :, None])
            xi_sum = None
        else:
            gamma, xi_sum, ll = _fb_batch(logB, P, pi0)
        done = np.abs(ll - prev) < tol * np.maximum(1.0, np.abs(ll))
        prev = ll
        if np.all(done | ~active):
            break
        for s in range(S):
            if not active[s]:
                continue
            g = gamma[s]
            if tied:
                w = g.mean(axis=0)
                P[s] = np.tile(w, (K, 1))
            else:
                Pn = xi_sum[s] / xi_sum[s].sum(axis=1, keepdims=True)
                P[s] = np.clip(Pn, 1e-10, None)
                P[s] /= P[s].sum(axis=1, keepdims=True)
                pi0[s] = g[0]
            for j in range(K):
                gj = g[:, j]
                if gj.sum() < d + 1:
                    active[s] = False
                    break
                if dist == "t":
                    diff = X - means[s, j]
                    L = np.linalg.cholesky(covs[s, j])
                    delta = np.sum(np.linalg.solve(L, diff.T) ** 2, axis=0)
                    u = (nus[s, j] + d) / (nus[s, j] + delta)
                    logu = np.log(u)
                else:
                    u = np.ones(T)
                wj = gj * u
                means[s, j] = wj @ X / wj.sum()
                diff = X - means[s, j]
                C = (wj[:, None] * diff).T @ diff / gj.sum() + 1e-6 * np.eye(d)
                covs[s, j] = C
                if dist == "t":
                    nus[s, j] = _nu_update(nus[s, j], d, gj, u, logu)
        ll = np.where(active, ll, -np.inf)
    ok = np.isfinite(ll) & active
    if not ok.any():
        raise RuntimeError("all EM starts failed")
    b = int(np.argmax(np.where(ok, ll, -np.inf)))
    params = {"kind": "gmm" if tied else "hmm", "dist": dist, "K": K, "means": means[b].copy(),
              "covars": covs[b].copy(), "transmat": P[b].copy(), "loglik": float(ll[b]),
              "converged": bool(it < max_iter - 1)}
    if dist == "t":
        params["nus"] = nus[b].copy()
    if tied:
        params["weights"] = P[b, 0].copy()
    params = order_by_vol(params)
    if tied:
        params["transmat"] = np.tile(params["weights"], (K, 1))
    params["log"] = {"failed": int((~ok).sum()), "not_converged": int(it >= max_iter - 1)}
    return params


# ============================================================================ forecasts from the HMM
def implied_entry_prob(log_xi: np.ndarray, P: np.ndarray, h: int) -> np.ndarray:
    """q_t = 1 - xi~' P_L^h 1: probability of entering state K-1 within h steps, with xi~
    the filtered probabilities of the other states rescaled to sum to one."""
    xi = np.exp(log_xi)
    low = xi[:, :-1]
    low = low / np.clip(low.sum(axis=1, keepdims=True), 1e-300, None)
    PL = P[:-1, :-1]
    stay = np.linalg.matrix_power(PL, h) @ np.ones(PL.shape[0])
    return 1 - low @ stay


def predictive_density_next(log_xi: np.ndarray, P: np.ndarray, logB_next: np.ndarray) -> np.ndarray:
    """log p(x_{t+1} | x_{1:t}) = log sum_j (xi_t' P)_j f_j(x_{t+1})."""
    lp = logsumexp_rows(log_xi[:, :, None] + np.log(P)[None, :, :], axis=1)
    return logsumexp_rows(lp + logB_next, axis=1)
