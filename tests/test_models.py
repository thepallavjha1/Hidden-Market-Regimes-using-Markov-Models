"""Model checks on simulated data (checks 1-5)."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import models as M  # noqa: E402


def sim_chain(P, T, rng):
    s = np.zeros(T, int)
    s[0] = rng.choice(len(P), p=M.stationary(P))
    for t in range(1, T):
        s[t] = rng.choice(len(P), p=P[s[t - 1]])
    return s


P_TRUE = np.array([[0.98, 0.02], [0.05, 0.95]])


# ---------------------------------------------------------------- 1. parameter and regime recovery
def test_hmm_recovers_parameters():
    rng = np.random.default_rng(1)
    T = 3000
    s = sim_chain(P_TRUE, T, rng)
    means = np.array([[0.05, -0.5], [-0.15, 0.6]])
    sd = np.array([[0.7, 0.3], [1.8, 0.35]])
    X = means[s] + sd[s] * rng.normal(size=(T, 2))
    p = M.fit_hmm(X, 2, 5, 0, 500, 1e-6)
    assert np.allclose(np.sqrt(p["covars"][:, 0, 0]), sd[:, 0], rtol=0.10)
    assert np.allclose(p["means"][:, 1], means[:, 1], atol=0.05)
    assert np.allclose(np.diag(p["transmat"]), np.diag(P_TRUE), atol=0.02)
    lx, _, _ = M.hmm_filter(p, X)
    assert np.mean(lx.argmax(1) == s) > 0.95


def test_msr_recovers_parameters():
    rng = np.random.default_rng(2)
    T = 3000
    s = sim_chain(P_TRUE, T, rng)
    mu, sig, phi = np.array([0.08, -0.12]), np.array([0.7, 1.8]), 0.06
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = mu[s[t]] + phi * y[t - 1] + sig[s[t]] * rng.normal()
    p = M.fit_msr(y, 2, 5, 0, 300)
    assert np.allclose(np.sqrt(p["sigma2"]), sig, rtol=0.10)
    assert abs(p["phi"] - phi) < 0.04
    assert np.allclose(np.diag(p["transmat"]), np.diag(P_TRUE), atol=0.02)
    lx, _, ll = M.msr_filter(p, y)
    assert np.isclose(ll.sum(), p["loglik"], atol=1e-4)        # own filter = statsmodels likelihood
    assert np.mean(lx.argmax(1) == s[1:]) > 0.85


# ---------------------------------------------------------------- 2. HMM with identical rows = GMM
def test_hmm_equal_rows_equals_gmm():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 2)) * np.array([1.0, 0.5])
    g = M.fit_gmm(X, 2, 3, 0, 500, 1e-8)
    hmm = {"dist": "gauss", "means": g["means"], "covars": g["covars"], "transmat": np.tile(g["weights"], (2, 1))}
    _, _, ll_h = M.hmm_filter(hmm, X)
    _, _, ll_g = M.gmm_filter(g, X)
    assert np.allclose(ll_h, ll_g)
    assert np.isclose(ll_h.sum(), g["loglik"], rtol=1e-8)


# ---------------------------------------------------------------- 3. implied entry probability
def test_implied_entry_probability_matches_simulation():
    rng = np.random.default_rng(4)
    P = np.array([[0.95, 0.04, 0.01], [0.05, 0.90, 0.05], [0.02, 0.08, 0.90]])
    h, n = 5, 200_000
    for start in (0, 1):
        s = np.full(n, start)
        hit = np.zeros(n, bool)
        for _ in range(h):
            u = rng.random(n)
            cum = np.cumsum(P[s], axis=1)
            s = (u[:, None] > cum).sum(axis=1)
            hit |= s == 2
        xi = np.zeros((1, 3))
        xi[0, start] = 1
        q = M.implied_entry_prob(np.log(np.clip(xi, 1e-300, None)), P, h)[0]
        assert abs(q - hit.mean()) < 0.005


# ---------------------------------------------------------------- 4. filter vs brute force
def test_forward_filter_brute_force():
    rng = np.random.default_rng(5)
    K, T = 2, 6
    P = np.array([[0.9, 0.1], [0.3, 0.7]])
    pi0 = np.array([0.6, 0.4])
    logB = rng.normal(-1, 1, size=(T, K))
    lx, _, ll = M.forward_filter(logB, P, pi0)
    for t in range(T):
        joint = np.zeros(K)
        total = 0.0
        for path in itertools.product(range(K), repeat=t + 1):
            pr = pi0[path[0]] * np.exp(logB[0, path[0]])
            for k in range(1, t + 1):
                pr *= P[path[k - 1], path[k]] * np.exp(logB[k, path[k]])
            joint[path[-1]] += pr
            total += pr
        assert np.allclose(np.exp(lx[t]), joint / total)
        if t == T - 1:
            assert np.isclose(ll.sum(), np.log(total))


# ---------------------------------------------------------------- 5. ordering invariant to label shuffling
@pytest.mark.parametrize("perm", [(0, 1, 2), (2, 0, 1), (1, 2, 0), (2, 1, 0)])
def test_ordering_invariant_to_shuffle(perm):
    perm = np.array(perm)
    base = {"means": np.array([[0.1, -1], [0.0, 0], [-0.2, 1]]),
            "covars": np.array([np.eye(2) * v for v in (0.5, 1.0, 3.0)]),
            "transmat": np.array([[0.9, 0.08, 0.02], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]]),
            "startprob": np.array([0.5, 0.3, 0.2])}
    shuffled = {k: (v[np.ix_(perm, perm)] if k == "transmat" else v[perm]) for k, v in base.items()}
    a, b = M.order_by_vol(base), M.order_by_vol(shuffled)
    for k in base:
        assert np.allclose(a[k], b[k])
    msr = {"mu": np.array([0.1, -0.1, 0.0]), "sigma2": np.array([1.0, 4.0, 0.5]), "phi": 0.1,
           "transmat": base["transmat"]}
    sm = {**msr, "mu": msr["mu"][perm], "sigma2": msr["sigma2"][perm], "transmat": msr["transmat"][np.ix_(perm, perm)]}
    a, b = M.order_by_vol(msr), M.order_by_vol(sm)
    assert np.allclose(a["sigma2"], b["sigma2"]) and np.allclose(a["transmat"], b["transmat"])
    assert np.all(np.diff(a["sigma2"]) > 0)


def test_student_t_em_recovers_dof():
    rng = np.random.default_rng(6)
    x = rng.standard_t(4, size=(4000, 1))
    p = M.fit_em(x, 1, "t", True, 3, 0, 300, 1e-9)
    assert abs(p["nus"][0] - 4) < 0.8


def test_filter_handles_tiny_negative_transition_entries():
    """Optimisers can return P entries like -3e-15 (true value 0); the filter must stay finite.

    Regression test: this exact pattern made every MSR filtered probability NaN in two rolling blocks.
    """
    P_noisy = np.array([[0.98785, 0.01215, -2.66e-15],
                        [0.01124, 0.95869, 0.03007],
                        [5.0e-06, 0.29196, 0.70803]])
    rng = np.random.default_rng(1)
    logB = np.log(rng.uniform(0.1, 1.0, size=(50, 3)))
    log_xi, _, ll = M.forward_filter(logB, P_noisy, np.full(3, 1 / 3))
    assert np.all(np.isfinite(log_xi)) and np.all(np.isfinite(ll))
    P_clean = M.clean_transmat(P_noisy)
    assert P_clean.min() >= 0 and np.allclose(P_clean.sum(1), 1)
    with pytest.raises(ValueError):                       # a genuinely negative entry is an error
        M.clean_transmat(np.array([[1.1, -0.1], [0.5, 0.5]]))
