"""Censoring-aware statistics for time-to-grok, in plain numpy/scipy.

A run that has not grokked by its budget is right-censored, never dropped and
never ranked as if it had grokked at the budget. Provided:

  km_curve / km_quantile / rmst      Kaplan-Meier summaries
  logrank_z                          stratified two-group log-rank z (negative => group 1 slower)
  block_permutation_p                paired permutation test (permute condition labels
                                     within seed blocks) for ANY statistic; exact under the
                                     null and immune to tied step times
  cox_fit                            Cox proportional hazards, Breslow ties, optional strata
  bootstrap_ratio                    bootstrap CI for ratio of KM medians / RMSTs
  holm                               Holm step-down adjustment
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- Kaplan-Meier
def km_curve(time, event):
    t = np.asarray(time, float)
    e = np.asarray(event, bool)
    if not e.any():
        return np.array([0.0]), np.array([1.0])
    uu, cnt = np.unique(t[e], return_counts=True)
    n_risk = len(t) - np.searchsorted(np.sort(t), uu, side="left")
    surv = np.cumprod(1.0 - cnt / n_risk)
    return np.r_[0.0, uu], np.r_[1.0, surv]


def km_quantile(time, event, q=0.5):
    """Smallest t with S(t) <= 1-q. inf if not reached within follow-up."""
    times, surv = km_curve(time, event)
    below = np.where(surv <= 1.0 - q + 1e-12)[0]
    return float(times[below[0]]) if len(below) else float("inf")


def rmst(time, event, tau):
    """Restricted mean survival time: area under the KM curve on [0, tau]."""
    times, surv = km_curve(time, event)
    area = 0.0
    for i in range(len(times)):
        if times[i] >= tau:
            break
        nxt = times[i + 1] if i + 1 < len(times) else np.inf
        area += surv[i] * (min(nxt, tau) - times[i])
    return area


# ---------------------------------------------------------------------- log-rank
def _logrank_parts(time, event, group):
    """Per distinct event time: risk-set membership matrix R, event matrix D."""
    t = np.asarray(time, float)
    e = np.asarray(event, bool)
    ut = np.unique(t[e])
    R = (t[None, :] >= ut[:, None]).astype(float)                    # T x n
    D = ((t[None, :] == ut[:, None]) & e[None, :]).astype(float)      # T x n
    return R, D


def logrank_z(time, event, group, strata=None):
    """Stratified log-rank z for group==1 vs group==0.

    z < 0 means group 1 experienced fewer events than expected, i.e. is SLOWER.
    """
    time = np.asarray(time, float); event = np.asarray(event, bool)
    group = np.asarray(group, float)
    strata = np.zeros(len(time), int) if strata is None else np.asarray(strata)
    OE, V = 0.0, 0.0
    for s in np.unique(strata):
        m = strata == s
        if event[m].sum() == 0:
            continue
        R, D = _logrank_parts(time[m], event[m], group[m])
        n, d = R.sum(1), D.sum(1)
        n1, d1 = R @ group[m], D @ group[m]
        with np.errstate(divide="ignore", invalid="ignore"):
            p1 = n1 / n
            var = d * p1 * (1 - p1) * np.where(n > 1, (n - d) / (n - 1), 0.0)
        OE += (d1 - d * p1).sum()
        V += var.sum()
    return float(OE / np.sqrt(V)) if V > 0 else 0.0


# ------------------------------------------------------------ permutation test
def block_permutation_p(stat_fn, time, event, cond, blocks, n_perm=5000, seed=0):
    """Paired permutation test.

    `cond` labels are permuted *within* each block (e.g. a seed, whose split and
    initial weights are shared by all conditions), which respects the pairing and
    needs no distributional assumptions and no tie handling.
    Returns (observed statistic, two-sided p, permutation statistics).
    """
    time = np.asarray(time); event = np.asarray(event); cond = np.asarray(cond)
    blocks = np.asarray(blocks)
    rng = np.random.default_rng(seed)
    idx = [np.where(blocks == b)[0] for b in np.unique(blocks)]
    obs = stat_fn(time, event, cond)
    perm = np.empty(n_perm)
    for i in range(n_perm):
        c = cond.copy()
        for ix in idx:
            c[ix] = cond[rng.permutation(ix)]
        perm[i] = stat_fn(time, event, c)
    p = (1 + np.sum(np.abs(perm) >= abs(obs) - 1e-12)) / (1 + n_perm)
    return float(obs), float(p), perm


# --------------------------------------------------------------------------- Cox
def cox_fit(time, event, X, strata=None, max_iter=100, tol=1e-10):
    """Cox PH (Breslow ties), Newton-Raphson with step halving; optional strata.

    Returns dict(coef, se, z, p, hr, hr_lo, hr_hi, loglik, loglik0, lrt_p, names ignored).
    """
    time = np.asarray(time, float); event = np.asarray(event, bool)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    strata = np.zeros(n, int) if strata is None else np.asarray(strata)
    groups = []
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        o = idx[np.argsort(time[idx], kind="stable")]
        t = time[o]
        first = np.searchsorted(t, t, side="left")      # start of each tie group
        ev_idx = np.where(event[o])[0]
        groups.append((X[o], first[ev_idx], ev_idx))

    def evaluate(beta):
        ll, g, Hm = 0.0, np.zeros(d), np.zeros((d, d))
        for x, jj, ev_idx in groups:
            if len(ev_idx) == 0:
                continue
            eta = x @ beta
            shift = eta.max()
            w = np.exp(eta - shift)
            S0 = np.cumsum(w[::-1])[::-1]
            S1 = np.cumsum((w[:, None] * x)[::-1], axis=0)[::-1]
            S2 = np.cumsum((w[:, None, None] * x[:, :, None] * x[:, None, :])[::-1], axis=0)[::-1]
            s0, s1, s2 = S0[jj], S1[jj], S2[jj]
            m1 = s1 / s0[:, None]
            ll += float((eta[ev_idx] - np.log(s0) - shift).sum())
            g += (x[ev_idx] - m1).sum(0)
            Hm -= (s2 / s0[:, None, None] - m1[:, :, None] * m1[:, None, :]).sum(0)
        return ll, g, Hm

    beta = np.zeros(d)
    ll0, _, _ = evaluate(beta)
    ll, g, Hm = evaluate(beta)
    for _ in range(max_iter):
        step = np.linalg.solve(-Hm, g)
        t_ = 1.0
        while t_ > 1e-8:
            ll_new, g_new, H_new = evaluate(beta + t_ * step)
            if ll_new >= ll - 1e-12:
                break
            t_ /= 2
        beta = beta + t_ * step
        done = np.max(np.abs(t_ * step)) < tol
        ll, g, Hm = ll_new, g_new, H_new
        if done:
            break
    cov = np.linalg.inv(-Hm)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    return {
        "coef": beta, "se": se, "z": z, "p": 2 * stats.norm.sf(np.abs(z)),
        "hr": np.exp(beta), "hr_lo": np.exp(beta - 1.96 * se), "hr_hi": np.exp(beta + 1.96 * se),
        "loglik": ll, "loglik0": ll0, "lrt_p": float(stats.chi2.sf(2 * (ll - ll0), d)),
        "aic": -2 * ll + 2 * d,
    }


# ---------------------------------------------------------------------- bootstrap
def bootstrap_ratio(stat, time_a, event_a, time_b, event_b, n_boot=2000, seed=0, paired=False, **kw):
    """Ratio stat(b)/stat(a) with percentile CI, resampling runs within each group.

    `stat` is e.g. km_quantile or rmst (extra kwargs, e.g. tau=..., forwarded).
    Draws where either statistic is infinite (median not reached) are dropped and
    their share is reported, so an undefined ratio is visible rather than hidden.

    paired=True: arrays are aligned run-for-run (same seed at the same index) and the SAME
    resampled indices are used for both conditions (cluster bootstrap over seeds). Use it
    whenever conditions share seeds; ignoring the pairing makes CIs too wide and makes
    equivalence claims impossible.
    """
    ta, ea, tb, eb = map(np.asarray, (time_a, event_a, time_b, event_b))
    rng = np.random.default_rng(seed)
    point = stat(tb, eb, **kw) / stat(ta, ea, **kw)
    rs = []
    for _ in range(n_boot):
        ia = rng.integers(0, len(ta), len(ta))
        ib = ia if paired else rng.integers(0, len(tb), len(tb))
        va, vb = stat(ta[ia], ea[ia], **kw), stat(tb[ib], eb[ib], **kw)
        if np.isfinite(va) and np.isfinite(vb) and va > 0:
            rs.append(vb / va)
    rs = np.array(rs)
    if len(rs) == 0:
        return {"ratio": point, "lo": np.nan, "hi": np.nan, "valid_frac": 0.0}
    return {"ratio": point, "lo": float(np.percentile(rs, 2.5)), "hi": float(np.percentile(rs, 97.5)),
            "valid_frac": len(rs) / n_boot}


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
