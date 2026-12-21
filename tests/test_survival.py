"""Validation of analysis/survival.py against simulations with known truth (no torch needed)."""
import numpy as np

from analysis import survival as sv


def sim_exp(n, rate, cens_at, rng):
    t = rng.exponential(1 / rate, n)
    return np.minimum(t, cens_at), t <= cens_at


def test_km_median_exponential():
    rng = np.random.default_rng(0)
    t, e = sim_exp(20000, 1 / 4000, 30000, rng)
    assert abs(sv.km_quantile(t, e) / (4000 * np.log(2)) - 1) < 0.03


def test_km_median_not_reached_is_inf():
    t = np.array([100, 200, 300, 300, 300, 300.0]); e = np.array([1, 1, 0, 0, 0, 0], bool)
    assert sv.km_quantile(t, e) == float("inf")


def test_rmst_matches_mean_when_uncensored():
    rng = np.random.default_rng(1)
    t = rng.integers(1, 100, 500).astype(float)
    e = np.ones(500, bool)
    assert abs(sv.rmst(t, e, 60) - np.minimum(t, 60).mean()) < 1e-9


def _cox_data(n, beta, rng, strata_rates=(1 / 3000,), cens=15000, tie=None):
    x = rng.integers(0, 2, n).astype(float)
    s = rng.integers(0, len(strata_rates), n)
    rate = np.array(strata_rates)[s] * np.exp(beta * x)
    t = rng.exponential(1 / rate)
    ev = t <= cens
    t = np.minimum(t, cens)
    if tie:
        t = np.ceil(t / tie) * tie
    return t, ev, x, s


def test_cox_recovers_coefficient():
    rng = np.random.default_rng(2)
    t, ev, x, s = _cox_data(6000, -0.5, rng)
    r = sv.cox_fit(t, ev, x)
    assert abs(r["coef"][0] + 0.5) < 0.07 and r["p"][0] < 1e-6


def test_cox_stratified_and_ties():
    rng = np.random.default_rng(3)
    t, ev, x, s = _cox_data(8000, -0.4, rng, strata_rates=(1 / 1500, 1 / 5000, 1 / 9000), tie=50)
    r = sv.cox_fit(t, ev, x, strata=s)
    assert abs(r["coef"][0] + 0.4) < 0.08
    assert r["hr_lo"][0] < np.exp(-0.4) < r["hr_hi"][0]


def test_cox_two_covariates():
    rng = np.random.default_rng(4)
    n = 8000
    x1 = rng.normal(size=n); x2 = rng.integers(0, 2, n).astype(float)
    rate = np.exp(0.3 * x1 - 0.6 * x2) / 3000
    t = rng.exponential(1 / rate); ev = t <= 12000; t = np.minimum(t, 12000)
    r = sv.cox_fit(t, ev, np.c_[x1, x2])
    # within 3.5 SE of truth (a fixed absolute tolerance is a sampling-noise coin flip);
    # unbiasedness/coverage were separately verified over 300 simulations
    assert np.all(np.abs(r["coef"] - [0.3, -0.6]) < 3.5 * r["se"])
    assert r["aic"] < sv.cox_fit(t, ev, x1)["aic"]


def test_logrank_sign_and_null():
    rng = np.random.default_rng(5)
    # group 1 slower -> negative z
    n = 400
    g = np.r_[np.zeros(n), np.ones(n)]
    t = np.r_[rng.exponential(3000, n), rng.exponential(4000, n)]
    ev = t <= 15000; t = np.minimum(t, 15000)
    assert sv.logrank_z(t, ev, g) < -2
    # null calibration
    zs = []
    for i in range(300):
        t0 = rng.exponential(3000, 60); ev0 = t0 <= 9000; t0 = np.minimum(t0, 9000)
        gg = np.r_[np.zeros(30), np.ones(30)]
        zs.append(sv.logrank_z(t0, ev0, gg))
    assert abs(np.mean(zs)) < 0.2 and 0.85 < np.std(zs) < 1.15


def _paired(n_seeds, effect, rng, seed_sd=0.4):
    """Seed-paired data: each seed has a shared frailty; condition 1 is `effect`x slower."""
    rows = []
    for s in range(n_seeds):
        fr = np.exp(rng.normal(0, seed_sd))
        for c in (0, 1):
            t = rng.exponential(3000 * fr * (effect if c else 1.0))
            rows.append((s, c, min(t, 12000), t <= 12000))
    a = np.array(rows, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(bool)


def test_block_permutation_power_and_size():
    rng = np.random.default_rng(6)
    seeds, cond, t, ev = _paired(25, 1.6, rng)
    stat = lambda tt, ee, cc: sv.logrank_z(tt, ee, cc)
    obs, p, _ = sv.block_permutation_p(stat, t, ev, cond, seeds, n_perm=400, seed=1)
    assert obs < 0 and p < 0.05
    ps = []
    for k in range(40):
        seeds, cond, t, ev = _paired(25, 1.0, rng)
        ps.append(sv.block_permutation_p(stat, t, ev, cond, seeds, n_perm=200, seed=k)[1])
    assert np.mean(np.array(ps) < 0.05) < 0.16


def test_bootstrap_ratio_recovers_effect():
    rng = np.random.default_rng(7)
    ta, ea = sim_exp(400, 1 / 3000, 30000, rng)
    tb, eb = sim_exp(400, 1 / 4000, 30000, rng)
    r = sv.bootstrap_ratio(sv.km_quantile, ta, ea, tb, eb, n_boot=400)
    assert r["lo"] < 4 / 3 < r["hi"] and r["valid_frac"] > 0.99


def test_paired_bootstrap_is_tighter_and_allows_equivalence():
    rng = np.random.default_rng(8)
    ta, ea = sim_exp(30, 1 / 3000, 30000, rng)
    tb, eb = ta * 1.0, ea.copy()                      # identical conditions
    paired = sv.bootstrap_ratio(sv.rmst, ta, ea, tb, eb, n_boot=300, paired=True, tau=30000)
    unpaired = sv.bootstrap_ratio(sv.rmst, ta, ea, tb, eb, n_boot=300, paired=False, tau=30000)
    assert paired["lo"] > 0.999 and paired["hi"] < 1.001
    assert unpaired["hi"] - unpaired["lo"] > 0.1


def test_holm():
    adj = sv.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            fails += 1; print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"{len(fns) - fails}/{len(fns)} passed")
    raise SystemExit(1 if fails else 0)
