"""POST HOC (paper revision, 2026-12-07): the three H8/H1 ratio estimators side by side, with the mean paired
difference t8 - t1, for the cells of the 'relative vs absolute cost' table (paper Section 3).

  KM median ratio      median(t8) / median(t1)                (Kaplan-Meier medians; all runs here grokked)
  ratio of means       mean(t8) / mean(t1)                    (equals the RMST ratio when no run is censored)
  geometric mean       exp(mean_s log(t8_s / t1_s))           (paired by seed; the statistic of the later tests)
  t8 - t1              mean_s (t8_s - t1_s) in steps

95% CIs: percentile bootstrap over seeds, 10,000 resamples, rng seed 0.
Usage: python -m analysis.estimators > logs/estimators.txt
"""
import numpy as np
import pandas as pd

DATA = "data"


def km_median(t):
    t = np.sort(t)
    return t[int(np.ceil(len(t) / 2)) - 1]  # no censoring in these cells


def row(name, df1, df8):
    a, b = df1.set_index("seed"), df8.set_index("seed")
    s = sorted(set(a.index) & set(b.index))
    assert a.loc[s, "grokked"].all() and b.loc[s, "grokked"].all() and not a.loc[s, "censored"].any()
    t1, t8 = a.loc[s, "time"].to_numpy(float), b.loc[s, "time"].to_numpy(float)
    d, diff = np.log(t8 / t1), t8 - t1
    idx = np.random.default_rng(0).integers(0, len(s), (10_000, len(s)))
    g, m = np.exp(d[idx].mean(1)), diff[idx].mean(1)
    q = lambda x: (np.quantile(x, 0.025), np.quantile(x, 0.975))
    return {"cell": name, "n": len(s), "med_H1": km_median(t1), "med_H8": km_median(t8),
            "km_median_ratio": km_median(t8) / km_median(t1), "ratio_of_means": t8.mean() / t1.mean(),
            "geo_mean": np.exp(d.mean()), "geo_lo": q(g)[0], "geo_hi": q(g)[1],
            "diff": diff.mean(), "diff_lo": q(m)[0], "diff_hi": q(m)[1], "seeds_t8_gt_t1": int((t8 > t1).sum())}


def main():
    rows = []
    E1 = pd.read_csv(f"{DATA}/E1_runs.csv")
    for f in (0.15, 0.25, 0.5):
        rows.append(row(f"E1 frac {f}", E1[(E1.n_heads == 1) & (E1.frac == f)], E1[(E1.n_heads == 8) & (E1.frac == f)]))
    E1b = pd.read_csv(f"{DATA}/E1b_runs.csv")
    rows.append(row("E1b p=113", E1b[E1b.n_heads == 1], E1b[E1b.n_heads == 8]))
    R1 = pd.read_csv(f"{DATA}/R1_runs.csv")
    for name, a1, a8 in [("R1 A fresh seeds", "A|H1", "A|H8"), ("R1 A repeat", "A|H1|rep", "A|H8|rep"),
                         ("R1 W d_model 256", "W|H1", "W|H8"), ("R1 T 3-token causal", "T|H1", "T|H8")]:
        rows.append(row(name, R1[R1.arm == a1], R1[R1.arm == a8]))
    E9 = pd.read_csv(f"{DATA}/E9_runs.csv")
    for e, mult in [(0.02, 1), (0.1, 1), (1, 0.092), (1, 1), (1, 2.83), (0.3, 10.9)]:
        k = np.isclose(E9.emb_init_std, e) & np.isclose(E9.attn_scale_mult, mult, rtol=0.01)
        rows.append(row(f"E9 emb {e} mult {mult}", E9[k & (E9.n_heads == 1)], E9[k & (E9.n_heads == 8)]))
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.precision", 3):
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
