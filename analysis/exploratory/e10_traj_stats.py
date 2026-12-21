"""EXPLORATORY: per-seed trajectory features vs slowdown d. Uses logs/exploratory_e10_traj.csv."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
df = pd.read_csv("logs/exploratory_e10_traj.csv")
feat = []
for (m, l, H, seed), g in df.groupby(["m", "l", "H", "seed"]):
    g = g.sort_values("step"); grok = g.grok.iloc[0]
    early = g[g.step <= 300]; pk = early.S.max()
    pre = g[(g.step >= grok - 600) & (g.step <= grok - 100)].S.mean()
    feat.append(dict(m=m, l=l, H=H, seed=seed, grok=grok, peak=pk, peak_step=early.loc[early.S.idxmax(), "step"],
                     pregrok=pre, decay=pk / pre, win=g[(g.step >= 500) & (g.step <= 2000)].S.mean()))
f = pd.DataFrame(feat)
w = f.pivot_table(index=["m", "l", "seed"], columns="H", values=["grok", "peak", "pregrok", "decay", "win"])
w.columns = [f"{a}{b}" for a, b in w.columns]; w = w.reset_index()
w["d"] = np.log(w.grok8 / w.grok1); w["ml2"] = w.m * w.l**2
for k in ("peak", "pregrok", "decay", "win"):
    w[f"D_{k}"] = np.log(w[f"{k}8"] / w[f"{k}1"])
gm = lambda x: np.exp(np.log(x).mean())
cell = w.groupby(["m", "l"]).agg(ml2=("ml2", "first"), d=("d", "mean"), peak8=("peak8", gm), peak1=("peak1", gm),
       decay8=("decay8", gm), decay1=("decay1", gm), pregrok8=("pregrok8", gm), pregrok1=("pregrok1", gm), win8=("win8", gm)).reset_index().sort_values("ml2")
print(cell.round(3).to_string(index=False))
print("\ncell level (8 cells), Spearman with d:")
for k in ("ml2", "peak8", "decay8", "pregrok8", "win8", "peak1", "decay1"):
    print(f"  {k:9s} {spearmanr(cell[k], cell.d)[0]:+.2f}")
print("\nlog-linear fits over 160 seed-cells, exponents of m and l:")
X = np.c_[np.ones(len(w)), np.log10(w.m), np.log10(w.l)]
for k in ("peak8", "decay8", "pregrok8", "peak1", "decay1"):
    b = np.linalg.lstsq(X, np.log10(w[k]), rcond=None)[0]
    print(f"  {k:9s} m^{b[1]:+.2f} l^{b[2]:+.2f}  (l:m {b[2]/b[1]:+.2f})")
print("\nwithin-cell Spearman with d (centred within cell, pooled 160):")
for k in ("D_peak", "D_decay", "D_pregrok", "decay8", "peak8"):
    c = w.groupby(["m", "l"])
    x = w[k] - c[k].transform("mean"); y = w.d - c.d.transform("mean")
    print(f"  {k:9s} {spearmanr(x, y)[0]:+.2f}")
print("\nmedian peak step:", f.groupby("H").peak_step.median().to_dict())
