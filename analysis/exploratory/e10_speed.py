"""EXPLORATORY (post hoc, after E10 confirmatory report 2026-12-08).
Proxy for logit-space speed under Adam: a fixed-size step of lr_qk = l*1e-3 on W_q moves the
logit by ~ m * l * |W_k|, and likewise for W_k. Proxy v = m * l * (|W_q| + |W_k|), averaged over
steps 500-2000 (same window as the primary S). Compare with S (size) as a cell-level descriptor of d."""
import glob, json, numpy as np, pandas as pd
rows = []
for f in glob.glob("runs/E10/*.json"):
    d = json.load(open(f)); c = d["config"]; s = d["sharp"]
    st = np.array(s["step"]); w = (st >= 500) & (st <= 2000)
    wq = np.array([np.mean(x["wq"]) for x in s["stats"]])[w]
    wk = np.array([np.mean(x["wk"]) for x in s["stats"]])[w]
    m, l = c["attn_scale_mult"], c["qk_lr_mult"]
    rows.append(dict(seed=c["seed"], H=c["n_heads"], m=m, l=l, wq=wq.mean(), wk=wk.mean(),
                     v=(m * l * (wq + wk)).mean()))
df = pd.DataFrame(rows)
runs = pd.read_csv("data/E10_sharpness.csv")[["seed", "n_heads", "m", "l", "time", "S"]].rename(columns={"n_heads": "H"})
df = df.merge(runs, on=["seed", "H", "m", "l"])
X = np.c_[np.ones(len(df)), np.log10(df.m), np.log10(df.l)]
for H in (1, 8):
    sub = df[df.H == H]; Xs = np.c_[np.ones(len(sub)), np.log10(sub.m), np.log10(sub.l)]
    for col in ("wq", "wk", "v", "S"):
        b = np.linalg.lstsq(Xs, np.log10(sub[col]), rcond=None)[0]
        print(f"H{H} log10 {col:2s} = {b[0]:.2f} + {b[1]:+.2f} log10 m + {b[2]:+.2f} log10 l   (l/m exponent ratio {b[2]/b[1]:+.2f})")
w = df.pivot_table(index=["seed", "m", "l"], columns="H", values=["time", "v", "S"])
w.columns = [f"{a}{b}" for a, b in w.columns]; w = w.reset_index()
w["d"] = np.log(w.time8 / w.time1)
cell = w.groupby(["m", "l"]).agg(d=("d", "mean"), v8=("v8", lambda x: np.exp(np.log(x).mean())),
                                 S8=("S8", lambda x: np.exp(np.log(x).mean()))).reset_index()
cell["ml2"] = cell.m * cell.l**2
from scipy.stats import spearmanr, pearsonr
print(cell.round(3).to_string(index=False))
for x in ("ml2", "v8", "S8"):
    print(f"cell-level d vs log {x}: Spearman {spearmanr(cell[x], cell.d)[0]:.2f}, Pearson r {pearsonr(np.log(cell[x]), cell.d)[0]:.2f}")
