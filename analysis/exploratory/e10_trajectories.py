"""EXPLORATORY (PREREG_E10 5.3): sharpness trajectories over the whole run.
Per run: S(t) = mean over heads and query positions of |scaled logit gap| on training inputs.
Panel A: median S(t) by cell, absolute steps (runs stop after grokking, so late medians use fewer runs).
Panel B: the same aligned to each run's grokking step."""
import glob, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = []
for f in glob.glob("runs/E10/*.json"):
    d = json.load(open(f)); c = d["config"]; s = d["sharp"]; grok = d["summary"]["grok_step"]
    for step, st in zip(s["step"], s["stats"]):
        g = np.abs(np.array(st["train"]["abs_gap"], float)).mean()
        rows.append(dict(cell=d["config"].get("arm", ""), m=c["attn_scale_mult"], l=c["qk_lr_mult"], H=c["n_heads"],
                         seed=c["seed"], step=step, S=g, wq=np.mean(st["wq"]), wk=np.mean(st["wk"]), grok=grok))
df = pd.DataFrame(rows); df["ml2"] = df.m * df.l**2
df.to_csv("logs/exploratory_e10_traj.csv", index=False)
cells = df.groupby(["m", "l"]).ml2.first().sort_values()
cmap = plt.get_cmap("viridis")
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), sharey="row")
for j, H in enumerate((1, 8)):
    for i, ((m, l), ml2) in enumerate(cells.items()):
        sub = df[(df.m == m) & (df.l == l) & (df.H == H)]
        col = cmap(i / (len(cells) - 1)); ls = "-" if l == 1 else ("--" if m == 1 else ":")
        med = sub.groupby("step").S.median(); n = sub.groupby("step").S.size()
        med = med[n >= 10]
        ax[0, j].plot(med.index, med.values, ls, color=col, lw=1.6, label=f"m={m:.3g}, l={l:.3g} (ml2={ml2:.3g})")
        ax[0, j].axvline(sub.grok.median(), color=col, lw=0.8, alpha=0.5)
        sub = sub.assign(rel=sub.step - sub.grok)
        rel = sub[sub.rel >= -4000].copy(); rel["rb"] = (rel.rel // 100) * 100
        mr = rel.groupby("rb").S.median(); nr = rel.groupby("rb").S.size(); mr = mr[nr >= 10]
        ax[1, j].plot(mr.index, mr.values, ls, color=col, lw=1.6)
    ax[0, j].set_title(f"H = {H}: median sharpness vs step (vertical lines: median grokking step)")
    ax[0, j].axvspan(500, 2000, color="grey", alpha=0.12); ax[0, j].set_xlim(0, 8000); ax[0, j].set_yscale("log")
    ax[1, j].set_title(f"H = {H}: aligned to each run's grokking step"); ax[1, j].axvline(0, color="k", lw=0.8)
    ax[1, j].set_xlabel("steps relative to grokking"); ax[0, j].set_xlabel("step"); ax[1, j].set_yscale("log")
ax[0, 0].set_ylabel("mean |logit gap| (train)"); ax[1, 0].set_ylabel("mean |logit gap| (train)")
ax[0, 1].legend(fontsize=7.5, title="solid: vary m | dashed: vary l | dotted: matched", title_fontsize=7.5)
fig.suptitle("E10 sharpness trajectories (EXPLORATORY; shaded = pre-registered window; medians shown where >= 10 of 20 runs)")
fig.tight_layout(); fig.savefig("results/exploratory_e10_trajectories.png", dpi=110)
# numeric summary: early vs window vs pre-grok
def at(sub, lo, hi): return sub[(sub.step >= lo) & (sub.step <= hi)].groupby("seed").S.mean()
out = []
for (m, l), ml2 in cells.items():
    for H in (1, 8):
        sub = df[(df.m == m) & (df.l == l) & (df.H == H)]
        pre = sub[(sub.step >= sub.grok - 600) & (sub.step <= sub.grok - 100)].groupby("seed").S.mean()
        out.append(dict(m=round(m, 3), l=round(l, 3), ml2=round(ml2, 3), H=H, S_init=round(sub[sub.step == 0].S.median(), 3),
                        S_peak_step=int(sub.groupby("step").S.median().idxmax()), S_peak=round(sub.groupby("step").S.median().max(), 3),
                        S_500_2000=round(at(sub, 500, 2000).median(), 3), S_pregrok=round(pre.median(), 3)))
print(pd.DataFrame(out).to_string(index=False))
