"""EXPLORATORY (post hoc, after E10): weight-norm trajectories read against Omnigrok's LU account.

Omnigrok (Liu, Michaud, Tegmark): from a large initial norm w0 the model memorises quickly, then weight decay
shrinks the norm towards a critical w_c, and it generalises around there; t ~ ln(w0/w_c)/gamma.
Questions, per run: norm at init, at its peak, at grokking; decay rate between peak and grokking.
For H8 vs H1 (paired by seed and cell): is the slowdown a lower norm at grokking (smaller w_c), a higher peak,
or a slower decay?

Writes logs/exploratory_norms_runs.csv and prints a report (tee to logs/exploratory_norms_omnigrok.txt).
"""
import glob, json, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

GROUPS = ("emb", "qkv", "o", "ff", "unemb", "total")


def cell_of(cfg):
    return (f"emb={cfg['emb_init_std']}|m={cfg.get('attn_scale_mult', 1.0):.3g}|l={cfg.get('qk_lr_mult', 1.0):.3g}"
            f"|f={cfg['frac']}|p={cfg['p']}|d={cfg['d_model']}"
            f"|seq={cfg.get('seq','ab')}|norm={cfg['norm']}|act={cfg['act']}|lr={cfg['lr']}|wd={cfg['wd']}|sc={cfg['attn_scale']}")


def load(exps):
    rows = []
    for e in exps:
        for fn in glob.glob(f"runs/{e}/*.json"):
            d = json.load(open(fn))
            c, s, h = d["config"], d["summary"], d["history"]
            if not s.get("grokked") or "norm" not in h or c.get("uniform_attn"):
                continue
            step = np.array(h["step"])
            N = {g: np.array([n[g] for n in h["norm"]]) for g in GROUPS}
            tg = s["grok_step"]
            ig = int(np.searchsorted(step, tg, side="right") - 1)
            # peak of the total norm before grokking
            ip = int(np.argmax(N["total"][: ig + 1]))
            r = dict(exp=e, seed=c["seed"], H=c["n_heads"], cell=cell_of(c), emb_std=c["emb_init_std"],
                     m=c.get("attn_scale_mult", 1.0), l=c.get("qk_lr_mult", 1.0), frac=c["frac"], p=c["p"],
                     d_model=c["d_model"], seq=c.get("seq","ab"), wd=c["wd"], lr=c["lr"],
                     t_grok=tg, t_mem=s["t_mem99"], t_peak=int(step[ip]))
            for g in GROUPS:
                r[f"{g}0"], r[f"{g}_peak"], r[f"{g}_grok"] = N[g][0], N[g][ip], N[g][ig]
            # embedding-norm peak may differ from total; keep its own
            r["emb_peakmax"] = N["emb"][: ig + 1].max()
            dt = tg - step[ip]
            r["rate"] = np.log(N["total"][ip] / N["total"][ig]) / dt if dt > 0 else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def paired(df):
    a = df[df.H == 1].set_index(["exp", "cell", "seed"])
    b = df[df.H == 8].set_index(["exp", "cell", "seed"])
    j = a.join(b, lsuffix="1", rsuffix="8", how="inner")
    j["d"] = np.log(j.t_grok8 / j.t_grok1)
    for g in ("total", "emb", "qkv", "ff", "unemb", "o"):
        j[f"Dlog_{g}_grok"] = np.log(j[f"{g}_grok8"] / j[f"{g}_grok1"])
    j["Dlog_total_peak"] = np.log(j.total_peak8 / j.total_peak1)
    j["Dlog_rate"] = np.log(j.rate8 / j.rate1)
    j["D_tpeak"] = j.t_peak8 - j.t_peak1
    return j.reset_index()


def boot_mean(x, n=10000, rng=np.random.default_rng(0)):
    x = np.asarray(x)
    bs = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    df = load(["E1", "E1b", "E2", "E3", "E9", "R1", "E10"])
    df.to_csv("logs/exploratory_norms_runs.csv", index=False)
    print("EXPLORATORY (post hoc). Runs with norm history, grokked, learned attention:", len(df))
    print(df.groupby("exp").size().to_dict())
    lam = df.lr * df.wd

    # ---------- 1. Omnigrok picture at the base setting ----------
    base = df[(df.emb_std == 1.0) & (df.m == 1) & (df.l == 1) & (df.frac == 0.25) & (df.p == 97) & (df.d_model == 128)
              & (df.seq == "ab") & (df.wd == 1.0) & (df.lr == 1e-3) & df.H.isin([1, 8])]
    base = base[base.cell.str.contains("norm=post") & base.cell.str.contains("act=relu") & base.cell.str.contains("sc=sqrt_dhead")]
    print("\n## 1. Base setting (emb 1.0, m=l=1, 25%, p97, d128), all experiments pooled; medians")
    cols = ["total0", "total_peak", "total_grok", "emb0", "emb_grok", "qkv_grok", "ff_grok", "t_peak", "t_mem", "t_grok", "rate"]
    print(base.groupby("H")[cols].median().round(4).T.to_string())
    print("  rate in units of eta*lambda (1e-3/step):", (base.groupby("H").rate.median() / 1e-3).round(3).to_dict())
    print("  Omnigrok pure-decay prediction t_grok - t_peak = ln(w_peak/w_grok)/(eta*lambda):")
    for H, g in base.groupby("H"):
        pred = np.log(g.total_peak / g.total_grok) / 1e-3
        print(f"    H{H}: predicted {np.median(pred):.0f}, observed {np.median(g.t_grok - g.t_peak):.0f} steps")

    # ---------- 2. paired H8 vs H1: where does the slowdown sit? ----------
    j = paired(df[df.exp != "E3"])  # E3 crosses H with d_head: no unique H1 partner
    jb = j[j.cell.isin(base.cell.unique())]
    print("\n## 2. Paired H8 vs H1 at the base setting (n =", len(jb), "seed pairs; means, bootstrap 95% CI)")
    for k in ("d", "Dlog_total_peak", "D_tpeak", "Dlog_total_grok", "Dlog_emb_grok", "Dlog_qkv_grok", "Dlog_ff_grok", "Dlog_unemb_grok", "Dlog_rate"):
        m_, lo, hi = boot_mean(jb[k].dropna())
        print(f"  {k:18s} {m_:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print("  decomposition of d under t_grok ~ t_peak + ln(w_peak/w_grok)/rate:")
    tdec1 = jb.t_grok1 - jb.t_peak1; tdec8 = jb.t_grok8 - jb.t_peak8
    print(f"    mean decay phase: H1 {tdec1.mean():.0f}, H8 {tdec8.mean():.0f} steps; mean peak step H1 {jb.t_peak1.mean():.0f}, H8 {jb.t_peak8.mean():.0f}")
    L1 = np.log(jb.total_peak1 / jb.total_grok1); L8 = np.log(jb.total_peak8 / jb.total_grok8)
    print(f"    mean log-distance to travel ln(peak/grok): H1 {L1.mean():.4f}, H8 {L8.mean():.4f}")

    # ---------- 3. Does norm at grokking track grokking time across settings? ----------
    print("\n## 3. Across cells (E9 + E10 + R1-Q cells; cell medians): norm at grokking vs grokking time")
    sub = df[df.exp.isin(["E9", "E10"])]
    cm = sub.groupby(["exp", "emb_std", "m", "l", "H"]).agg(n=("seed", "size"), t=("t_grok", "median"), w0=("total0", "median"),
          wpk=("total_peak", "median"), wg=("total_grok", "median"), e0=("emb0", "median"), eg=("emb_grok", "median"),
          qg=("qkv_grok", "median"), rate=("rate", "median")).reset_index()
    cm["ln_pk_g"] = np.log(cm.wpk / cm.wg)
    print(cm.round(3).to_string(index=False))

    print("\n## 4. Embedding std (E9, m=1): initial norm vs norm at grokking (Omnigrok small vs large init)")
    e9 = df[(df.exp == "E9") & (df.m == 1)]
    print(e9.groupby(["emb_std", "H"])[["total0", "total_peak", "total_grok", "emb0", "emb_peakmax", "emb_grok", "t_grok"]].median().round(2).to_string())

    # ---------- 5. Within-cell: does the H8-H1 norm gap at grokking track d? ----------
    print("\n## 5. Within-cell association with d (E10, centred within cell, pooled; Spearman)")
    j10 = j[j.exp == "E10"].copy()
    for k in ("Dlog_total_grok", "Dlog_emb_grok", "Dlog_qkv_grok", "Dlog_total_peak", "Dlog_rate"):
        g = j10.groupby("cell")
        x = j10[k] - g[k].transform("mean"); y = j10.d - g.d.transform("mean")
        print(f"  {k:18s} rho {spearmanr(x, y, nan_policy='omit')[0]:+.3f}")
    print("  cell level (8 cells, means):")
    c10 = j10.groupby("cell")[["d", "Dlog_total_grok", "Dlog_emb_grok", "Dlog_qkv_grok", "Dlog_rate", "Dlog_total_peak"]].mean()
    for k in c10.columns[1:]:
        print(f"    {k:18s} Spearman with d {spearmanr(c10[k], c10.d)[0]:+.2f}")
    print(c10.round(4).to_string())


def trajectories(cells):
    """Median norm trajectories (every 250 steps) for selected E10 cells, by H."""
    out = []
    for fn in glob.glob("runs/E10/*.json"):
        d = json.load(open(fn)); c = d["config"]; h = d["history"]
        key = (round(c["attn_scale_mult"], 3), round(c["qk_lr_mult"], 3))
        if key not in cells: continue
        for st, n in zip(h["step"], h["norm"]):
            if st % 250 == 0:
                out.append(dict(cell=cells[key], H=c["n_heads"], seed=c["seed"], step=st, emb=n["emb"], qkv=n["qkv"], ff=n["ff"],
                                unemb=n["unemb"], o=n["o"], total=n["total"], grok=d["summary"]["grok_step"]))
    return pd.DataFrame(out)


def traj_report():
    cells = {(1.0, 1.0): "base", (1.0, 2.828): "L+", (2.828, 1.0): "B2.83", (0.092, 1.0): "B0.092"}
    t = trajectories(cells)
    t.to_csv("logs/exploratory_norms_traj.csv", index=False)
    print("\n## 6. E10 median norm trajectories by H (runs still training at that step only; n in brackets)")
    print("   pure weight decay from init would give emb = 112.6 * exp(-0.001 t)")
    for cname in ("base", "L+", "B2.83", "B0.092"):
        g = t[t.cell == cname]
        print(f"\n  cell {cname}: median grok H1 {g[g.H==1].grok.median():.0f}, H8 {g[g.H==8].grok.median():.0f}")
        print("   step |  emb H1   emb H8 | qkv H1  qkv H8 |  ff H1   ff H8 | unemb H1 unemb H8 | n1 n8")
        for st in (0, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000):
            a = g[(g.step == st) & (g.H == 1)]; b = g[(g.step == st) & (g.H == 8)]
            if len(a) + len(b) == 0: continue
            f = lambda x, k: f"{x[k].median():7.2f}" if len(x) else "      -"
            print(f"  {st:5d} | {f(a,'emb')}  {f(b,'emb')} | {f(a,'qkv')} {f(b,'qkv')} | {f(a,'ff')} {f(b,'ff')} | {f(a,'unemb')}  {f(b,'unemb')}  | {len(a):2d} {len(b):2d}")


if __name__ == "__main__":
    main()
    traj_report()


def fixed_step_report(steps=(500, 1000, 1500, 2000)):
    """Non-circular check: norms at fixed steps that every run reaches before grokking, vs the slowdown d."""
    rows = []
    for e in ("E9", "E10", "R1"):
        for fn in glob.glob(f"runs/{e}/*.json"):
            d = json.load(open(fn)); c = d["config"]; s = d["summary"]; h = d["history"]
            if not s.get("grokked") or c.get("uniform_attn") or c["emb_init_std"] != 1.0 or c.get("seq", "ab") != "ab" or c["d_model"] != 128:
                continue
            st = list(h["step"]); r = dict(exp=e, cell=cell_of(c), seed=c["seed"], H=c["n_heads"], t=s["grok_step"])
            for k in steps:
                n = h["norm"][st.index(k)]
                r[f"emb{k}"], r[f"qkv{k}"], r[f"tot{k}"] = n["emb"], n["qkv"], n["total"]
            rows.append(r)
    df = pd.DataFrame(rows)
    print(f"\n## 7. Fixed-step norms (emb std 1.0, two tokens, d128; E9 + E10 + R1-Q; earliest grok in these runs: {df.t.min()})")
    a = df[df.H == 1].set_index(["exp", "cell", "seed"]); b = df[df.H == 8].set_index(["exp", "cell", "seed"])
    j = a.join(b, lsuffix="1", rsuffix="8", how="inner").reset_index()
    j["d"] = np.log(j.t8 / j.t1)
    print("  paired H8/H1 log ratios, mean over all pairs (n=%d):" % len(j))
    for k in steps:
        for g in ("emb", "qkv"):
            x = np.log(j[f"{g}{k}8"] / j[f"{g}{k}1"]); m_, lo, hi = boot_mean(x)
            print(f"    {g}@{k:4d}: {m_:+.4f} [{lo:+.4f}, {hi:+.4f}]  (H8/H1 {np.exp(m_):.3f})")
    print("  association with d: cell level (Spearman over cell means) / within cell (centred, pooled Spearman, 2000-resample seed bootstrap CI)")
    rng = np.random.default_rng(0)
    for k in steps:
        for g in ("emb", "qkv"):
            j["X"] = np.log(j[f"{g}{k}8"] / j[f"{g}{k}1"])
            cm = j.groupby(["exp", "cell"])[["X", "d"]].mean()
            gg = j.groupby(["exp", "cell"])
            xc = j.X - gg.X.transform("mean"); yc = j.d - gg.d.transform("mean")
            rho = spearmanr(xc, yc)[0]
            seeds = j.seed.unique(); bs = []
            for _ in range(2000):
                ss = rng.choice(seeds, len(seeds)); idx = np.concatenate([np.where(j.seed.values == s_)[0] for s_ in ss])
                bs.append(spearmanr(xc.values[idx], yc.values[idx])[0])
            print(f"    D log {g}@{k:4d}: cell rho {spearmanr(cm.X, cm.d)[0]:+.2f} (n cells {len(cm)}) | within rho {rho:+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
    # simple threshold model: t ~ k + ln(emb_k / c) / r, fit per H on E10 at k=2000
    print("  threshold model on E10 runs: log-time to grok after step 2000 vs log emb@2000 (OLS, all runs, per H)")
    e10 = df[df.exp == "E10"]
    for H, g in e10.groupby("H"):
        b_ = np.polyfit(np.log(g.emb2000), g.t - 2000, 1)
        r_ = np.corrcoef(np.log(g.emb2000), g.t - 2000)[0, 1]
        print(f"    H{H}: t - 2000 = {b_[0]:.0f} * ln(emb2000) + {b_[1]:.0f}; r = {r_:.2f} (pure decay at eta*lambda would give slope 1000)")


if __name__ == "__main__":
    fixed_step_report()


def e10_cells_emb():
    """E10 only: per-cell H8/H1 embedding-norm gap at fixed steps, matched pairs, and m/l exponents."""
    rows = []
    for fn in glob.glob("runs/E10/*.json"):
        d = json.load(open(fn)); c = d["config"]; h = d["history"]; st = list(h["step"])
        r = dict(m=round(c["attn_scale_mult"], 3), l=round(c["qk_lr_mult"], 3), seed=c["seed"], H=c["n_heads"], t=d["summary"]["grok_step"])
        for k in (1000, 2000):
            r[f"emb{k}"] = h["norm"][st.index(k)]["emb"]
        rows.append(r)
    df = pd.DataFrame(rows)
    w = df.pivot_table(index=["m", "l", "seed"], columns="H", values=["t", "emb1000", "emb2000"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]; w = w.reset_index()
    w["d"] = np.log(w.t_8 / w.t_1)
    for k in (1000, 2000):
        w[f"E{k}"] = np.log(w[f"emb{k}_8"] / w[f"emb{k}_1"])
    w["ml2"] = w.m * w.l ** 2
    names = {(0.092, 1.0): "B0.092", (1.0, 0.354): "L-", (0.354, 1.0): "B0.354", (2.828, 0.354): "M+", (1.0, 1.0): "base",
             (2.828, 1.0): "B2.83", (0.354, 2.828): "M-", (1.0, 2.828): "L+"}
    w["cell"] = [names[(a, b)] for a, b in zip(w.m, w.l)]
    print("\n## 8. E10 per cell: slowdown d vs H8/H1 embedding-norm gap at fixed steps (means over 20 seeds)")
    cm = w.groupby("cell").agg(ml2=("ml2", "first"), d=("d", "mean"), E1000=("E1000", "mean"), E2000=("E2000", "mean"),
                               emb2000_1=("emb2000_1", "median"), emb2000_8=("emb2000_8", "median")).sort_values("ml2")
    print(cm.round(4).to_string())
    print(f"  cell Spearman with d: E1000 {spearmanr(cm.E1000, cm.d)[0]:+.2f}, E2000 {spearmanr(cm.E2000, cm.d)[0]:+.2f}, ml2 {spearmanr(cm.ml2, cm.d)[0]:+.2f}")
    print("  matched pairs (equal m l^2), paired over seeds, mean difference [bootstrap 95% CI]:")
    for a_, b_ in (("M+", "B0.354"), ("M-", "B2.83"), ("M+", "B2.83"), ("M-", "B0.354")):
        A = w[w.cell == a_].set_index("seed"); B = w[w.cell == b_].set_index("seed")
        for k in ("d", "E2000"):
            m_, lo, hi = boot_mean((A[k] - B[k]).values)
            print(f"    {a_:6s} - {b_:6s} {k:6s}: {m_:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    X = np.c_[np.ones(len(w)), np.log10(w.m), np.log10(w.l)]
    for k in ("d", "E1000", "E2000"):
        b = np.linalg.lstsq(X, w[k], rcond=None)[0]
        print(f"  {k:6s} = {b[0]:+.4f} {b[1]:+.4f} log10 m {b[2]:+.4f} log10 l   (l:m {b[2]/b[1]:+.2f})")


if __name__ == "__main__":
    e10_cells_emb()
