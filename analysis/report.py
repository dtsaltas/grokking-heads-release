"""Analysis reports. One subcommand per experiment; each prints markdown and writes
tables (CSV) and figures (PNG + PDF) under results/.

    python -m analysis.report e0                # pilot gate -- run before anything else
    python -m analysis.report e1 [--runs runs]
    python -m analysis.report e2 | e2b | e3 | e4 | e6 | e7 | phases

All confirmatory analysis choices are fixed in PLAN.md section 6 (before data).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import survival as sv
from .load import load_exp, load_json, threshold_time
from .stats_util import compare, fmt_median, md_table, pmd, summarize

HCOL = {1: "#7fb2ee", 2: "#4f93e0", 4: "#2a78d6", 8: "#1d59a5", 16: "#123c73"}
BLUE, ORANGE, AQUA, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#6b6a66"
OUT = Path("results")


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 220, "font.size": 9, "axes.titlesize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984",
        "axes.labelcolor": "#2b2a28", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "legend.frameon": False, "axes.axisbelow": True,
    })


def _save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] results/{name}.png")


def _csv(df, name):
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)


def _clean(df):
    n0 = len(df)
    df = df[~df["diverged"].astype(bool)].copy()
    if len(df) < n0:
        print(f"NOTE: dropped {n0 - len(df)} diverged runs (reported, not analysed)")
    return df


def _cap(x, budget):
    return budget if not np.isfinite(x) else x


# ------------------------------------------------------------------------- E0
def cmd_e0(a):
    df = _clean(load_exp(a.runs, "E0"))
    tab = summarize(df, ["arm"])
    print("## E0 pilot\n"); print(md_table(tab[["arm", "n", "n_grok", "median", "q25", "q75"]]))
    base = tab.set_index("arm")
    if not all(f"H{h}|base" in base.index for h in (1, 8)):
        print("\n(Gate A not evaluated: the H1|base and H8|base arms have not been run yet. "
              "Run `python -m grokkit.run mvp go 0 --workers 2` first.)")
        return
    ok_grok = all(base.loc[f"H{h}|base", "n_grok"] == base.loc[f"H{h}|base", "n"] for h in (1, 8))
    m1, m8 = base.loc["H1|base", "median"], base.loc["H8|base", "median"]
    ok_range = all(1000 <= m <= 8000 for m in (m1, m8))
    ok_dir = m1 < m8
    print("\n### Gate (PLAN.md 5.0) -- all three must hold before E1 is run")
    print(f"- all base runs grok within budget: {'PASS' if ok_grok else 'FAIL'}")
    print(f"- both medians in [1000, 8000] steps (drafts: ~3.1k / ~4.0k at 25%): "
          f"{'PASS' if ok_range else 'FAIL'}  (H1={m1:.0f}, H8={m8:.0f})")
    print(f"- direction H=1 faster than H=8: {'PASS' if ok_dir else 'FAIL'}")
    w = df[df["arm"].isin(["H1|base", "H8|base"])].pivot_table(index="seed", columns="n_heads", values="time")
    wins = int((w[1] < w[8]).sum()); ties = int((w[1] == w[8]).sum())
    ratio = m8 / m1
    print(f"- paired seeds where H=1 groks first: {wins}/{len(w)} (ties {ties}); median ratio H8/H1 = {ratio:.2f}")
    go = ok_grok and ok_range and ok_dir and ratio >= 1.10 and wins >= 7
    print("\n**GATE A: " + ("PASS -> run MVP stage 1 (the real go/no-go is gate B after it)**" if go else
          "NOT PASSED -> do not run stage 1 yet; diagnose using the variant arms above**"))
    print("\nIf a gate fails: do NOT tune until H=1<H=8 appears. Diagnose (variants above show which "
          "recipe choice matters), fix the *default*, log the change in PLAN.md 'Deviations', re-run E0.")
    print(f"\nwall time / run (median): {df['wall_s'].median():.1f}s  -> sizing for the full plan")


# ------------------------------------------------------------------------- E1
def _contrasts(df, col, ref, others, strata, label):
    rows = []
    for o in others:
        r = compare(df, col, ref, o, strata=strata, n_perm=a_perm)
        r["family"] = label
        rows.append(r)
    return rows


a_perm = 5000


def cmd_e1(a, exp="E1"):
    global a_perm
    a_perm = a.n_perm
    df = _clean(load_exp(a.runs, exp))
    _style()
    tab = summarize(df, ["frac", "n_heads"])
    tab["median_str"] = [fmt_median(m, b) for m, b in zip(tab["median"], tab["budget"])]
    _csv(tab, f"{exp}_table")
    print(f"## {exp} head-count sweep (p={int(df['p'].iloc[0])}): KM median grokking step, n_grok/n\n")
    piv = tab.assign(cell=lambda d: d["median_str"] + " (" + d["n_grok"].astype(str) + "/" + d["n"].astype(str) + ")") \
             .pivot(index="n_heads", columns="frac", values="cell")
    print(piv.pipe(pmd))

    # --- primary confirmatory contrast: H=8 vs H=1, stratified by fraction, paired by seed
    d81 = df[df["n_heads"].isin([1, 8])]
    prim = compare(d81, "n_heads", 1, 8, strata="frac", n_perm=a.n_perm)
    cx = sv.cox_fit(d81["time"], d81["event"], np.log2(d81["n_heads"]), strata=d81["frac"])
    print("\n### PRIMARY (pre-registered): H=8 vs H=1, stratified by fraction, seed-paired")
    print(f"- stratified log-rank z = {prim['logrank_z']:.2f}, paired-permutation p = {prim['perm_p']:.4g}"
          f"  (z<0: H=8 slower)")
    print(f"- geometric-mean ratio of per-fraction KM medians (H8/H1) = {prim.get('median_ratio', np.nan):.3f};"
          f" RMST ratio = {prim['rmst_ratio']:.3f}")
    print(f"- Cox HR for H=8 vs H=1 (per 3 doublings) = {np.exp(3 * cx['coef'][0]):.3f}"
          f"  [{np.exp(3 * (cx['coef'][0] - 1.96 * cx['se'][0])):.3f}, {np.exp(3 * (cx['coef'][0] + 1.96 * cx['se'][0])):.3f}]")

    # --- dose response over all H
    cxa = sv.cox_fit(df["time"], df["event"], np.log2(df["n_heads"]), strata=df["frac"])
    print(f"- trend over H in {[int(x) for x in sorted(df['n_heads'].unique())]}: HR per doubling = {cxa['hr'][0]:.3f} "
          f"[{cxa['hr_lo'][0]:.3f}, {cxa['hr_hi'][0]:.3f}], p = {cxa['p'][0]:.3g}  (HR<1: slower)")

    # --- secondary families, Holm-adjusted
    rows = []
    for f in sorted(df["frac"].unique()):
        r = compare(df[df["frac"] == f], "n_heads", 1, 8, n_perm=a.n_perm)
        r["frac"] = f; r["family"] = "8v1 per fraction"; rows.append(r)
    fam1 = pd.DataFrame(rows); fam1["p_holm"] = sv.holm(fam1["perm_p"])
    rows = []
    for h in (2, 4, 16):
        if h not in set(df["n_heads"]):
            continue
        r = compare(df[df["n_heads"].isin([1, h])], "n_heads", 1, h, strata="frac", n_perm=a.n_perm)
        r["family"] = "Hv1 pooled"; rows.append(r)
    fam2 = pd.DataFrame(rows)
    if len(fam2):
        fam2["p_holm"] = sv.holm(fam2["perm_p"])
    con = pd.concat([fam1, fam2], ignore_index=True)
    _csv(con, f"{exp}_contrasts")
    if exp == "E1":
        n_f = len(fam1)
        n_sig = int(((fam1["perm_p"] < 0.05) & (fam1["rmst_ratio"] > 1.0)).sum())
        gate_b = prim["perm_p"] < 0.05 and prim["rmst_ratio"] >= 1.10 and n_sig >= int(np.ceil(n_f / 2))
        print(f"\n**GATE B (go/no-go): primary p = {prim['perm_p']:.4g} (need < 0.05); pooled RMST ratio = "
              f"{prim['rmst_ratio']:.3f} (need >= 1.10); fractions individually significant in the same direction: "
              f"{n_sig}/{n_f} (need >= {int(np.ceil(n_f / 2))})**")
        print("**-> " + ("GO: run stages 2 and 3 (the 'why'), then 4 to 6." if gate_b else
              "NO-GO: stop. Do not run stages 2 to 6. The drafts' effect did not hold up under the clean protocol; "
              "write it up in RUNLOG.md and move to a different line of inquiry.") + "**")
    show = ["family", "frac", "a", "b", "grok_a", "grok_b", "median_ratio", "median_ratio_lo",
            "median_ratio_hi", "rmst_ratio", "logrank_z", "perm_p", "p_holm"]
    print("\n### Secondary contrasts (Holm within family). ratio > 1 = slower than H=1\n")
    print(md_table(con[[c for c in show if c in con.columns]]))

    # --- threshold robustness
    print("\n### Threshold robustness (H=8 vs H=1, stratified, seed-paired)")
    for thr in ("t50", "t90", "t95", "t99"):
        t, e = threshold_time(d81, thr)
        tmp = d81.assign(time=t, event=e)
        r = compare(tmp, "n_heads", 1, 8, strata="frac", n_perm=min(a.n_perm, 2000))
        print(f"- {thr}: z = {r['logrank_z']:.2f}, p = {r['perm_p']:.4g}, RMST ratio = {r['rmst_ratio']:.3f}")

    # --- figure
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.3))
    d25 = df[np.isclose(df["frac"], 0.25)]
    for h in sorted(d25["n_heads"].unique()):
        g = d25[d25["n_heads"] == h]
        tt, ss = sv.km_curve(g["time"], g["event"])
        ax[0].step(np.r_[tt, g["max_steps"].max()], np.r_[1 - ss, 1 - ss[-1]], where="post",
                   color=HCOL[h], lw=1.6, label=f"H={h}")
    ax[0].set(xlabel="step", ylabel="fraction of seeds grokked", title="25% training data", ylim=(0, 1.02))
    ax[0].legend(loc="lower right")
    for h in sorted(tab["n_heads"].unique()):
        g = tab[tab["n_heads"] == h].sort_values("frac")
        ax[1].plot(g["frac"] * 100, [_cap(m, b) for m, b in zip(g["median"], g["budget"])], "o-",
                   color=HCOL[h], lw=1.6, ms=4, label=f"H={h}")
    ax[1].set(xlabel="training data (%)", ylabel="median grokking step", yscale="log", title="Median vs data")
    r8 = fam1.sort_values("frac")
    x = r8["frac"] * 100
    ax[2].axhline(1, color=MUTED, lw=1)
    lo = np.where(np.isfinite(r8["median_ratio_lo"]), r8["median_ratio_lo"], r8["rmst_ratio_lo"])
    hi = np.where(np.isfinite(r8["median_ratio_hi"]), r8["median_ratio_hi"], r8["rmst_ratio_hi"])
    ratio = np.where(np.isfinite(r8["median_ratio"]), r8["median_ratio"], r8["rmst_ratio"])
    ax[2].errorbar(x, ratio, yerr=[ratio - lo, hi - ratio], fmt="o", color=BLUE, capsize=3, ms=5)
    ax[2].set(xlabel="training data (%)", ylabel="H=8 / H=1 (KM median)", title="Slowdown of 8 heads",
              ylim=(0.8, None))
    _save(fig, f"{exp}_headcount")


# ------------------------------------------------------------------------- E2
def cmd_e2(a):
    df = _clean(load_exp(a.runs, "E2"))
    _style()
    df["variant"] = df["arm"].str.split("|", n=1).str[1]
    rows = []
    for v, g in df.groupby("variant", sort=False):
        r = compare(g, "n_heads", 1, 8, n_perm=min(a.n_perm, 3000))
        s1 = summarize(g[g["n_heads"] == 1], ["arm"]).iloc[0]
        s8 = summarize(g[g["n_heads"] == 8], ["arm"]).iloc[0]
        rows.append({"variant": v, "grok1": f"{s1.n_grok}/{s1.n}", "grok8": f"{s8.n_grok}/{s8.n}",
                     "median_H1": s1["median"], "median_H8": s8["median"],
                     "ratio": r.get("median_ratio", np.nan), "lo": r.get("median_ratio_lo", np.nan),
                     "hi": r.get("median_ratio_hi", np.nan), "rmst_ratio": r["rmst_ratio"],
                     "z": r["logrank_z"], "perm_p": r["perm_p"]})
    t = pd.DataFrame(rows); t["p_holm"] = sv.holm(t["perm_p"])
    _csv(t, "E2_ofat")
    print("## E2 one-factor-at-a-time robustness (25% data): does H=1 stay faster than H=8?\n")
    print(md_table(t))
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(t) + 1))
    y = np.arange(len(t))[::-1]
    r_ = np.where(np.isfinite(t["ratio"]), t["ratio"], t["rmst_ratio"])
    lo = np.where(np.isfinite(t["lo"]), t["lo"], r_); hi = np.where(np.isfinite(t["hi"]), t["hi"], r_)
    ax.axvline(1, color=MUTED, lw=1)
    ax.errorbar(r_, y, xerr=[np.maximum(r_ - lo, 0), np.maximum(hi - r_, 0)], fmt="o", color=BLUE, capsize=2, ms=4)
    ax.set_yticks(y); ax.set_yticklabels(t["variant"])
    ax.set(xlabel="H=8 / H=1 grokking-time ratio (>1: 8 heads slower)")
    _save(fig, "E2_ofat")


def cmd_e2b(a):
    df = _clean(load_exp(a.runs, "E2b"))
    df["H"] = df["n_heads"]
    tab = summarize(df, ["lr", "wd", "H"])
    tab["cell"] = [f"{fmt_median(m, b)} ({g}/{n})" for m, b, g, n in zip(tab["median"], tab["budget"], tab["n_grok"], tab["n"])]
    print("## E2b lr x wd grid, median grokking step (n_grok/n)\n")
    print(tab.pivot_table(index=["lr", "wd"], columns="H", values="cell", aggfunc="first").pipe(pmd))
    print("\nBest cell per head count by RMST (optimistic for both: selected and evaluated on same 5 seeds):")
    for h, g in tab.groupby("H"):
        b = g.sort_values("rmst").iloc[0]
        print(f"- H={h}: lr={b.lr:g}, wd={b.wd:g}, RMST={b.rmst:.0f}, median={fmt_median(b['median'], b.budget)}")
    _csv(tab, "E2b_grid")


# ------------------------------------------------------------------------- E3
def _cox_models(df, title):
    d = df.copy()
    lH, ldh, ldm = np.log2(d["n_heads"]), np.log2(d["d_head"]), np.log2(d["d_model"])
    ltot, lratio = np.log2(d["total_attn_dim"]), np.log2(d["attn_ratio"])
    models = {
        "log2 H": [lH], "log2 d_head": [ldh], "log2(H*d_head) [total attn dim]": [ltot],
        "log2(H*d_head/d_model) [ratio]": [lratio], "log2 H + log2 d_head": [lH, ldh],
        "log2 H + log2(H*d_head/d_model)": [lH, lratio],
        "log2 d_head + log2 d_model": [ldh, ldm],
        "log2 H + log2 d_head + log2 d_model": [lH, ldh, ldm],
    }
    rows = []
    for name, cols in models.items():
        Xm = np.column_stack(cols)
        Xc = Xm - Xm.mean(0)
        if np.linalg.matrix_rank(Xc, tol=1e-8) < Xm.shape[1]:
            continue        # constant or collinear covariates in this data subset: not identifiable
        try:
            r = sv.cox_fit(d["time"], d["event"], Xm)
        except np.linalg.LinAlgError:
            continue
        rows.append({"model": name, "k": len(cols), "loglik": r["loglik"], "AIC": r["aic"],
                     "coef(log2 HR)": ", ".join(f"{c:+.3f}" for c in r["coef"]),
                     "se": ", ".join(f"{s:.3f}" for s in r["se"])})
    t = pd.DataFrame(rows); t["dAIC"] = t["AIC"] - t["AIC"].min()
    print(f"\n### {title}: Cox models on grokking time (HR<1 = slower). Lower AIC = better.\n")
    print(md_table(t.sort_values("AIC")))
    return t


def cmd_e3(a):
    _style()
    df = _clean(load_exp(a.runs, "E3"))
    try:
        df3b = _clean(load_exp(a.runs, "E3b"))
        both = pd.concat([df, df3b], ignore_index=True)
    except Exception:   # noqa: BLE001
        both = df
    tab = summarize(df, ["n_heads", "d_head"])
    tab["cell"] = [f"{fmt_median(m, b)} ({g}/{n})" for m, b, g, n in zip(tab["median"], tab["budget"], tab["n_grok"], tab["n"])]
    _csv(tab, "E3_grid")
    print("## E3 head count x head dimension (d_model=128, d_ff=512): median grokking step (n_grok/n)\n")
    print(tab.pivot(index="n_heads", columns="d_head", values="cell").pipe(pmd))
    print("\nThe anti-diagonal H*d_head = 128 is the original fixed-width sweep (identical init across H).")
    _cox_models(df, "E3 (d_model = 128)")
    if len(both) > len(df):
        _cox_models(both, "E3 + E3b (d_model in {64,128,256})")
    # heatmap
    Hs = sorted(df["n_heads"].unique()); Ds = sorted(df["d_head"].unique())
    M = np.full((len(Hs), len(Ds)), np.nan); L = [[""] * len(Ds) for _ in Hs]
    for _, r in tab.iterrows():
        i, j = Hs.index(r.n_heads), Ds.index(r.d_head)
        M[i, j] = np.log10(_cap(r["median"], r["budget"]))
        L[i][j] = fmt_median(r["median"], r["budget"])
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    im = ax.imshow(M, cmap="Blues", aspect="auto", origin="lower")
    for i in range(len(Hs)):
        for j in range(len(Ds)):
            ax.text(j, i, L[i][j], ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > np.nanmean(M) else "#0b0b0b")
    ax.set_xticks(range(len(Ds))); ax.set_xticklabels(Ds); ax.set_yticks(range(len(Hs))); ax.set_yticklabels(Hs)
    ax.set(xlabel="head dimension d_head\n(orange outline: H x d_head = 128, the original fixed-width sweep)",
           ylabel="number of heads H", title="Median grokking step (25% data)")
    ax.grid(False)
    for i, h in enumerate(Hs):
        if 128 // h in Ds:
            ax.add_patch(plt.Rectangle((Ds.index(128 // h) - .5, i - .5), 1, 1, fill=False, ec=ORANGE, lw=1.8))
    _save(fig, "E3_grid")


# ------------------------------------------------------------------------- E4
def cmd_e4(a):
    df = _clean(load_exp(a.runs, "E4"))
    tab = summarize(df, ["attn_scale", "n_heads", "d_head"])
    tab["cell"] = [f"{fmt_median(m, b)} ({g}/{n})" for m, b, g, n in zip(tab["median"], tab["budget"], tab["n_grok"], tab["n"])]
    print("## E4 attention temperature inside the decoupled design\n")
    print(tab.pivot(index=["n_heads", "d_head"], columns="attn_scale", values="cell").pipe(pmd))
    rows = []
    for sc, g in df.groupby("attn_scale"):
        for dh in sorted(g["d_head"].unique()):
            gg = g[g["d_head"] == dh]
            if set(gg["n_heads"]) >= {1, 8}:
                r = compare(gg, "n_heads", 1, 8, n_perm=min(a.n_perm, 3000))
                rows.append({"scale": sc, "d_head": dh, "ratio_8v1": r.get("median_ratio", np.nan),
                             "rmst_ratio": r["rmst_ratio"], "z": r["logrank_z"], "perm_p": r["perm_p"]})
    t = pd.DataFrame(rows); t["p_holm"] = sv.holm(t["perm_p"])
    print("\n### H=8 vs H=1 at matched head dimension, per scaling rule (ratio>1: 8 heads slower)\n")
    print(md_table(t)); _csv(t, "E4_contrasts")


# ------------------------------------------------------------------------- E6
def cmd_e6(a):
    _style()
    df = _clean(load_exp(a.runs, "E6"))
    ctrl = df[df["arm"] == "control"]
    h1 = None
    try:
        e1 = load_exp(a.runs, "E1")
        h1 = e1[(e1["n_heads"] == 1) & np.isclose(e1["frac"], 0.25)]
    except Exception:   # noqa: BLE001
        pass
    rows = []
    order = (df.drop_duplicates("arm").assign(_k=lambda d: d["iv_keep"].fillna(99), _t=lambda d: d["iv_step"].fillna(-1))
             .sort_values(["_k", "iv_select", "_t"])["arm"].tolist())
    for arm in order:
        g = df[df["arm"] == arm]
        t0 = g["iv_step"].iloc[0]
        # Seeds in which generalisation had already begun before removal are excluded
        # from the arm AND its control counterpart (their pre-t0 trajectory is identical).
        if arm == "control":
            continue
        excl = set(ctrl.loc[ctrl["grok_step"].fillna(np.inf) < t0, "seed"])
        excl |= set(g.loc[g["pre_intervention_grok"].astype(bool), "seed"])
        gk = g[~g["seed"].isin(excl)]; ck = ctrl[~ctrl["seed"].isin(excl)]
        sub = pd.concat([ck.assign(arm_="control"), gk.assign(arm_=arm)])
        r = compare(sub, "arm_", "control", arm, n_perm=min(a.n_perm, 3000))
        s = summarize(gk, ["arm"]).iloc[0]; sc = summarize(ck, ["arm"]).iloc[0]
        row = {"arm": arm, "n_used": len(gk), "n_excluded": len(excl), "grok": f"{s.n_grok}/{s.n}",
               "median": s["median"], "control_median": sc["median"],
               "ratio_vs_control": r.get("median_ratio", np.nan), "rmst_ratio": r["rmst_ratio"],
               "z": r["logrank_z"], "perm_p": r["perm_p"]}
        if h1 is not None and len(h1):
            m1 = sv.km_quantile(h1["time"].to_numpy(float), h1["event"].to_numpy(bool))
            den = sc["median"] - m1
            row["recovery"] = (sc["median"] - s["median"]) / den if den > 0 else np.nan
        rows.append(row)
    t = pd.DataFrame(rows); t["p_holm"] = sv.holm(t["perm_p"])
    _csv(t, "E6_interventions")
    print("## E6 head removal in H=8 models (25% data)\n")
    print("ratio_vs_control < 1: removal made grokking FASTER. recovery = fraction of the "
          "H=8 -> H=1 gap closed (1 = becomes as fast as a native single-head model).\n")
    print(md_table(t))
    # figure: median by arm with reference lines
    fig, ax = plt.subplots(figsize=(6.2, 0.3 * len(t) + 1.2))
    y = np.arange(len(t))[::-1]
    ax.scatter(t["median"], y, color=BLUE, zorder=3, s=22)
    cm = ctrl["time"].median()
    ax.axvline(sv.km_quantile(ctrl["time"].to_numpy(float), ctrl["event"].to_numpy(bool)), color=ORANGE, lw=1.4)
    ax.text(ax.get_xlim()[1], y.max() + 0.7, "H=8 control", color=ORANGE, ha="right", va="bottom", fontsize=8)
    if h1 is not None and len(h1):
        ax.axvline(sv.km_quantile(h1["time"].to_numpy(float), h1["event"].to_numpy(bool)), color=AQUA, lw=1.4)
        ax.text(ax.get_xlim()[0], y.max() + 0.7, "native H=1", color=AQUA, ha="left", va="bottom", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(t["arm"]); ax.set(xlabel="median grokking step")
    _save(fig, "E6_interventions")


# ------------------------------------------------------------------------- E7
def cmd_e7(a):
    _style()
    df = _clean(load_exp(a.runs, "E7"))
    df["variant"] = df["arm"].str.split("|", n=1).str[1]
    tab = summarize(df, ["n_heads", "variant"])
    tab["cell"] = [f"{fmt_median(m, b)} ({g}/{n})" for m, b, g, n in zip(tab["median"], tab["budget"], tab["n_grok"], tab["n"])]
    print("## E7 dropout decomposition (25% data): median step (n_grok/n)\n")
    print(tab.pivot(index="variant", columns="n_heads", values="cell").pipe(pmd))
    rows = []
    for H in (1, 8):
        g = df[df["n_heads"] == H]
        for v in [x for x in g["variant"].unique() if x != "none"]:
            r = compare(g, "variant", "none", v, n_perm=min(a.n_perm, 3000))
            rows.append({"family": "dropout vs none", "H": H, "contrast": f"{v} / none", "ratio": r.get("median_ratio", np.nan),
                         "rmst_ratio": r["rmst_ratio"], "z": r["logrank_z"], "perm_p": r["perm_p"]})
    for v in df["variant"].unique():
        g = df[df["variant"] == v]
        r = compare(g, "n_heads", 1, 8, n_perm=min(a.n_perm, 3000))
        rows.append({"family": "H=8 vs H=1", "H": "both", "contrast": f"{v}: H8 / H1", "ratio": r.get("median_ratio", np.nan),
                     "rmst_ratio": r["rmst_ratio"], "z": r["logrank_z"], "perm_p": r["perm_p"]})
    for H in (1, 8):
        g = df[df["n_heads"] == H]
        for p_ in ("0.1", "0.2"):
            r = compare(g[g["variant"].isin([f"attn{p_}-indep", f"attn{p_}-shared"])], "variant",
                        f"attn{p_}-indep", f"attn{p_}-shared", n_perm=min(a.n_perm, 3000))
            rows.append({"family": "shared vs indep mask", "H": H, "contrast": f"attn{p_}: shared / indep", "ratio": r.get("median_ratio", np.nan),
                         "rmst_ratio": r["rmst_ratio"], "z": r["logrank_z"], "perm_p": r["perm_p"]})
    t = pd.DataFrame(rows)
    t["p_holm"] = t.groupby("family")["perm_p"].transform(lambda x: sv.holm(x.to_numpy()))
    print("\n### Contrasts (Holm within family). ratio<1 = numerator faster than denominator\n")
    print(md_table(t)); _csv(t, "E7_contrasts")


# ---------------------------------------------------------------------- phases
def cmd_phases(a):
    """Where does the delay live? memorisation time vs Fourier onset vs cleanup, H=1 vs H=8."""
    _style()
    df = _clean(load_exp(a.runs, "E1"))
    df = df[np.isclose(df["frac"], 0.25) & df["n_heads"].isin([1, 8]) & df["event"]]
    rows = []
    for _, r in df.iterrows():
        j = load_json(a.runs, "E1", r["run_id"])
        d = j["diag"]
        top = [x["emb_fourier"]["top_frac"] for x in d["diag"]]
        onset = next((s for s, v in zip(d["step"], top) if v >= 0.5), np.nan)
        last = d["diag"][-1]
        rows.append({"seed": r["seed"], "H": r["n_heads"], "t_mem": r["t_mem99"], "t_grok": r["grok_step"],
                     "delay": r["grok_step"] - r["t_mem99"], "t_fourier50": onset,
                     "fourier_to_grok": r["grok_step"] - onset,
                     "active_heads": int(sum(s > 0.05 for s in last["gate_std"])),
                     "gate_corr": last["gate_corr"], "top5_emb": top[-1]})
    t = pd.DataFrame(rows)
    _csv(t, "phases_per_run")
    piv = t.groupby("H")[["t_mem", "t_fourier50", "t_grok", "delay", "fourier_to_grok", "active_heads",
                          "gate_corr", "top5_emb"]].median()
    print("## Phase decomposition, H=1 vs H=8, 25% data (medians over seeds that grokked)\n")
    print(piv.pipe(pmd))
    print("\nPaired Wilcoxon (H=8 vs H=1 over seeds):")
    wide = t.pivot(index="seed", columns="H")
    for c in ("t_mem", "t_fourier50", "delay", "fourier_to_grok", "t_grok"):
        x, y = wide[c][1], wide[c][8]
        m = x.notna() & y.notna()
        if m.sum() > 5:
            w = stats.wilcoxon(y[m], x[m])
            print(f"- {c}: median diff (8-1) = {np.median(y[m] - x[m]):.0f} steps, p = {w.pvalue:.3g}, n = {int(m.sum())}")
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for h, col in ((1, HCOL[1]), (8, HCOL[8])):
        g = t[t["H"] == h]
        ax.scatter(g["t_fourier50"], g["t_grok"], color=col, s=18, label=f"H={h}")
    ax.set(xlabel="Fourier onset (top-5 embedding freqs >= 50% power), step", ylabel="grokking step")
    ax.legend(); _save(fig, "phases")


# ------------------------------------------------------------------------- E5
def cmd_e5(a):
    """Uniform-attention control. Predictions: (1) H=1 and H=8 trajectories are identical;
    (2) uniform attention groks faster than learned attention (Yildirim 2026)."""
    df = _clean(load_exp(a.runs, "E5"))
    df["variant"] = df["arm"].str.split("|", n=1).str[1]
    tab = summarize(df, ["variant", "n_heads"])
    tab["cell"] = [f"{fmt_median(m, b)} ({g}/{n})" for m, b, g, n in zip(tab["median"], tab["budget"], tab["n_grok"], tab["n"])]
    print("## E5 uniform-attention control (25% data): median grokking step (n_grok/n)\n")
    print(tab.pivot(index="variant", columns="n_heads", values="cell").pipe(pmd))
    print("\n### (1) H=1 vs H=8 under uniform attention: identical function, identical init")
    wide = df.pivot_table(index=["variant", "seed"], columns="n_heads", values="time")
    d = (wide[8] - wide[1]).abs()
    print(f"- seeds with identical grokking step: {(d == 0).mean():.0%};  max |difference| = {d.max():.0f} steps "
          f"(floating-point reassociation can move a threshold crossing by a few evals; anything larger is a bug)")
    for v, g in df.groupby("variant"):
        r = compare(g, "n_heads", 1, 8, n_perm=min(a.n_perm, 3000))
        lo, hi = r.get("rmst_ratio_lo", np.nan), r.get("rmst_ratio_hi", np.nan)
        eq = "inside" if (lo >= 0.91 and hi <= 1.10) else "NOT inside"
        print(f"- {v}: RMST ratio H8/H1 = {r['rmst_ratio']:.3f} [{lo:.3f}, {hi:.3f}] -> {eq} the [0.91, 1.10] equivalence margin")
    try:
        e1 = load_exp(a.runs, "E1")
        e1 = e1[np.isclose(e1["frac"], 0.25) & e1["n_heads"].isin([1, 8])]
    except Exception:   # noqa: BLE001
        e1 = None
    if e1 is not None and len(e1):
        print("\n### (2) Uniform vs learned attention (same seeds, paired). ratio<1: uniform faster\n")
        rows = []
        for H in (1, 8):
            for v in sorted(df["variant"].unique()):
                sub = pd.concat([e1[e1["n_heads"] == H].assign(variant="learned"),
                                 df[(df["n_heads"] == H) & (df["variant"] == v)]])
                r = compare(sub, "variant", "learned", v, n_perm=min(a.n_perm, 3000))
                rows.append({"H": H, "uniform variant": v, "median_ratio": r.get("median_ratio", np.nan),
                             "rmst_ratio": r["rmst_ratio"], "z": r["logrank_z"], "perm_p": r["perm_p"]})
        t = pd.DataFrame(rows); t["p_holm"] = sv.holm(t["perm_p"])
        print(md_table(t)); _csv(t, "E5_uniform_vs_learned")


# ------------------------------------------------------------------------- E9
E9_EQ = (0.91, 1.10)          # equivalence margin on the ratio scale (same as every other experiment)


def _signflip_p(x, n_perm, seed=0):
    """Two-sided sign-flip permutation p for mean(x) == 0 (x: one value per seed)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    null = np.abs((rng.choice([-1.0, 1.0], size=(n_perm, len(x))) * x).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def _boot_ci(x, n_boot=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _e9_cell(emb, mult):
    return f"emb={emb:g}|mult={mult:.3g}"


def cmd_e9(a):
    """Scale moderators. Confirmatory analysis frozen in PREREG_E9.md section 5; do not edit after data."""
    from grokkit.experiments import E9_MULT_HI, E9_MULT_LO
    _style()
    df = _clean(load_exp(a.runs, "E9"))
    df["cell"] = df["arm"].str.split("|", n=1).str[1]
    n_perm = max(a.n_perm, 10000)

    # --- per-cell table (secondary: H8 vs H1 in each cell, Holm over 8 cells)
    rows = []
    for cell, g in df.groupby("cell", sort=False):
        r = compare(g, "n_heads", 1, 8, n_perm=min(a.n_perm, 3000))
        s1 = summarize(g[g["n_heads"] == 1], ["arm"]).iloc[0]
        s8 = summarize(g[g["n_heads"] == 8], ["arm"]).iloc[0]
        lo, hi = r.get("rmst_ratio_lo", np.nan), r.get("rmst_ratio_hi", np.nan)
        rows.append({"cell": cell, "emb": g["emb_init_std"].iloc[0], "mult": g["attn_scale_mult"].iloc[0],
                     "grok1": f"{s1.n_grok}/{s1.n}", "grok8": f"{s8.n_grok}/{s8.n}",
                     "median_H1": s1["median"], "median_H8": s8["median"],
                     "ratio": r.get("median_ratio", np.nan), "lo": r.get("median_ratio_lo", np.nan),
                     "hi": r.get("median_ratio_hi", np.nan), "rmst_ratio": r["rmst_ratio"],
                     "rmst_lo": lo, "rmst_hi": hi, "perm_p": r["perm_p"],
                     "equiv": "inside" if (lo >= E9_EQ[0] and hi <= E9_EQ[1]) else ""})
    t = pd.DataFrame(rows); t["p_holm"] = sv.holm(t["perm_p"])
    try:
        cal = pd.read_csv(OUT / "E9_init_calibration.csv")
        gap = cal.groupby(["emb_init_std", "attn_scale_mult"])["gap_rel_base"].mean()
        t["init_gap_rel"] = [float(gap.loc[(e, m)]) if (e, m) in gap.index else np.nan
                             for e, m in zip(t["emb"], t["mult"])]
    except FileNotFoundError:
        print("NOTE: results/E9_init_calibration.csv missing; run scripts/calibrate_e9.py")
        t["init_gap_rel"] = np.nan
    _csv(t, "E9_cells")
    n_cens = int((~df["event"]).sum())
    print(f"## E9 scale moderators (25% data, budget 30k). Censored runs: {n_cens} of {len(df)} "
          f"(censored times enter at the budget)\n")
    print(md_table(t.drop(columns=["emb", "mult"])))

    # --- per-seed log ratio d = log(t8 / t1) in every cell (capped times)
    wide = df.pivot_table(index=["cell", "seed"], columns="n_heads", values="time")
    d = np.log(wide[8] / wide[1]).unstack("cell")          # rows: seed, cols: cell
    d = d.dropna()
    print(f"\nPer-seed log(t8/t1): {len(d)} complete seeds.")

    def slope_test(cells, xs, name):
        cols = [_e9_cell(*c) for c in cells]
        x = np.log10(np.asarray(xs, float)); xc = x - x.mean()
        sl = (d[cols].to_numpy() * xc).sum(1) / (xc ** 2).sum()     # per-seed OLS slope
        lo, hi = _boot_ci(sl)
        return {"test": name, "estimate": sl.mean(), "lo": lo, "hi": hi,
                "exp_est": float(np.exp(sl.mean())), "p": _signflip_p(sl, n_perm)}

    def contrast_test(w, name):
        v = sum(c * d[_e9_cell(*k)].to_numpy() for k, c in w.items())
        lo, hi = _boot_ci(v)
        eq = "inside" if (np.exp(lo) >= E9_EQ[0] and np.exp(hi) <= E9_EQ[1]) else ""
        return {"test": name, "estimate": v.mean(), "lo": lo, "hi": hi,
                "exp_est": float(np.exp(v.mean())), "p": _signflip_p(v, n_perm), "equiv": eq}

    HH, LL = (1.0, 1.0), (0.3, 1.0)                 # (emb, mult): large emb + base logits ; small emb + base mult
    HL, LH = (1.0, E9_MULT_LO), (0.3, E9_MULT_HI)   # large emb + small logits ; small emb + restored logits
    prim = [
        slope_test([(1.0, 1.0), (0.3, 1.0), (0.1, 1.0), (0.02, 1.0)], [1.0, 0.3, 0.1, 0.02],
                   "A: slope of log ratio on log10(emb_std), mult=1"),
        slope_test([(1.0, E9_MULT_LO), (1.0, 8 ** -0.5), (1.0, 1.0), (1.0, 8 ** 0.5)],
                   [E9_MULT_LO, 8 ** -0.5, 1.0, 8 ** 0.5],
                   "B: slope of log ratio on log10(mult), emb_std=1"),
        contrast_test({HH: .5, LH: .5, HL: -.5, LL: -.5}, "C1: logit-scale effect (base vs 0.092x logits), averaged over emb"),
        contrast_test({HH: .5, HL: .5, LH: -.5, LL: -.5}, "C2: embedding effect (emb 1.0 vs 0.3), averaged over logit scale"),
    ]
    P = pd.DataFrame(prim); P["p_holm"] = sv.holm(P["p"])
    print(f"\n### Confirmatory tests (PREREG_E9.md section 5.1; sign-flip permutation over seeds, "
          f"{n_perm} perms; Holm over these 4). Estimates are on the log-ratio scale; "
          f"'exp_est' = exp(estimate): factor by which H8/H1 changes per 10x (A, B) or between levels (C).\n")
    print(md_table(P))
    S = pd.DataFrame([contrast_test({HH: 1, HL: -1, LH: -1, LL: 1}, "C3: interaction (secondary)")])
    print("\n### Secondary\n"); print(md_table(S))
    _csv(pd.concat([P, S], ignore_index=True), "E9_tests")

    # --- verdicts from the claims table (PREREG_E9.md section 6)
    sig = dict(zip(["A", "B", "C1", "C2"], P["p_holm"] < 0.05))
    eqv = dict(zip(["C1", "C2"], P["equiv"].iloc[2:4] == "inside"))
    print("\n### Claims-table verdict")
    for i, (k, name) in enumerate((("A", "embedding dose-response"), ("B", "logit-scale dose-response"))):
        direction = "ratio larger with larger scale" if P["estimate"].iloc[i] > 0 else "ratio SMALLER with larger scale"
        print(f"- {k} ({name}): {'significant, ' + direction if sig[k] else 'not significant'}")
    if sig["C1"] and not sig["C2"]:
        v = "logit scale carries the moderation" + (" (embedding effect inside the equivalence margin)" if eqv["C2"]
                                                    else "; embedding effect not significant but NOT shown absent")
    elif sig["C2"] and not sig["C1"]:
        v = "embedding scale moderates through something other than the initial logit scale"
    elif sig["C1"] and sig["C2"]:
        v = "both factors moderate the effect"
    else:
        v = "inconclusive: neither 2x2 factor significant"
    print(f"- 2x2 (C1, C2): {v}")

    # --- figure: H8/H1 ratio against initial logit scale, one marker per cell
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    fam = {c: ("A: emb_std" if m == 1.0 and e != 1.0 else "B: mult" if e == 1.0 and m != 1.0
               else "base" if (e, m) == (1.0, 1.0) else "C: emb 0.3, mult 10.9")
           for c, e, m in zip(t["cell"], t["emb"], t["mult"])}
    col = {"A: emb_std": BLUE, "B: mult": ORANGE, "base": "#2b2a28", "C: emb 0.3, mult 10.9": AQUA}
    r_ = np.where(np.isfinite(t["ratio"]), t["ratio"], t["rmst_ratio"])
    lo = np.where(np.isfinite(t["lo"]), t["lo"], t["rmst_lo"]); hi = np.where(np.isfinite(t["hi"]), t["hi"], t["rmst_hi"])
    ax.axhline(1, color=MUTED, lw=1)
    for f in col:
        m = np.array([fam[c] == f for c in t["cell"]])
        if m.any():
            ax.errorbar(t["init_gap_rel"][m], r_[m], yerr=[np.maximum(r_[m] - lo[m], 0), np.maximum(hi[m] - r_[m], 0)],
                        fmt="o", color=col[f], capsize=2, ms=4, label=f)
    ax.set_xscale("log")
    ax.set(xlabel="initial attention-logit scale (RMS gap, relative to base)",
           ylabel="H=8 / H=1 grokking-time ratio", title="E9: head-count slowdown vs logit scale")
    ax.legend(fontsize=7)
    _save(fig, "E9_scale")


# ------------------------------------------------------------------------- R1 (revision 1)
def cmd_r1(a):
    """Revision-1 experiment. Confirmatory analysis frozen in PREREG_R1.md section 4; do not edit after data."""
    df = _clean(load_exp(a.runs, "R1"))
    df["family"] = df["arm"].str.split("|").str[0]
    df["rep"] = df["arm"].str.endswith("|rep")
    n_perm = max(a.n_perm, 10000)
    print(f"## R1 revision experiment. Runs: {len(df)}, censored: {int((~df['event']).sum())} "
          f"(censored times enter at the budget)\n")

    def dvec(g):
        w = g.pivot_table(index="seed", columns="n_heads", values="time")
        return np.log(w[8] / w[1]).dropna()

    # --- per-cell table (secondary)
    rows = []
    for (fam, rep), g in df.groupby(["family", "rep"], sort=False):
        r = compare(g, "n_heads", 1, 8, n_perm=min(a.n_perm, 3000))
        s1 = summarize(g[g["n_heads"] == 1], ["arm"]).iloc[0]
        s8 = summarize(g[g["n_heads"] == 8], ["arm"]).iloc[0]
        lo, hi = r.get("rmst_ratio_lo", np.nan), r.get("rmst_ratio_hi", np.nan)
        rows.append({"cell": fam + (" (repeat)" if rep else ""), "grok1": f"{s1.n_grok}/{s1.n}",
                     "grok8": f"{s8.n_grok}/{s8.n}", "median_H1": s1["median"], "median_H8": s8["median"],
                     "ratio": r.get("median_ratio", np.nan), "lo": r.get("median_ratio_lo", np.nan),
                     "hi": r.get("median_ratio_hi", np.nan), "rmst_ratio": r["rmst_ratio"], "rmst_lo": lo,
                     "rmst_hi": hi, "perm_p": r["perm_p"],
                     "equiv": "inside" if (lo >= E9_EQ[0] and hi <= E9_EQ[1]) else ""})
    t = pd.DataFrame(rows); t["p_holm"] = sv.holm(t["perm_p"])
    _csv(t, "R1_cells")
    print(md_table(t))

    # --- confirmatory tests (Holm over 5)
    def one(v, name, pred):
        lo, hi = _boot_ci(v)
        eq = "inside" if (np.exp(lo) >= E9_EQ[0] and np.exp(hi) <= E9_EQ[1]) else ""
        return {"test": name, "prediction": pred, "n_seeds": len(v), "estimate": float(np.mean(v)), "lo": lo,
                "hi": hi, "exp_est": float(np.exp(np.mean(v))), "p": _signflip_p(np.asarray(v), n_perm), "equiv": eq}
    A = df[(df["family"] == "A") & ~df["rep"]]
    Q = {k: dvec(df[df["family"] == f"Q:{k}"]) for k in ("T-", "T+", "L-", "L+")}
    tests = [
        one(dvec(A).to_numpy(), "R1-A: H8 vs H1, fresh seeds 20-39 (log ratio)", "> 0"),
        one(dvec(df[df["family"] == "W"]).to_numpy(), "R1-W: H8 vs H1, d_model 256", "> 0"),
        one(dvec(df[df["family"] == "T"]).to_numpy(), "R1-T: H8 vs H1, 3 tokens, causal, readout '='", "> 0"),
        one((Q["T+"] - Q["T-"]).dropna().to_numpy(), "R1-QT: temperature effect, T+ minus T- (q/k step matched)", "two-sided"),
        one((Q["L+"] - Q["L-"]).dropna().to_numpy(), "R1-QL: q/k learning-rate effect, L+ minus L- (temperature fixed)", "two-sided"),
    ]
    P = pd.DataFrame(tests); P["p_holm"] = sv.holm(P["p"])
    _csv(P, "R1_tests")
    print(f"\n### Confirmatory tests (PREREG_R1.md 4.1; sign-flip over seeds, {n_perm} flips, Holm over 5)\n")
    print(md_table(P))

    # --- noise floor (secondary): same configs run twice in this session
    w = df[df["family"] == "A"].pivot_table(index=["seed", "n_heads"], columns="rep", values="time")
    dd = (w[True] - w[False]).abs()
    print(f"\n### Same-seed repeat (family A, run twice): |delta t| median {dd.median():.0f}, p90 {dd.quantile(.9):.0f}, "
          f"max {dd.max():.0f} steps; identical in {(dd == 0).mean():.0%} of {len(dd)} runs; "
          f"Pearson r = {np.corrcoef(w[True], w[False])[0, 1]:.2f}")
    rep = dvec(df[(df["family"] == "A") & df["rep"]])
    print(f"- H8/H1 in the repeat: geometric-mean ratio {np.exp(rep.mean()):.3f} vs {np.exp(dvec(A).mean()):.3f} in the first run")


# ------------------------------------------------------------------------- E8
def cmd_e8p(a):
    """S5 pilot: read this BEFORE setting S5_BUDGET / fractions in grokkit/experiments.py."""
    df = _clean(load_exp(a.runs, "E8p"))
    tab = summarize(df, ["arm"])
    tab["cell"] = [f"{fmt_median(m, b)} ({g}/{n})" for m, b, g, n in zip(tab["median"], tab["budget"], tab["n_grok"], tab["n"])]
    print("## E8p S5 pilot (30% data, budget 60k): median step (n_grok/n)\n")
    print(md_table(tab[["arm", "n", "n_grok", "median", "q75", "cell"]]))
    g = df[df["event"]]
    if len(g):
        worst = float(g["time"].max())
        print(f"\nslowest grok among learned+uniform arms: {worst:.0f} steps. Suggested S5_BUDGET = "
              f"{int(np.ceil(2 * worst / 10000) * 10000)} (2x the slowest, rounded up to 10k).")
    learned = tab[tab["arm"].str.endswith("learned")]
    print("\nGate: the learned baseline must grok in most seeds within budget, otherwise E8 is uninformative "
          "(then try 50% data or a larger budget in the PILOT, seeds 1000+, never on E8 seeds).")
    print(f"learned arms grokked: {int(learned['n_grok'].sum())}/{int(learned['n'].sum())}")


def cmd_e8(a):
    print("(S5 task; Fourier quantities are not meaningful and are not computed)")
    cmd_e1(a, "E8")


def _e10():
    from . import e10
    return e10


COMMANDS = {"e0": cmd_e0, "e1": cmd_e1, "e1b": lambda a: cmd_e1(a, "E1b"), "e2": cmd_e2, "e2b": cmd_e2b, "e3": cmd_e3, "e4": cmd_e4,
            "e5": cmd_e5, "e6": cmd_e6, "e7": cmd_e7, "e8p": cmd_e8p, "e8": cmd_e8, "e9": cmd_e9, "r1": cmd_r1, "e10": lambda a: _e10().cmd_e10(a), "phases": cmd_phases}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="analysis.report")
    ap.add_argument("cmd", choices=list(COMMANDS))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--n-perm", type=int, default=5000)
    a = ap.parse_args(argv)
    COMMANDS[a.cmd](a)


if __name__ == "__main__":
    main()
