"""Re-analyses of existing data requested by review round 1 (PREREG_R1.md section 4.3).

POST HOC: these were requested after the data were seen and are reported as such.

    python -m analysis.revision [--runs runs] [--n-boot 1000]

Writes results/R1_posthoc_*.csv and results/R1_gates.{png,pdf}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import survival as sv
from .load import load_exp
from .report import _style, _save, _csv, HCOL, md_table


def _cluster_boot(df, fit, n_boot, seed=0):
    """Resample seeds with replacement (each drawn seed is a fresh cluster); return array of fit() outputs."""
    rng = np.random.default_rng(seed)
    seeds = df["seed"].unique()
    out = []
    for _ in range(n_boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        parts = [df[df["seed"] == s].assign(_cl=i) for i, s in enumerate(pick)]
        try:
            out.append(fit(pd.concat(parts, ignore_index=True)))
        except np.linalg.LinAlgError:
            continue
    return np.array(out)


def e3_models(a):
    df = load_exp(a.runs, "E3")
    lH, ldh = np.log2(df["n_heads"]).to_numpy(), np.log2(df["d_head"]).to_numpy()
    cH, cdh = lH - lH.mean(), ldh - ldh.mean()     # centred: main effects are at the grid centre (H=4, d_head=32)
    t, e = df["time"].to_numpy(float), df["event"].to_numpy(bool)
    specs = {
        "log2 H + log2 d_head": np.column_stack([cH, cdh]),
        "log2 H + log2 d_head + interaction": np.column_stack([cH, cdh, cH * cdh]),
        "log2 H only": cH[:, None], "log2 d_head only": cdh[:, None],
        "log2(H*d_head) (total width)": (cH + cdh)[:, None],
    }
    rows = []
    for name, X in specs.items():
        r = sv.cox_fit(t, e, X)

        def fit(d, k=X.shape[1], name=name):
            lh = np.log2(d["n_heads"]).to_numpy() - lH.mean(); ld = np.log2(d["d_head"]).to_numpy() - ldh.mean()
            Xd = {"log2 H + log2 d_head": np.column_stack([lh, ld]),
                  "log2 H + log2 d_head + interaction": np.column_stack([lh, ld, lh * ld]),
                  "log2 H only": lh[:, None], "log2 d_head only": ld[:, None],
                  "log2(H*d_head) (total width)": (lh + ld)[:, None]}[name]
            return sv.cox_fit(d["time"].to_numpy(float), d["event"].to_numpy(bool), Xd)["coef"]
        B = _cluster_boot(df, fit, a.n_boot)
        lo, hi = np.percentile(B, 2.5, axis=0), np.percentile(B, 97.5, axis=0)
        rows.append({"model": name, "AIC": r["aic"],
                     "coef": ", ".join(f"{c:+.3f}" for c in r["coef"]),
                     "model_se": ", ".join(f"{s:.3f}" for s in r["se"]),
                     "seed_boot_95CI": ", ".join(f"[{l:+.3f}, {h:+.3f}]" for l, h in zip(lo, hi))})
    T = pd.DataFrame(rows); T["dAIC"] = T["AIC"] - T["AIC"].min()
    _csv(T, "R1_posthoc_E3_cox")
    print("### E3 Cox models (centred covariates; log hazard per doubling; negative = slower). POST HOC.\n")
    print(md_table(T.sort_values("AIC")))

    # head-count effect at each head size: Cox coefficient on log2 H and slope of mean log time
    rows = []
    for dh, g in df.groupby("d_head"):
        x = np.log2(g["n_heads"]).to_numpy()
        coef = sv.cox_fit(g["time"].to_numpy(float), g["event"].to_numpy(bool), x)["coef"][0]
        slope = np.polyfit(x, np.log(g["time"].to_numpy(float)), 1)[0]
        B = _cluster_boot(g, lambda d: [sv.cox_fit(d["time"].to_numpy(float), d["event"].to_numpy(bool),
                                                   np.log2(d["n_heads"]).to_numpy())["coef"][0],
                                        np.polyfit(np.log2(d["n_heads"]).to_numpy(), np.log(d["time"].to_numpy(float)), 1)[0]],
                          a.n_boot)
        rows.append({"d_head": dh, "cox_coef_log2H": coef, "cox_lo": np.percentile(B[:, 0], 2.5),
                     "cox_hi": np.percentile(B[:, 0], 97.5), "slope_logtime_per_doubling": slope,
                     "slope_lo": np.percentile(B[:, 1], 2.5), "slope_hi": np.percentile(B[:, 1], 97.5)})
    S = pd.DataFrame(rows)
    _csv(S, "R1_posthoc_E3_by_dhead")
    print("\n### Head-count effect at each head size (seed-cluster bootstrap 95% CI). POST HOC.\n")
    print(md_table(S))


def e1_hr(a):
    df = load_exp(a.runs, "E1")
    df = df[df["n_heads"].isin([1, 2, 4, 8])]

    def fit(d):
        return sv.cox_fit(d["time"].to_numpy(float), d["event"].to_numpy(bool),
                          np.log2(d["n_heads"]).to_numpy(), strata=d["frac"].to_numpy())["coef"][0]
    c = fit(df)
    B = _cluster_boot(df, fit, a.n_boot)
    lo, hi = np.percentile(B, [2.5, 97.5])
    print(f"\n### E1 hazard ratio per doubling of H (stratified by fraction): {np.exp(c):.3f}, "
          f"seed-cluster bootstrap 95% CI [{np.exp(lo):.3f}, {np.exp(hi):.3f}] (log: {c:+.3f} [{lo:+.3f}, {hi:+.3f}]). POST HOC.")
    _csv(pd.DataFrame([{"hr": np.exp(c), "lo": np.exp(lo), "hi": np.exp(hi), "log_hr": c}]), "R1_posthoc_E1_hr")


def noise_floor(a):
    e1 = load_exp(a.runs, "E1"); e9 = load_exp(a.runs, "E9")
    e1 = e1[np.isclose(e1["frac"], 0.25) & e1["n_heads"].isin([1, 8])]
    e9 = e9[(e9["emb_init_std"] == 1.0) & (e9["attn_scale_mult"] == 1.0)]
    m = e1.merge(e9, on=["seed", "n_heads"], suffixes=("_e1", "_e9"))
    d = (m["time_e1"] - m["time_e9"]).abs()
    print(f"\n### Same-seed repeat from existing data (E1 vs E9 base; identical code path, different sessions): "
          f"n = {len(d)}, |delta t| median {d.median():.0f}, p90 {d.quantile(.9):.0f}, max {d.max():.0f}; "
          f"identical {(d == 0).mean():.0%}; r = {np.corrcoef(m['time_e1'], m['time_e9'])[0, 1]:.2f}. POST HOC.")


def gates(a):
    """Exploratory: mean over heads of the per-head attention-gate std (input dependence of attention) over training."""
    _style()
    cells = [((1.0, 1.0), "base (emb 1, mult 1)"), ((1.0, 2.8284271247461903), "sharper (mult 2.83)"),
             ((1.0, 0.092), "softer (mult 0.092)"), ((0.3, 1.0), "emb 0.3"), ((0.3, 10.9), "emb 0.3, mult 10.9")]
    files = list(Path(a.runs, "E9").glob("*.json"))
    recs = []
    for f in files:
        r = json.loads(f.read_text())
        c = r["config"]
        key = (c["emb_init_std"], c["attn_scale_mult"])
        steps = r["diag"]["step"]
        g = [float(np.mean(x["gate_std"])) for x in r["diag"]["diag"]]
        for s_, v in zip(steps, g):
            recs.append({"emb": key[0], "mult": key[1], "H": c["n_heads"], "seed": c["seed"], "step": s_, "gate_std": v,
                         "grok": r["summary"]["grok_step"]})
    D = pd.DataFrame(recs)
    fig, axes = plt.subplots(1, len(cells), figsize=(13, 2.8), sharey=True)
    rows = []
    for ax, ((e, mlt), lab) in zip(axes, cells):
        sub = D[np.isclose(D["emb"], e) & np.isclose(D["mult"], mlt, rtol=1e-3)]
        for H in (1, 8):
            s = sub[sub["H"] == H].groupby("step")["gate_std"].median()
            s = s[s.index <= 6000]
            ax.plot(s.index, s.values, color=HCOL[H], label=f"H = {H}")
            gk = sub[sub["H"] == H].groupby("seed")["grok"].first().median()
            ax.axvline(gk, color=HCOL[H], ls=":", lw=1)
            pre = sub[(sub["H"] == H) & (sub["step"] <= 1000)].groupby("seed")["gate_std"].mean().median()
            rows.append({"cell": lab, "H": H, "median_gate_std_steps_0_1000": pre, "median_grok": gk})
        ax.set(title=lab, xlabel="step")
    axes[0].set_ylabel("attention-gate std over inputs\n(mean over heads; median over seeds)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    _save(fig, "R1_gates")
    T = pd.DataFrame(rows); _csv(T, "R1_posthoc_gates")
    print("\n### Exploratory: input dependence of attention early in training (dotted lines: median grok step)\n")
    print(md_table(T))


def _cell_name(exp, c):
    if exp == "R1":
        return "Q:" + c["arm"].split("|")[0][2:] if c["arm"].startswith("Q:") else None
    return f"E9 emb {c['emb_init_std']:g} mult {c['attn_scale_mult']:.3g}"


def dynamics(a):
    """EXPLORATORY, written after R1 was seen. (1) Median q/k/v weight norm and gate std over training for the R1 Q cells
    (the q/k lr multiplier changes how large W_q, W_k grow under AdamW). (2) Across the 13 E9 + Q cells: early
    (steps 0-1000, the window fixed in gates() before R1) input dependence of attention vs the per-seed log(t8/t1)."""
    traj, per = [], {}
    for exp in ("E9", "R1"):
        for f in Path(a.runs, exp).glob("*.json"):
            r = json.loads(f.read_text()); c = r["config"]
            cell = _cell_name(exp, c)
            if cell is None:
                continue
            ds = np.array(r["diag"]["step"]); gs = np.array([float(np.mean(x["gate_std"])) for x in r["diag"]["diag"]])
            per.setdefault(cell, {}).setdefault(c["n_heads"], {})[c["seed"]] = (r["summary"]["time"], gs[ds <= 1000].mean())
            if exp == "R1":
                h = r["history"]
                for s_, n in zip(h["step"], h["norm"]):
                    if s_ % 200 == 0:
                        traj.append({"cell": cell, "H": c["n_heads"], "seed": c["seed"], "step": s_, "qkv_norm": n["qkv"]})
                for s_, g in zip(ds, gs):
                    traj.append({"cell": cell, "H": c["n_heads"], "seed": c["seed"], "step": int(s_), "gate_std": g})
    T = pd.DataFrame(traj).groupby(["cell", "H", "step"])[["qkv_norm", "gate_std"]].median().reset_index()
    _csv(T, "R1_posthoc_dynamics")
    rows = []
    for cell, d in sorted(per.items()):
        s = sorted(set(d[1]) & set(d[8]))
        lr = np.array([np.log(d[8][k][0] / d[1][k][0]) for k in s])
        rows.append({"cell": cell, "mean_log_ratio": lr.mean(), "ratio": np.exp(lr.mean()),
                     "gate_std_0_1000_H8": np.median([d[8][k][1] for k in s]),
                     "gate_std_0_1000_H1": np.median([d[1][k][1] for k in s])})
    G = pd.DataFrame(rows)
    _csv(G, "R1_posthoc_gate_cells")
    from scipy.stats import spearmanr
    rho = spearmanr(G["gate_std_0_1000_H8"], G["mean_log_ratio"])
    print("\n### EXPLORATORY (after R1): early attention input dependence of H=8 vs slowdown across 13 cells\n")
    print(md_table(G))
    print(f"\nSpearman rho (H8 gate std, steps 0-1000, vs mean log ratio) = {rho.statistic:.2f}, p = {rho.pvalue:.1e}")
    q = T[(T["H"] == 8) & T["qkv_norm"].notna() & T["step"].isin([0, 500, 1000, 2000])]
    print("\nMedian q/k/v norm, H = 8, R1 Q cells (W_v is unchanged by the multiplier):\n")
    print(md_table(q.pivot(index="cell", columns="step", values="qkv_norm").reset_index()))


def mlk(a):
    """POST HOC (after R1): rank agreement between m * l^k and the per-cell geometric-mean H8/H1 ratio for the nine
    emb-1 cells (E9 family B and R1 family Q). Exact multipliers (8**±0.5), so designed ties stay tied."""
    from scipy.stats import spearmanr, kendalltau
    from grokkit.experiments import R1_QK_CELLS
    rows = []
    e9 = load_exp(a.runs, "E9"); e9 = e9[e9["emb_init_std"] == 1.0]
    for m, g in e9.groupby("attn_scale_mult"):
        p = g.pivot_table(index="seed", columns="n_heads", values="time")
        rows.append({"cell": f"E9 mult {m:.3g}", "m": m, "l": 1.0, "ratio": float(np.exp(np.log(p[8] / p[1]).mean()))})
    r1 = load_exp(a.runs, "R1")
    for name, (m, l) in R1_QK_CELLS.items():
        g = r1[r1["arm"].str.startswith(f"Q:{name}|")]
        p = g.pivot_table(index="seed", columns="n_heads", values="time")
        rows.append({"cell": f"Q:{name}", "m": m, "l": l, "ratio": float(np.exp(np.log(p[8] / p[1]).mean()))})
    D = pd.DataFrame(rows)
    _csv(D, "R1_posthoc_mlk_cells")
    out = []
    for k in [0, 1, 1.5, 2, 2.5, 3, 4, "l only"]:
        x = D["l"] if k == "l only" else D["m"] * D["l"] ** k
        x = np.round(np.log(x), 9)      # exact ties stay tied
        out.append({"k": k, "spearman": spearmanr(x, D["ratio"]).statistic, "kendall_tau_b": kendalltau(x, D["ratio"]).statistic})
    T = pd.DataFrame(out)
    _csv(T, "R1_posthoc_mlk")
    print("\n### POST HOC: rank agreement of m * l^k with the geometric-mean H8/H1 ratio (nine emb-1 cells)\n")
    print(md_table(D)); print(); print(md_table(T))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    if a.only == "mlk":
        mlk(a); return
    if a.only == "dynamics":
        dynamics(a); return
    e3_models(a); e1_hr(a); noise_floor(a); gates(a); dynamics(a); mlk(a)


if __name__ == "__main__":
    main()
