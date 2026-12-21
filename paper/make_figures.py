"""Paper-only figures, regenerated from committed data (data/*.csv, results/E9_cells.csv).

    python paper/make_figures.py        # writes paper/tmlr/figs/fig_scale.pdf

Figures 1 (E1), 2 (E3) and A1 (E2) are copied from results/ by the same script.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import survival as sv          # noqa: E402
from analysis.report import _style, BLUE, ORANGE, AQUA, MUTED, HCOL   # noqa: E402

OUT = ROOT / "paper" / "tmlr" / "figs"


def km_median(g):
    return sv.km_quantile(g["time"].to_numpy(float), g["grokked"].astype(bool).to_numpy(), 0.5)


def fig_scale():
    _style()
    t = pd.read_csv(ROOT / "results" / "E9_cells.csv")
    runs = pd.read_csv(ROOT / "data" / "E9_runs.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})

    def fam(e, m):
        if (e, m) == (1.0, 1.0):
            return "base"
        if m == 1.0:
            return "emb"
        if e == 1.0:
            return "mult"
        return "comp"
    style = {"emb": (BLUE, "o", "embedding std varied (mult = 1)"),
             "mult": (ORANGE, "s", "logit multiplier varied (emb std = 1)"),
             "base": ("#2b2a28", "D", "base (emb std 1, mult 1)"),
             "comp": (AQUA, "^", "emb std 0.3, mult 10.9 (logit scale restored)")}
    t["fam"] = [fam(e, m) for e, m in zip(t["emb"], t["mult"])]
    ax.axhline(1, color=MUTED, lw=1)
    ax.axhspan(0.91, 1.10, color="#e6e5e1", alpha=0.6, lw=0, label="equivalence margin [0.91, 1.10]")
    for f, (c, mk, lab) in style.items():
        s = t[t["fam"] == f]
        x = s["init_gap_rel"] * np.where(np.isclose(s["init_gap_rel"], 0.092, atol=0.002), 0.9 if f == "emb" else 1.1, 1.0)
        ax.errorbar(x, s["rmst_ratio"], yerr=[s["rmst_ratio"] - s["rmst_lo"], s["rmst_hi"] - s["rmst_ratio"]],
                    fmt=mk, color=c, capsize=2, ms=5, label=lab)
    for _, r in t[t["fam"] == "emb"].iterrows():
        left = np.isclose(r["init_gap_rel"], 0.092, atol=0.002)
        ax.annotate(f"emb {r['emb']:g}", (r["init_gap_rel"] * (0.9 if left else 1), r["rmst_ratio"]), textcoords="offset points",
                    xytext=(-34 if left else 5, 2 if left else -10), fontsize=7, color=BLUE)
    for _, r in t[t["fam"] == "mult"].iterrows():
        ax.annotate(f"{r['mult']:.3g}", (r["init_gap_rel"], r["rmst_ratio"]), textcoords="offset points",
                    xytext=(5, -10 if r["mult"] < 0.1 else 4), fontsize=7, color=ORANGE)
    ax.set_xscale("log")
    ax.set(xlabel="initial attention-logit scale (RMS logit gap at init, relative to base)",
           ylabel="H=8 / H=1 grokking time (RMST ratio)", title="(a) Head-count slowdown vs. initial logit scale")
    ax.legend(fontsize=6.5, loc="upper left")

    b = runs[runs["emb_init_std"] == 1.0].copy()
    b["mult"] = b["attn_scale_mult"].round(3)
    mults = sorted(b["mult"].unique())
    for H in (1, 8):
        meds = [km_median(b[(b["mult"] == m) & (b["n_heads"] == H)]) for m in mults]
        q = [[sv.km_quantile(g["time"].to_numpy(float), g["grokked"].astype(bool).to_numpy(), qq)
              for qq in (0.25, 0.75)] for g in (b[(b["mult"] == m) & (b["n_heads"] == H)] for m in mults)]
        lo = [m - a for m, (a, _) in zip(meds, q)]; hi = [c - m for m, (_, c) in zip(meds, q)]
        bx.errorbar(mults, meds, yerr=[lo, hi], fmt="-o", color=HCOL[H], capsize=2, ms=4, label=f"H = {H}")
    bx.set_xscale("log")
    bx.set(xlabel="attention-logit multiplier (emb std = 1)", ylabel="grokking step (KM median, IQR)",
           title="(b) Grokking time by head count (exploratory)")
    bx.legend(fontsize=7)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_scale.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_scale.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


QCOL = {"base": "#2b2a28", "T-": "#7fb2ee", "T+": "#1d59a5", "L-": "#f2a27f", "L+": "#c2410c"}
QN = {"base": "base", "T-": "M−", "T+": "M+", "L-": "L−", "L+": "L+"}
QLAB = {"base": "base", "T-": "M−\nmult ×0.35\nq/k lr ×2.8", "T+": "M+\nmult ×2.8\nq/k lr ×0.35",
        "L-": "L−\nmult ×1\nq/k lr ×0.35", "L+": "L+\nmult ×1\nq/k lr ×2.8"}


def fig_qk():
    """R1 family Q (confirmatory ratios) + exploratory dynamics (results/R1_posthoc_*.csv)."""
    _style()
    cells = pd.read_csv(ROOT / "results" / "R1_cells.csv")
    dyn = pd.read_csv(ROOT / "results" / "R1_posthoc_dynamics.csv")
    gc = pd.read_csv(ROOT / "results" / "R1_posthoc_gate_cells.csv")
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(11.5, 3.3), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    order = ["L-", "T+", "base", "T-", "L+"]
    for i, k in enumerate(order):
        r = cells[cells["cell"] == f"Q:{k}"].iloc[0]
        ax.errorbar(i, r["rmst_ratio"], yerr=[[r["rmst_ratio"] - r["rmst_lo"]], [r["rmst_hi"] - r["rmst_ratio"]]],
                    fmt="o", color=QCOL[k], capsize=3, ms=6)
    ax.axhspan(0.91, 1.10, color="#e6e5e1", alpha=0.6, lw=0)
    ax.axhline(1, color=MUTED, lw=1)
    ax.set_xticks(range(len(order)), [QLAB[k] for k in order], fontsize=6.5)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set(ylabel="H=8 / H=1 grokking time (RMST ratio)", title="(a) Logit multiplier vs. q/k learning rate", ylim=(0.85, 2.05))

    for k in ["base", "T-", "T+", "L-", "L+"]:
        s = dyn[(dyn["cell"] == f"Q:{k}") & (dyn["H"] == 8) & dyn["qkv_norm"].notna() & (dyn["step"] <= 2600)]
        bx.plot(s["step"], s["qkv_norm"], color=QCOL[k], label=QN[k])
    bx.set(xlabel="step", ylabel="‖W_q, W_k, W_v‖ (median over seeds)", title="(b) Attention weight growth, H = 8 (expl.)")
    bx.text(0.98, 0.02, "steps ≤ 2,600 (before any H = 8 run stops)", transform=bx.transAxes, ha="right", fontsize=6, color=MUTED)
    bx.legend(fontsize=7, ncol=2)

    # POST HOC hypothesis (review/04_r1_copilot_check.md): trained logit scale ~ m * l^2 under AdamW (|W| ~ l)
    SQ = {"base": 1.0, "T-": 8 ** -0.5 * 8, "T+": 8 ** 0.5 / 8, "L-": 1 / 8, "L+": 8.0}
    mk = pd.read_csv(ROOT / "results" / "R1_posthoc_mlk_cells.csv"); mk["s"] = mk["m"] * mk["l"] ** 2
    e9 = mk[mk["cell"].str.startswith("E9")]
    cx.scatter(e9["s"], e9["ratio"], color=ORANGE, marker="s", s=30, label="scale exp.: logit multiplier m (l = 1)", zorder=3)
    for k, sv_ in SQ.items():
        r = mk[mk["cell"] == f"Q:{k}"].iloc[0]; sv_ = r["s"]
        cx.scatter(sv_, r["ratio"], color=QCOL[k], marker="^", s=40, zorder=4, edgecolor="#2b2a28", lw=0.5,
                   label="decomposition cells" if k == "base" else None)
        cx.annotate(QN[k], (sv_, r["ratio"]), textcoords="offset points", xytext=(5, -9), fontsize=6.5, color="#2b2a28")
    cx.axhline(1, color=MUTED, lw=1)
    cx.set_xscale("log"); cx.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
    cx.yaxis.set_major_locator(FixedLocator([1.0, 1.2, 1.4, 1.6, 1.8])); cx.yaxis.set_minor_locator(NullLocator())
    cx.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    cx.set(xlabel="m · l²  (predicted trained logit scale, relative to base)",
           ylabel="H=8 / H=1 (geometric mean)", title="(c) Nine cells at emb std 1 (post hoc)")
    cx.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_qk.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_qk.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for src, dst in (("E1_headcount.pdf", "fig_headcount.pdf"), ("E3_grid.pdf", "fig_grid.pdf"),
                     ("E2_ofat.pdf", "fig_recipes.pdf")):
        shutil.copy(ROOT / "results" / src, OUT / dst)
    fig_scale()
    fig_qk()
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
