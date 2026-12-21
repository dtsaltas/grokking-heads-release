"""E10: attention sharpness vs m*l^2 and vs the slowdown. Confirmatory analysis frozen in PREREG_E10.md section 5;
do not edit after data.

    python -m analysis.report e10 [--runs runs]

Reads runs/E10/*.json (falls back to data/E10_sharpness.csv, the per-run table this command writes, so the
numbers regenerate without the raw run files). Writes results/E10_*.csv and results/E10_sharpness.png/pdf.
Exploratory analyses (PREREG_E10.md 5.3) are deliberately NOT here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from grokkit.experiments import E10_CELLS

from . import survival as sv
from .stats_util import compare, md_table, summarize

WINDOW = (500, 2000)                      # primary window, steps (PREREG_E10.md 4.2)
WINDOWS_ALT = {"w200_1000": (200, 1000), "w1000_2000": (1000, 2000)}
NORM_STEP = 2000
EQ_RATIO = (0.91, 1.10)                   # equivalence margin on the ratio scale (P1, matched pairs of d)
EQ_RHO = (-0.2, 0.2)                      # "no within-cell association" margin for P4
N_PERM = 10_000
N_BOOT = 10_000
CELLS = list(E10_CELLS)
M = {c: E10_CELLS[c][0] for c in CELLS}
L = {c: E10_CELLS[c][1] for c in CELLS}
X = {c: np.log10(M[c] * L[c] ** 2) for c in CELLS}          # log10(m l^2)
MATCHED = [("M+", "B0.354"), ("M-", "B2.83")]
UNMATCHED = [("M+", "B2.83"), ("M-", "B0.354")]


# ----------------------------------------------------------------------------------------- per-run table
def _win(sh, split, key, lo, hi, tmax):
    """Mean over heads and query positions of sh[split][key], averaged over logged steps lo <= s <= hi, s < tmax."""
    vals = [float(np.mean(st[split][key])) for s, st in zip(sh["step"], sh["stats"]) if lo <= s <= hi and s < tmax]
    return (float(np.mean(vals)) if vals else np.nan), len(vals)


def _norms_at(sh, step, tmax):
    """||W_q|| * ||W_k|| (over all heads) at the last logged step <= step and < tmax."""
    idx = [i for i, s in enumerate(sh["step"]) if s <= step and s < tmax]
    if not idx:
        return np.nan, np.nan
    st = sh["stats"][idx[-1]]
    nq = float(np.sqrt(np.sum(np.square(st["wq"]))))
    nk = float(np.sqrt(np.sum(np.square(st["wk"]))))
    return nq * nk, sh["step"][idx[-1]]


def run_table(runs_root) -> pd.DataFrame:
    files = sorted(Path(runs_root, "E10").glob("*.json")) if Path(runs_root, "E10").exists() else []
    if not files:
        f = Path("data", "E10_sharpness.csv")
        if not f.exists():
            raise FileNotFoundError("no runs/E10/*.json and no data/E10_sharpness.csv")
        return pd.read_csv(f)
    rows = []
    for f in files:
        r = json.loads(f.read_text())
        c, s, sh = r["config"], r["summary"], r["sharp"]
        tmax = s["grok_step"] if s["grokked"] else np.inf
        row = {"run_id": r["run_id"], "cell": c["arm"].split("|")[0], "n_heads": c["n_heads"], "seed": c["seed"],
               "m": c["attn_scale_mult"], "l": c["qk_lr_mult"], "time": s["time"], "grokked": s["grokked"],
               "censored": s["censored"], "diverged": s["diverged"], "max_steps": c["max_steps"],
               "t_mem99": s["t_mem99"], "git_sha": s.get("git_sha"), "git_dirty": s.get("git_dirty")}
        row["S"], row["n_win"] = _win(sh, "train", "abs_gap", *WINDOW, tmax)
        row["truncated"] = bool(s["grokked"] and s["grok_step"] <= WINDOW[1])
        row["S_test"], _ = _win(sh, "test", "abs_gap", *WINDOW, tmax)
        for k, (lo, hi) in WINDOWS_ALT.items():
            row[f"S_{k}"], _ = _win(sh, "train", "abs_gap", lo, hi, tmax)
        row["gate_dev"], _ = _win(sh, "train", "gate_dev", *WINDOW, tmax)
        ent, _ = _win(sh, "train", "entropy", *WINDOW, tmax)
        row["neg_entropy"] = -ent
        row["qk_norm"], row["qk_norm_step"] = _norms_at(sh, NORM_STEP, tmax)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- statistics
def signflip_p(x, n_perm=N_PERM, seed=0):
    """Two-sided sign-flip permutation p for mean(x) == 0 (one value per seed)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    null = np.abs((rng.choice([-1.0, 1.0], size=(n_perm, len(x))) * x).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def boot_ci(x, n_boot=N_BOOT, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wide(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, cell): t1, t8, S1, S8 and the derived d, logS1, logS8, D_S, plus variants."""
    keys = ["time", "S", "S_test", "gate_dev", "neg_entropy", "qk_norm"] + [f"S_{k}" for k in WINDOWS_ALT]
    w = runs.pivot_table(index=["seed", "cell"], columns="n_heads", values=keys)
    w.columns = [f"{k}{h}" for k, h in w.columns]
    w = w.reset_index()
    w["d"] = np.log(w["time8"] / w["time1"])
    for k in ["S", "S_test"] + [f"S_{k}" for k in WINDOWS_ALT]:
        w[f"log{k}1"], w[f"log{k}8"] = np.log(w[f"{k}1"]), np.log(w[f"{k}8"])
        w[f"D_{k}"] = w[f"log{k}8"] - w[f"log{k}1"]
    w["x"] = w["cell"].map(X)
    w["lm"] = w["cell"].map(lambda c: np.log10(M[c]))
    w["ll"] = w["cell"].map(lambda c: np.log10(L[c]))
    return w


def complete_seeds(w: pd.DataFrame, cols) -> pd.DataFrame:
    ok = w.dropna(subset=list(cols)).groupby("seed")["cell"].nunique()
    keep = ok[ok == len(CELLS)].index
    dropped = sorted(set(w["seed"]) - set(keep))
    if dropped:
        print(f"NOTE: seeds without all {len(CELLS)} cells for {list(cols)} are left out of the per-seed fits: {dropped}")
    return w[w["seed"].isin(keep)]


def per_seed_slope(w, y, x="x"):
    """OLS slope of y on x across the cells, one value per seed."""
    return w.groupby("seed").apply(lambda g: np.polyfit(g[x], g[y], 1)[0], include_groups=False)


def per_seed_bm_bl(w, y):
    """Per-seed OLS y = a + b_m log10 m + b_l log10 l across the cells. Returns DataFrame (b_m, b_l)."""
    def fit(g):
        A = np.column_stack([np.ones(len(g)), g["lm"], g["ll"]])
        coef = np.linalg.lstsq(A, g[y].to_numpy(float), rcond=None)[0]
        return pd.Series({"b_m": coef[1], "b_l": coef[2]})
    return w.groupby("seed").apply(fit, include_groups=False)


def _spearman_rows(a, b):
    """Spearman correlation per row of 2-D arrays a, b (or of two 1-D arrays)."""
    ra, rb = rankdata(a, axis=-1), rankdata(b, axis=-1)
    ra = ra - ra.mean(-1, keepdims=True)
    rb = rb - rb.mean(-1, keepdims=True)
    return (ra * rb).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))


def within_cell_spearman(w, xcol, ycol, n_perm=N_PERM, n_boot=N_BOOT, seed=0) -> dict:
    """Pooled Spearman of cell-centred xcol and ycol; p by permuting xcol's seed labels within each cell;
    CI by resampling seeds (all cells of a seed together) and re-centring."""
    w = w.dropna(subset=[xcol, ycol]).reset_index(drop=True)
    xr, yr = w[xcol].to_numpy(float), w[ycol].to_numpy(float)
    cell = pd.factorize(w["cell"])[0]
    nc = cell.max() + 1

    def centred(v, cell_, weight=None):
        wt = np.ones_like(v) if weight is None else weight
        mean = np.bincount(cell_, v * wt, nc) / np.bincount(cell_, wt, nc)
        return v - mean[cell_]

    xs, ys = centred(xr, cell), centred(yr, cell)
    obs = float(_spearman_rows(xs, ys))
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(cell == k) for k in range(nc)]
    P = np.empty((n_perm, len(xs)))
    for i in range(n_perm):
        perm = np.arange(len(xs))
        for gidx in groups:
            perm[gidx] = rng.permutation(gidx)
        P[i] = xs[perm]
    null = _spearman_rows(P, np.broadcast_to(ys, P.shape))
    p = float((1 + (np.abs(null) >= abs(obs) - 1e-12).sum()) / (n_perm + 1))
    # seed bootstrap: drawing seeds with replacement = giving each row its seed's draw count as a weight;
    # re-centre with the weights, then Spearman on the rows repeated by weight.
    seed_code, seeds = pd.factorize(w["seed"])
    boots = np.empty(n_boot)
    for i in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(seeds), len(seeds)), minlength=len(seeds))[seed_code]
        keep = cnt > 0
        rep = cnt[keep]
        xb = centred(xr[keep], cell[keep], rep.astype(float))
        yb = centred(yr[keep], cell[keep], rep.astype(float))
        boots[i] = _spearman_rows(np.repeat(xb, rep), np.repeat(yb, rep))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"rho": obs, "lo": float(lo), "hi": float(hi), "p": p, "n": len(xs)}


def _test_row(name, pred, v, eq=None):
    v = np.asarray(v, float)
    lo, hi = boot_ci(v)
    row = {"test": name, "prediction": pred, "n_seeds": len(v), "estimate": float(v.mean()), "lo": lo, "hi": hi,
           "p": signflip_p(v), "equiv": ""}
    if eq is not None and np.exp(lo) >= eq[0] and np.exp(hi) <= eq[1]:
        row["equiv"] = "inside"
    return row


# ----------------------------------------------------------------------------------------- report
def cmd_e10(a):
    from .report import _clean, _csv, _save, _style   # shared helpers (lazy import: report imports this module)
    runs = run_table(a.runs)
    runs = _clean(runs)
    runs["event"] = runs["grokked"].astype(bool)
    Path("data").mkdir(exist_ok=True)
    runs.sort_values(["cell", "n_heads", "seed"]).to_csv(Path("data", "E10_sharpness.csv"), index=False)
    print(f"## E10 sharpness. Runs: {len(runs)}, censored: {int(runs['censored'].sum())} (enter at the budget). "
          f"Window: steps {WINDOW[0]}-{WINDOW[1]} on training inputs.\n")
    tr = runs[runs["truncated"]]
    print(f"- runs whose window was truncated by grokking at or before step {WINDOW[1]}: {len(tr)}"
          + ("" if tr.empty else " -> " + ", ".join(f"{r.cell}|H{r.n_heads}|s{r.seed} (grok {r.time})"
                                                   for r in tr.itertuples())))
    if "t_mem99" in runs:
        print(f"- latest memorisation step (99% train acc): {runs['t_mem99'].max()} (window starts at {WINDOW[0]})")
    w = wide(runs)

    # --- confirmatory (Holm over 4)
    w1 = complete_seeds(w, ["d"])
    w2 = complete_seeds(w, ["logS8"])
    bb = per_seed_bm_bl(w2, "logS8")
    tests = [
        _test_row("P1: slope of d on log10(m l^2)", "> 0", per_seed_slope(w1, "d"), eq=EQ_RATIO),
        _test_row("P2: slope of log S8 on log10(m l^2)", "> 0", per_seed_slope(w2, "logS8")),
        _test_row("P3: b_l - b_m (log S8 on log10 m, log10 l)", "> 0", bb["b_l"] - bb["b_m"]),
    ]
    r4 = within_cell_spearman(w.dropna(subset=["D_S", "d"]), "D_S", "d")
    tests.append({"test": "P4: within-cell Spearman, D_S vs d (pooled over cells)", "prediction": "> 0",
                  "n_seeds": int(w.dropna(subset=["D_S", "d"])["seed"].nunique()), "estimate": r4["rho"],
                  "lo": r4["lo"], "hi": r4["hi"], "p": r4["p"],
                  "equiv": "inside" if (r4["lo"] >= EQ_RHO[0] and r4["hi"] <= EQ_RHO[1]) else ""})
    T = pd.DataFrame(tests)
    T["exp_est"] = [np.exp(T.loc[0, "estimate"]), np.nan, np.nan, np.nan]
    T["p_holm"] = sv.holm(T["p"])
    _csv(T, "E10_tests")
    print(f"\n### Confirmatory tests (PREREG_E10.md 5.1; two-sided, {N_PERM} sign flips / permutations; Holm over 4)\n")
    print(md_table(T))
    print(f"\n'equiv' for P1: exp(CI) per decade inside {EQ_RATIO}; for P4: CI inside {EQ_RHO}.")

    # --- secondary
    sec = []
    for y, lab in (("logS1", "slope of log S1 on log10(m l^2)"), ("D_S", "slope of D_S on log10(m l^2)")):
        ws = complete_seeds(w, [y])
        sec.append(_test_row(lab, "(secondary)", per_seed_slope(ws, y)))
    mb, ml = bb["b_m"].to_numpy(), bb["b_l"].to_numpy()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(mb), size=(N_BOOT, len(mb)))
    ratio_boot = ml[idx].mean(1) / mb[idx].mean(1)
    rlo, rhi = np.percentile(ratio_boot, [2.5, 97.5])
    sec.append({"test": "b_l / b_m (ratio of mean coefficients)", "prediction": "about 2", "n_seeds": len(mb),
                "estimate": float(ml.mean() / mb.mean()), "lo": float(rlo), "hi": float(rhi), "p": np.nan,
                "equiv": "contains 2" if rlo <= 2 <= rhi else "excludes 2"})
    sec.append(_test_row("b_m alone (fixed weights would give ln 10 = 2.30)", "(secondary)", mb))
    sec.append(_test_row("b_l alone", "(secondary)", ml))
    for kind, pairs in (("matched", MATCHED), ("unmatched", UNMATCHED)):
        for a_, b_ in pairs:
            for y in ("logS8", "d"):
                p_ = w.pivot_table(index="seed", columns="cell", values=y)
                v = (p_[a_] - p_[b_]).dropna()
                sec.append(_test_row(f"{kind}: {y}({a_}) - {y}({b_})", "about 0" if kind == "matched" else "(secondary)",
                                     v, eq=EQ_RATIO if (kind == "matched" and y == "d") else None))
    wn = complete_seeds(w, ["qk_norm8"]).copy()
    wn["log10_qk8"] = np.log10(wn["qk_norm8"])
    nb = per_seed_bm_bl(wn, "log10_qk8")
    sec.append(_test_row(f"log10(|Wq||Wk|), H=8, step {NORM_STEP}: coefficient on log10 l", "about 2", nb["b_l"]))
    sec.append(_test_row(f"log10(|Wq||Wk|), H=8, step {NORM_STEP}: coefficient on log10 m", "about 0", nb["b_m"]))
    S = pd.DataFrame(sec)
    _csv(S, "E10_secondary")
    print("\n### Secondary (PREREG_E10.md 5.2; not Holm-corrected with the primaries)\n")
    print(md_table(S))

    w["logt8"], w["logt1"] = np.log(w["time8"]), np.log(w["time1"])
    variants = [("log S8 vs log t8", "logS8", "logt8"), ("log S1 vs log t1", "logS1", "logt1"),
                ("D_S on held-out inputs vs d", "D_S_test", "d")]
    variants += [(f"D_S, window {k} vs d", f"D_S_{k}", "d") for k in WINDOWS_ALT]
    w["D_gate_dev"] = np.log(w["gate_dev8"]) - np.log(w["gate_dev1"])
    w["D_neg_entropy"] = w["neg_entropy8"] - w["neg_entropy1"]
    variants += [("D gate_dev (log) vs d", "D_gate_dev", "d"), ("D (1 - entropy) vs d", "D_neg_entropy", "d")]
    V = []
    for lab, xc, yc in variants:
        r = within_cell_spearman(w, xc, yc, n_boot=2000)
        V.append({"variant": lab, **r})
    V = pd.DataFrame(V)
    _csv(V, "E10_p4_variants")
    print("\n### P4 variants (secondary; within-cell Spearman, CI from 2,000 seed resamples)\n")
    print(md_table(V))

    # --- per-cell H8 vs H1 (secondary)
    rows = []
    for cell in CELLS:
        g = runs[runs["cell"] == cell]
        r = compare(g, "n_heads", 1, 8, n_perm=3000)
        s1 = summarize(g[g["n_heads"] == 1], ["cell"]).iloc[0]
        s8 = summarize(g[g["n_heads"] == 8], ["cell"]).iloc[0]
        ww = w[w["cell"] == cell].dropna(subset=["d"])
        diff = (ww["time8"] - ww["time1"]).to_numpy()
        dlo, dhi = boot_ci(diff)
        glo, ghi = boot_ci(ww["d"])
        rows.append({"cell": cell, "m": M[cell], "l": L[cell], "m_l2": M[cell] * L[cell] ** 2,
                     "median_H1": s1["median"], "median_H8": s8["median"],
                     "km_median_ratio": r.get("median_ratio", np.nan), "rmst_ratio": r.get("rmst_ratio", np.nan),
                     "rmst_lo": r.get("rmst_ratio_lo", np.nan), "rmst_hi": r.get("rmst_ratio_hi", np.nan),
                     "geo_mean_ratio": float(np.exp(ww["d"].mean())), "geo_lo": float(np.exp(glo)),
                     "geo_hi": float(np.exp(ghi)), "t8_minus_t1": float(diff.mean()), "diff_lo": dlo,
                     "diff_hi": dhi, "S8_median": float(w.loc[w["cell"] == cell, "S8"].median()),
                     "S1_median": float(w.loc[w["cell"] == cell, "S1"].median()), "perm_p": r["perm_p"]})
    C = pd.DataFrame(rows)
    C["p_holm"] = sv.holm(C["perm_p"])
    _csv(C, "E10_cells")
    print("\n### Per cell (secondary; Holm over 8)\n")
    print(md_table(C))

    # --- figure: the two quantities against m l^2 (cell medians with seed IQR)
    import matplotlib.pyplot as plt
    _style()
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    xs = np.array([M[c] * L[c] ** 2 for c in CELLS])
    for h, col in ((1, "#7fb2ee"), (8, "#1d59a5")):
        q = [w.loc[w["cell"] == c, f"S{h}"].quantile([0.25, 0.5, 0.75]).to_numpy() for c in CELLS]
        q = np.array(q)
        ax[0].errorbar(xs, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o", color=col, label=f"H={h}")
    ax[0].set(xscale="log", yscale="log", xlabel=r"$m\,\ell^2$", ylabel=f"mean |logit gap|, steps {WINDOW[0]}-{WINDOW[1]}")
    ax[0].legend()
    ax[1].errorbar(xs, C["geo_mean_ratio"], yerr=[C["geo_mean_ratio"] - C["geo_lo"], C["geo_hi"] - C["geo_mean_ratio"]],
                   fmt="o", color="#1d59a5")
    ax[1].axhline(1, color="#8a8984", lw=0.8)
    ax[1].set(xscale="log", xlabel=r"$m\,\ell^2$", ylabel="H8/H1 geometric-mean ratio")
    _save(fig, "E10_sharpness")
