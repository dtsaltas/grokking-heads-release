"""Shared comparison helpers used by all reports."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import survival as sv


def fmt_median(m, budget=None):
    if not np.isfinite(m):
        return f">{int(budget)}" if budget else "not reached"
    return f"{int(round(m))}"


def summarize(df: pd.DataFrame, by: list) -> pd.DataFrame:
    """KM median / quartiles / success rate for each group."""
    rows = []
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        t, e = g["time"].to_numpy(float), g["event"].to_numpy(bool)
        rows.append(dict(zip(by, key)) | {
            "n": len(g), "n_grok": int(e.sum()),
            "median": sv.km_quantile(t, e, 0.5), "q25": sv.km_quantile(t, e, 0.25),
            "q75": sv.km_quantile(t, e, 0.75), "budget": int(g["max_steps"].max()),
            "rmst": sv.rmst(t, e, g["max_steps"].min()),
        })
    return pd.DataFrame(rows)


def compare(df: pd.DataFrame, col: str, a, b, strata: str | None = None, n_perm: int = 5000,
            n_boot: int = 2000, seed: int = 0) -> dict:
    """b vs a (a = reference). Ratios > 1 mean b is SLOWER.

    Paired by seed (and stratum): the permutation test shuffles condition labels
    within (seed, stratum) blocks. Median ratio uses the pooled KM per condition
    when strata is None, otherwise the geometric mean of per-stratum ratios.
    """
    sub = df[df[col].isin([a, b])].copy()
    cond = (sub[col] == b).astype(int).to_numpy()
    t, e = sub["time"].to_numpy(float), sub["event"].to_numpy(bool)
    st = sub[strata].to_numpy() if strata else None
    blocks = sub["seed"].astype(str) + "|" + (sub[strata].astype(str) if strata else "")
    z, p, _ = sv.block_permutation_p(lambda tt, ee, cc: sv.logrank_z(tt, ee, cc, strata=st),
                                     t, e, cond, blocks.to_numpy(), n_perm=n_perm, seed=seed)
    out = {"a": a, "b": b, "n_a": int((cond == 0).sum()), "n_b": int((cond == 1).sum()),
           "grok_a": int(e[cond == 0].sum()), "grok_b": int(e[cond == 1].sum()),
           "logrank_z": z, "perm_p": p}
    tau = float(sub["max_steps"].min())
    groups = [(None, np.ones(len(sub), bool))] if strata is None else \
             [(s, st == s) for s in np.unique(st)]
    med, rm = [], []
    for s, m in groups:
        ca, cb = m & (cond == 0), m & (cond == 1)
        if ca.sum() < 3 or cb.sum() < 3:
            continue
        sa, sb = sub["seed"].to_numpy()[ca], sub["seed"].to_numpy()[cb]
        oa, ob = np.argsort(sa, kind="stable"), np.argsort(sb, kind="stable")
        paired = len(sa) == len(sb) and np.array_equal(sa[oa], sb[ob])
        if paired:                       # align run-for-run by seed -> paired (cluster) bootstrap
            ta_, ea_, tb_, eb_ = t[ca][oa], e[ca][oa], t[cb][ob], e[cb][ob]
        else:
            ta_, ea_, tb_, eb_ = t[ca], e[ca], t[cb], e[cb]
        r1 = sv.bootstrap_ratio(sv.km_quantile, ta_, ea_, tb_, eb_, n_boot=n_boot, seed=seed, paired=paired)
        r2 = sv.bootstrap_ratio(sv.rmst, ta_, ea_, tb_, eb_, n_boot=n_boot, seed=seed, paired=paired,
                                tau=float(sub.loc[m, "max_steps"].min()))
        med.append(r1); rm.append(r2)
    if med:
        gm = lambda xs: float(np.exp(np.nanmean(np.log(xs))))
        out["median_ratio"] = gm([m["ratio"] for m in med]) if np.all(np.isfinite([m["ratio"] for m in med])) else np.nan
        out["median_ratio_lo"] = med[0]["lo"] if len(med) == 1 else np.nan
        out["median_ratio_hi"] = med[0]["hi"] if len(med) == 1 else np.nan
        out["rmst_ratio"] = gm([m["ratio"] for m in rm])
        out["rmst_ratio_lo"] = rm[0]["lo"] if len(rm) == 1 else np.nan
        out["rmst_ratio_hi"] = rm[0]["hi"] if len(rm) == 1 else np.nan
    return out


def md_table(df: pd.DataFrame, floatfmt="{:.3g}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else (f"{v:.0f}" if abs(v) >= 100 else floatfmt.format(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pmd(df: pd.DataFrame) -> str:
    """Markdown for a (pivot) table without needing `tabulate`."""
    return md_table(df.reset_index())
