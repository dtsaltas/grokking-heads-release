"""Multi-seed mechanistic analysis from checkpoints saved by E1 (25% data, H in {1, 8}).

    python -m analysis.mech_ckpt --runs runs [--limit 5]     # needs torch (+GPU optional)

For every saved checkpoint of every run computes, on the held-out set:
  test_acc, per-head ablation drops, n_critical (drop > 5 points), max_drop,
  uniform-attention accuracy (attention replaced by plain averaging), per-head gate std,
  mean gate correlation, embedding Fourier concentration.
Writes results/mech_ckpt.csv and prints medians by (H, checkpoint step).

Cross-seed head *identity* is meaningless (heads are permutation-symmetric), so nothing here
compares head indices across seeds -- only counts and distributions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CRIT = 0.05


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    import torch
    from grokkit import mech
    from grokkit.config import Config
    from grokkit.data import make_data
    from grokkit.model import GrokTransformer
    from .stats_util import md_table

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(a.runs, "E1")
    rows = []
    files = sorted(root.glob("*.json"))
    n_done = 0
    for f in files:
        r = json.loads(f.read_text())
        cfg = Config.from_dict(r["config"]).resolved()
        if not (abs(cfg.frac - 0.25) < 1e-9 and cfg.n_heads in (1, 8)) or cfg.p != 97:
            continue
        ck = sorted((root / "ckpt").glob(f"{r['run_id']}_*.pt"))
        if not ck:
            continue
        data = make_data(cfg.p, cfg.frac, cfg.split_seed, dev, task=cfg.task, seq=cfg.seq)
        Xte, yte = data["X_te"], data["y_te"]
        for path in ck:
            tag = path.stem.split("_", 1)[1]                      # step500 / mem250 / grok3000
            kind = "".join(c for c in tag if c.isalpha())
            step = int("".join(c for c in tag if c.isdigit()))
            model = GrokTransformer(cfg).to(dev)
            model.load_state_dict(torch.load(path, map_location=dev))
            model.eval()
            drops = mech.head_ablation_drops(model, Xte, yte)
            gs = mech.gate_stats(model, data["X_all"], cfg.p)
            rows.append({
                "run_id": r["run_id"], "seed": cfg.seed, "H": cfg.n_heads, "kind": kind, "step": step,
                "grok_step": r["summary"]["grok_step"], "test_acc": mech.accuracy(model, Xte, yte),
                "n_critical": int(sum(d > CRIT for d in drops)), "max_drop": max(drops),
                "sum_drop": float(sum(drops)),
                "uniform_attn_acc": mech.uniform_attention_accuracy(model, Xte, yte),
                "n_gate_active": int(sum(s > 0.05 for s in gs["gate_std"])),
                "gate_corr": gs["gate_corr"], "emb_top5": mech.emb_fourier(model)["top_frac"],
            })
        n_done += 1
        if a.limit and n_done >= a.limit:
            break
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/mech_ckpt.csv", index=False)
    if df.empty:
        print("no checkpoints found (run E1 first)")
        return
    fixed = df[df["kind"] == "step"]
    piv = fixed.groupby(["H", "step"])[["test_acc", "n_critical", "max_drop", "uniform_attn_acc",
                                        "n_gate_active", "gate_corr", "emb_top5"]].median().reset_index()
    print("## Checkpoint mechanics (medians over seeds; 25% data)\n")
    print(md_table(piv))
    ev = df[df["kind"].isin(["mem", "grok"])].groupby(["H", "kind"])[["test_acc", "n_critical", "max_drop",
                                                                      "uniform_attn_acc", "n_gate_active"]].median().reset_index()
    print("\n## At memorisation / at grokking\n")
    print(md_table(ev))
    print("\nExploratory (not pre-registered): Spearman(n_critical at step 1000, grok_step) within H")
    from scipy import stats
    for H, g in fixed[fixed["step"] == 1000].groupby("H"):
        g = g.dropna(subset=["grok_step"])
        if len(g) > 5 and g["n_critical"].nunique() > 1:
            rho, p = stats.spearmanr(g["n_critical"], g["grok_step"])
            print(f"- H={H}: rho={rho:+.2f}, p={p:.3g}, n={len(g)}")


if __name__ == "__main__":
    main()
