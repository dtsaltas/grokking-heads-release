"""E9 calibration from INITIAL weights only (no training, no grokking data).

    python scripts/calibrate_e9.py            # writes results/E9_init_calibration.csv

For every E9 cell (emb_init_std, attn_scale_mult) and H in {1, 8}, builds the model at init for
seeds 1000..1019 (pilot seeds, never confirmatory) and measures, over all p^2 inputs:
  rms_gap  = RMS over inputs, heads and query positions of (logit to key 0 - logit to key 1)
  entropy  = mean attention entropy in bits (1.0 = uniform over the two tokens)
E9_MULT_HI / E9_MULT_LO in grokkit/experiments.py were chosen from these numbers (PREREG_E9.md);
the analysis (python -m analysis.report e9) reads this file for the x-axis of the E9 figure.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grokkit.config import Config            # noqa: E402
from grokkit.experiments import E9_CELLS     # noqa: E402
from grokkit.model import GrokTransformer    # noqa: E402


def init_stats(c: Config, seeds=range(1000, 1020)):
    p = c.p
    X = torch.stack([torch.arange(p).repeat_interleave(p), torch.arange(p).repeat(p)], 1)
    gaps, ents = [], []
    for s in seeds:
        torch.manual_seed(s)
        m = GrokTransformer(c.replace(seed=s)).eval()
        with torch.no_grad():
            x = m.tok(X) + m.pos[None]
            at = m.attn
            B, T, _ = x.shape
            q = at.q(x).view(B, T, at.H, at.dh).transpose(1, 2)
            k = at.k(x).view(B, T, at.H, at.dh).transpose(1, 2)
            sc = (q @ k.transpose(-2, -1)) * at.scale
            gaps.append((sc[..., 0] - sc[..., 1]).pow(2).mean().sqrt().item())
            pr = sc.softmax(-1)
            ents.append((-(pr * pr.clamp_min(1e-12).log()).sum(-1) / math.log(2)).mean().item())
    return sum(gaps) / len(gaps), sum(ents) / len(ents)


def main():
    rows = []
    for emb, mult in E9_CELLS:
        for H in (1, 8):
            g, e = init_stats(Config(n_heads=H, emb_init_std=emb, attn_scale_mult=mult))
            rows.append({"emb_init_std": emb, "attn_scale_mult": mult, "n_heads": H,
                         "rms_gap": g, "entropy_bits": e})
            print(f"emb={emb:<5g} mult={mult:<7.3g} H={H}  rms_gap={g:.4f}  entropy={e:.4f}")
    df = pd.DataFrame(rows)
    base = df[(df.emb_init_std == 1.0) & (df.attn_scale_mult == 1.0)].set_index("n_heads")["rms_gap"]
    df["gap_rel_base"] = df["rms_gap"] / df["n_heads"].map(base)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/E9_init_calibration.csv", index=False)
    print("wrote results/E9_init_calibration.csv")


if __name__ == "__main__":
    main()
