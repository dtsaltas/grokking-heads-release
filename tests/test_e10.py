"""E10 code paths (PREREG_E10.md): sharpness diagnostics, the run list, run-id stability, and the analysis
recovering planted effects from synthetic runs."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from grokkit import mech
from grokkit.config import Config
from grokkit.data import make_data
from grokkit.experiments import E10_CELLS, EXPERIMENTS
from grokkit.model import GrokTransformer
from grokkit.train import train_run


def _model(**kw):
    c = Config(**kw).resolved()
    torch.manual_seed(c.init_seed)
    return c, GrokTransformer(c)


def test_sharpness_matches_manual_computation():
    c, m = _model(n_heads=8, attn_scale_mult=2.83)
    d = make_data(c.p, c.frac, c.split_seed, "cpu")
    X = d["X_all"]
    mask = torch.zeros(c.p * c.p, dtype=torch.bool)
    mask[d["X_tr"][:, 0] * c.p + d["X_tr"][:, 1]] = True
    out = mech.sharpness(m, X, mask)
    # manual: the attention input is tok + pos (post-LN reads raw embeddings)
    with torch.no_grad():
        x = m.tok(X) + m.pos[None]
        a = m.attn
        q = a.q(x).view(len(X), 2, 8, 16).transpose(1, 2)
        k = a.k(x).view(len(X), 2, 8, 16).transpose(1, 2)
        S = (q @ k.transpose(-2, -1)) * (16 ** -0.5) * 2.83
        gap = S[..., 0] - S[..., 1]                                        # N,H,Tq
        _, attn = m(X, return_attn=True)
    assert torch.allclose(torch.sigmoid(gap), attn[..., 0], atol=1e-5)    # g = sigmoid(Delta)
    manual = gap[mask].abs().mean(0).T                                     # Tq,H
    assert np.allclose(np.array(out["train"]["abs_gap"]), manual.numpy(), rtol=1e-5)
    manual_te = gap[~mask].abs().mean(0).T
    assert np.allclose(np.array(out["test"]["abs_gap"]), manual_te.numpy(), rtol=1e-5)
    ent = np.array(out["train"]["entropy"])
    assert ent.shape == (2, 8) and (ent > 0).all() and (ent <= 1 + 1e-6).all()
    assert set(out["train"]) == set(mech.SHARP_STATS)
    wq = a.q.weight.view(8, 16, 128).pow(2).sum((1, 2)).sqrt()
    assert np.allclose(out["wq"], wq.detach().numpy(), rtol=1e-5)
    assert a.keep_scores is False and a.last_scores is None                # diagnostics leave no state behind


def test_sharpness_does_not_change_training():
    c = Config(n_heads=8, max_steps=60, eval_every=10, diag_every=20)
    r0 = train_run(c, device="cpu")
    r1 = train_run(c.replace(sharp_diag=True, sharp_dense_until=30), device="cpu")
    assert r0["history"]["train_loss"] == r1["history"]["train_loss"]
    assert "sharp" not in r0 and r1["sharp"]["step"] == [0, 10, 20, 30, 40, 60]   # dense to 30, then every 20


def test_new_fields_keep_run_ids():
    a = Config(n_heads=8)
    assert a.run_id() == Config(n_heads=8, sharp_diag=False, sharp_dense_until=2500).run_id()
    assert Config(n_heads=8, sharp_diag=True).run_id() != a.run_id()
    for exp in ("E9", "R1", "E1", "E3"):     # every existing run id is reproduced exactly
        f = Path("data", f"{exp}_runs.csv")
        if f.exists():
            have = set(pd.read_csv(f, usecols=["run_id"])["run_id"])
            mine = {c.run_id() for c in EXPERIMENTS[exp]()}
            assert have <= mine, exp


def test_e10_run_list():
    cfgs = EXPERIMENTS["E10"]()
    assert len(cfgs) == 320 and len({c.run_id() for c in cfgs}) == 320
    assert {c.seed for c in cfgs} == set(range(40, 60))
    assert all(c.sharp_diag and c.max_steps == 30000 and c.frac == 0.25 and c.emb_init_std == 1.0 for c in cfgs)
    ml2 = sorted(round(m * l * l, 3) for m, l in E10_CELLS.values())
    assert ml2 == [0.092, 0.125, 0.354, 0.354, 1.0, 2.828, 2.828, 8.0]
    used = set()
    for exp in ("E9", "R1", "E1", "E1b", "E2", "E3", "E5"):
        used |= {c.seed for c in EXPERIMENTS[exp]()}
    assert not used & set(range(40, 60))                                    # fresh seeds


def _synth_tables(link):
    from analysis import e10
    from tests import make_synth
    old = make_synth.E10_LINK
    make_synth.E10_LINK = link
    try:
        with tempfile.TemporaryDirectory() as td:
            for c in EXPERIMENTS["E10"]():
                make_synth.write_one(c, Path(td))
            runs = e10.run_table(td)
    finally:
        make_synth.E10_LINK = old
    return e10, e10.wide(runs)


def test_e10_analysis_recovers_planted_effects():
    e10, w = _synth_tables(0.5)
    p1 = e10.per_seed_slope(w, "d")
    p2 = e10.per_seed_slope(w, "logS8")
    bb = e10.per_seed_bm_bl(w, "logS8")
    assert p1.mean() > 0.1 and e10.signflip_p(p1, 2000) < 0.01
    assert abs(p2.mean() - np.log(10)) < 0.2                  # planted S8 ~ m l^2: slope ln 10 per decade
    assert abs(bb["b_m"].mean() - np.log(10)) < 0.2          # planted b_m = ln 10
    assert abs(bb["b_l"].mean() - 2 * np.log(10)) < 0.3      # planted b_l = 2 ln 10
    r = e10.within_cell_spearman(w, "D_S", "d", n_perm=2000, n_boot=500)
    assert r["rho"] > 0.5 and r["p"] < 0.01


def test_e10_p4_null_when_no_link():
    e10, w = _synth_tables(0.0)
    r = e10.within_cell_spearman(w, "D_S", "d", n_perm=2000, n_boot=500)
    assert r["p"] > 0.05 and r["lo"] < 0 < r["hi"]
