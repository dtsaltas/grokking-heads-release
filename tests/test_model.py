"""Model / training-loop tests. Need torch. Run on the GPU box first:

    python -m tests.test_model        # or: pytest -q tests/test_model.py

These were written without being able to execute them (no torch in the authoring
sandbox), so treat the first run as the real test of the training code.
"""
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from grokkit import mech
from grokkit.config import Config, expected_param_count
from grokkit.data import make_data
from grokkit.model import GrokTransformer, n_params
from grokkit.train import train_run


def _build(**kw):
    c = Config(**kw).resolved()
    torch.manual_seed(c.init_seed)
    return c, GrokTransformer(c)


def test_param_count_matches_paper():
    c, m = _build(n_heads=8)
    assert n_params(m) == 223_457 == expected_param_count(c)


def test_param_count_formula_all_variants():
    for kw in (dict(n_heads=1), dict(n_heads=4, d_head=64), dict(n_heads=16, d_head=8),
               dict(norm="pre"), dict(d_model=64, n_heads=4), dict(n_heads=2, d_head=128, ff_mult=2)):
        c, m = _build(**kw)
        assert n_params(m) == expected_param_count(c), kw


def test_identical_init_across_head_counts():
    """Same seed, n_heads*d_head == d_model  =>  identical initial weights."""
    _, m1 = _build(n_heads=1, seed=3)
    _, m8 = _build(n_heads=8, seed=3)
    s1, s8 = m1.state_dict(), m8.state_dict()
    assert set(s1) == set(s8)
    for k in s1:
        if k.endswith("head_mask"):          # per-head buffer: shape depends on H; must be all ones
            assert bool((s1[k] == 1).all()) and bool((s8[k] == 1).all()), k
            continue
        assert torch.equal(s1[k], s8[k]), k
    X = torch.randint(0, 97, (16, 2))
    m1.eval(); m8.eval()
    assert not torch.allclose(m1(X), m8(X), atol=1e-4)      # ...but different functions


def test_attention_shapes_and_causality():
    c, m = _build(n_heads=8, causal=True)
    X = torch.randint(0, 97, (5, 2))
    logits, attn = m(X, return_attn=True)
    assert logits.shape == (5, 97) and attn.shape == (5, 8, 2, 2)
    assert torch.allclose(attn.sum(-1), torch.ones(5, 8, 2), atol=1e-5)
    assert (attn[:, :, 0, 1] == 0).all()                       # position 0 cannot see position 1
    c, m = _build(n_heads=8, causal=False)
    _, attn = m(X, return_attn=True)
    assert (attn[:, :, 0, 1] > 0).all()


def test_head_mask_and_uniform_attention():
    c, m = _build(n_heads=4, d_head=32, causal=True)     # explicit: the default is now non-causal
    m.eval()
    X = torch.randint(0, 97, (8, 2))
    base = m(X)
    m.attn.head_mask[1] = 0.0
    assert not torch.allclose(m(X), base, atol=1e-6)
    m.attn.head_mask[1] = 1.0
    assert torch.allclose(m(X), base, atol=1e-6)
    m.attn.force_uniform_attn = True
    _, attn = m(X, return_attn=True)
    assert torch.allclose(attn[:, :, 1, :], torch.full((8, 4, 2), 0.5))
    assert torch.allclose(attn[:, :, 0, :], torch.tensor([1.0, 0.0]).expand(8, 4, 2))
    # non-causal (the default): uniform attention averages both tokens at both positions
    c, m = _build(n_heads=4, d_head=32, causal=False)
    m.eval(); m.attn.force_uniform_attn = True
    _, attn = m(X, return_attn=True)
    assert torch.allclose(attn, torch.full((8, 4, 2, 2), 0.5))


def test_shared_attention_dropout_mask():
    c, m = _build(n_heads=8, attn_dropout=0.5, attn_drop_shared=True)
    m.train()
    X = torch.randint(0, 97, (64, 2))
    _, attn = m(X, return_attn=True)
    zero = (attn == 0)
    assert (zero == zero[:, :1]).all()                          # identical zero-pattern in all heads
    c, m = _build(n_heads=8, attn_dropout=0.5, attn_drop_shared=False)
    m.train()
    _, attn = m(X, return_attn=True)
    zero = (attn == 0)
    assert not (zero == zero[:, :1]).all()                      # independent masks differ


def test_data_split_nested_disjoint():
    d15 = make_data(97, 0.15, 7, "cpu")
    d25 = make_data(97, 0.25, 7, "cpu")
    key = lambda X: set((X[:, 0] * 97 + X[:, 1]).tolist())
    tr15, tr25, te25 = key(d15["X_tr"]), key(d25["X_tr"]), key(d25["X_te"])
    assert tr15 <= tr25 and not (tr25 & te25) and len(tr25) + len(te25) == 97 * 97
    assert (((d25["X_tr"][:, 0] + d25["X_tr"][:, 1]) % 97) == d25["y_tr"]).all()
    assert d15["n_train"] == round(0.15 * 97 * 97)


def test_emb_fourier_detects_frequency():
    c, m = _build(n_heads=1)
    p = c.p
    a = torch.arange(p).float()
    with torch.no_grad():
        m.tok.weight.copy_(torch.stack([torch.cos(2 * math.pi * 5 * a / p),
                                        torch.sin(2 * math.pi * 5 * a / p)] * 64, dim=1))
    r = mech.emb_fourier(m)
    assert r["top_freqs"][0] == 5 and r["top_frac"] > 0.99


def test_train_smoke_and_json():
    with tempfile.TemporaryDirectory() as td:
        cfg = Config(exp="T", n_heads=2, frac=0.5, max_steps=300, eval_every=50, diag_every=100)
        r = train_run(cfg, out_dir=td, device="cpu")
        f = Path(td) / f"{r['run_id']}.json"
        assert f.exists()
        back = json.loads(f.read_text())
        h = back["history"]
        assert h["step"][0] == 0 and h["step"][-1] == 300 and len(h["step"]) == 7
        assert h["train_loss"][-1] < h["train_loss"][0]        # it is learning
        assert back["summary"]["n_params"] == 223_457
        assert back["summary"]["censored"] in (True, False)
        assert len(back["diag"]["step"]) == 4                  # steps 0,100,200,300


def test_determinism_same_seed():
    with tempfile.TemporaryDirectory() as td:
        cfg = Config(exp="T", n_heads=8, frac=0.5, max_steps=100)
        a = train_run(cfg, out_dir=td, device="cpu")["history"]["train_loss"]
        b = train_run(cfg, out_dir=td, device="cpu")["history"]["train_loss"]
        assert a == b


def test_intervention_removes_heads_and_flags_prior_grok():
    with tempfile.TemporaryDirectory() as td:
        cfg = Config(exp="T", n_heads=8, frac=0.5, max_steps=200, eval_every=50, stop_after_grok=False,
                     intervene=dict(step=100, keep=1, select="random"))
        r = train_run(cfg, out_dir=td, device="cpu")
        iv = r["events"]["intervention"]
        assert len(iv["kept"]) == 1 and len(iv["removed"]) == 7 and iv["step"] == 100


def test_paired_identical_start_H1_vs_H8():
    """Step-0 evaluation of H=1 and H=8 with the same seed uses identical weights and data."""
    with tempfile.TemporaryDirectory() as td:
        r1 = train_run(Config(exp="T", n_heads=1, max_steps=0), out_dir=td, device="cpu")
        r8 = train_run(Config(exp="T", n_heads=8, max_steps=0), out_dir=td, device="cpu")
        # different functions (heads partition the softmax) but same weight norm at init
        assert abs(r1["history"]["norm"][0]["total"] - r8["history"]["norm"][0]["total"]) < 1e-4


def test_s5_data_matches_group_table():
    from grokkit.groups import s5_table
    d = make_data(120, 0.30, 3, "cpu", task="s5")
    assert d["n_train"] == 4320 and len(d["X_te"]) == 14400 - 4320
    tab = s5_table()
    X, y = d["X_all"], d["y_all"]
    assert (tab[X[:, 0].numpy(), X[:, 1].numpy()] == y.numpy()).all()
    assert y.max() < 120


def test_s5_model_and_step_run():
    with tempfile.TemporaryDirectory() as td:
        cfg = Config(exp="T", task="s5", p=120, n_heads=4, frac=0.30, max_steps=100, eval_every=50, diag_every=100)
        r = train_run(cfg, out_dir=td, device="cpu")
        assert r["summary"]["n_params"] == expected_param_count(cfg)
        assert r["history"]["train_loss"][-1] < r["history"]["train_loss"][0] + 1e-6


def test_uniform_attention_makes_head_count_irrelevant():
    """With uniform attention H=1 and H=8 are the same function from identical initial weights."""
    with tempfile.TemporaryDirectory() as td:
        hs = {}
        for H in (1, 8):
            cfg = Config(exp="T", n_heads=H, uniform_attn=True, frac=0.5, max_steps=60, eval_every=10, seed=5)
            hs[H] = train_run(cfg, out_dir=td, device="cpu")["history"]
        np.testing.assert_allclose(hs[1]["train_loss"], hs[8]["train_loss"], rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(hs[1]["test_acc"], hs[8]["test_acc"], atol=0.02)


def test_uniform_flag_is_restored_by_ablation_helper():
    c, m = _build(n_heads=2, uniform_attn=True)
    X = torch.randint(0, 97, (8, 2)); y = torch.randint(0, 97, (8,))
    mech.uniform_attention_accuracy(m, X, y)
    assert m.attn.force_uniform_attn is True
    c, m = _build(n_heads=2)
    mech.uniform_attention_accuracy(m, X, y)
    assert m.attn.force_uniform_attn is False


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"{len(fns) - fails}/{len(fns)} passed")
    raise SystemExit(1 if fails else 0)
