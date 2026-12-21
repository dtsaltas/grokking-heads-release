"""Revision-1 code paths: 3-token input with last-position readout, and the q/k learning-rate multiplier."""
import torch

from grokkit.config import Config, expected_param_count
from grokkit.data import make_data
from grokkit.model import GrokTransformer, n_params
from grokkit.train import train_run


def test_three_token_shapes_and_params():
    c = Config(n_heads=8, seq="ab=", readout="last", causal=True).resolved()
    m = GrokTransformer(c)
    assert n_params(m) == expected_param_count(c) == 223_457 + 128 + 128   # '=' embedding row + 3rd position
    d = make_data(97, 0.3, 0, "cpu", seq="ab=")
    assert d["X_all"].shape == (97 * 97, 3) and bool((d["X_all"][:, 2] == 97).all())
    assert torch.equal(d["X_all"][:, :2], make_data(97, 0.3, 0, "cpu")["X_all"])   # same pairs, same split
    out, attn = m(d["X_all"][:5], return_attn=True)
    assert out.shape == (5, 97) and attn.shape == (5, 8, 3, 3)
    assert float(attn[:, :, 0, 1:].abs().max()) == 0.0                       # causal: position 0 sees only itself


def test_defaults_do_not_change_run_ids():
    a = Config(n_heads=8)
    b = Config(n_heads=8, seq="ab", readout="mean", qk_lr_mult=1.0)
    assert a.run_id() == b.run_id()
    assert Config(n_heads=8, qk_lr_mult=2.0).run_id() != a.run_id()


def test_qk_lr_mult_param_groups_train():
    c = Config(n_heads=8, qk_lr_mult=2.83, max_steps=20, eval_every=10, diag_every=10)
    r = train_run(c, out_dir=None, device="cpu")
    assert r["summary"]["last_step"] >= 10
