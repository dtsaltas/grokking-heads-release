"""Experiment grids. Each builder returns a list of `Config`.

Seed conventions: for a given seed, the train/test split and the initial weights
are shared across arms (and, when n_heads*d_head == d_model, the initial weights
are *identical* across head counts), so comparisons are paired by seed.
E0 (pilot / calibration) uses seeds 1000+ so that confirmatory seeds 0..19 stay
untouched by any calibration decision.
"""
from __future__ import annotations

import itertools

from .config import Config

FRACS = (0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
BUDGET = {0.15: 30000, 0.20: 20000, 0.25: 15000, 0.30: 12000, 0.40: 10000, 0.50: 10000}
HEADS = (1, 2, 4, 8, 16)
PRIMARY_FRAC = 0.25
CKPT_STEPS = (500, 1000, 1500, 2000, 2500, 3000, 4000, 5000)


def E0_pilot():
    """Calibration. Must be run and inspected BEFORE any confirmatory data is collected."""
    out = []
    for H in (1, 8):
        for s in range(1000, 1010):
            out.append(Config(exp="E0", arm=f"H{H}|base", seed=s, n_heads=H,
                              frac=PRIMARY_FRAC, max_steps=15000))
    variants = {
        "gelu": dict(act="gelu"),
        "causal": dict(causal=True),
        "beta2=0.98": dict(beta2=0.98),
        "emb_std=0.02": dict(emb_init_std=0.02),
        "prenorm": dict(norm="pre"),
    }
    for name, kw in variants.items():
        for H in (1, 8):
            for s in range(1000, 1005):
                out.append(Config(exp="E0", arm=f"H{H}|{name}", seed=s, n_heads=H,
                                  frac=PRIMARY_FRAC, max_steps=15000, **kw))
    return out


def _e1(exp, p, heads, seeds):
    out = []
    for frac in FRACS:
        for H in heads:
            for s in seeds:
                kw = {}
                if frac == PRIMARY_FRAC:
                    kw["ckpt_events"] = ("mem", "grok")
                    if H in (1, 8) and p == 97:
                        kw["ckpt_steps"] = CKPT_STEPS
                out.append(Config(exp=exp, arm=f"H{H}|f{frac:.2f}", seed=s, p=p, n_heads=H,
                                  frac=frac, max_steps=BUDGET[frac], **kw))
    return out


def E1_sweep():
    """Confirmatory: head-count sweep, p=97, 5 head counts x 6 fractions x 20 seeds."""
    return _e1("E1", 97, HEADS, range(20))


def E1b_replicate():
    """Replication on a second prime."""
    return _e1("E1b", 113, (1, 8), range(20))


OFAT = {
    "base": {},
    "gelu": dict(act="gelu"),
    "causal": dict(causal=True),
    "prenorm": dict(norm="pre"),
    "beta2=0.98": dict(beta2=0.98),
    "emb_std=0.02": dict(emb_init_std=0.02),
    "emb_std=0.1": dict(emb_init_std=0.1),
    "init=dmodel": dict(init="dmodel"),
    "scale=fixed_dmodel": dict(attn_scale="fixed_dmodel"),
    "scale=inv_dhead": dict(attn_scale="inv_dhead"),
    "ff_mult=2": dict(ff_mult=2),
    "ff_mult=8": dict(ff_mult=8),
    "d_model=64": dict(d_model=64),
    "d_model=256": dict(d_model=256),
    "lr=3e-4": dict(lr=3e-4),
    "lr=3e-3": dict(lr=3e-3),
    "wd=0.3": dict(wd=0.3),
    "wd=3.0": dict(wd=3.0),
}


def E2_ofat():
    """Robustness: does 1 < 8 survive one-factor-at-a-time changes to the recipe?"""
    out = []
    for name, kw in OFAT.items():
        for H in (1, 8):
            for s in range(20):   # 20 seeds: a 10-seed paired permutation test cannot go below p~0.002
                out.append(Config(exp="E2", arm=f"H{H}|{name}", seed=s, n_heads=H,
                                  frac=PRIMARY_FRAC, max_steps=30000, **kw))
    return out


def E2b_hpgrid():
    """Does each head count's *best* (lr, wd) close the gap?"""
    out = []
    for lr, wd, H in itertools.product((3e-4, 1e-3, 3e-3), (0.3, 1.0, 3.0), (1, 8)):
        for s in range(5):
            out.append(Config(exp="E2b", arm=f"H{H}|lr={lr:g}|wd={wd:g}", seed=s, n_heads=H,
                              lr=lr, wd=wd, frac=PRIMARY_FRAC, max_steps=30000))
    return out


def E3_decouple():
    """Head count x head dimension at fixed d_model=128, d_ff=512 (no FF starvation)."""
    out = []
    for H, dh in itertools.product(HEADS, (8, 16, 32, 64, 128)):
        for s in range(10):
            out.append(Config(exp="E3", arm=f"H{H}|dh{dh}", seed=s, n_heads=H, d_head=dh,
                              frac=PRIMARY_FRAC, max_steps=20000))
    return out


def E3b_scale():
    """Same decoupling at other residual widths: is it dh, H*dh, or H*dh/d_model?"""
    out = []
    for dm, H, dh in itertools.product((64, 256), (1, 4, 8), (8, 16, 32, 64)):
        for s in range(10):
            out.append(Config(exp="E3b", arm=f"dm{dm}|H{H}|dh{dh}", seed=s, d_model=dm,
                              n_heads=H, d_head=dh, frac=PRIMARY_FRAC, max_steps=20000))
    return out


def E4_scale():
    """Attention-temperature control inside the decoupled design."""
    out = []
    for (H, dh), sc in itertools.product(((1, 16), (1, 128), (8, 16), (8, 128)),
                                         ("sqrt_dhead", "fixed_dmodel", "inv_dhead")):
        for s in range(10):
            out.append(Config(exp="E4", arm=f"H{H}|dh{dh}|{sc}", seed=s, n_heads=H, d_head=dh,
                              attn_scale=sc, frac=PRIMARY_FRAC, max_steps=20000))
    return out


def E6_intervene():
    """Causal test of the competition account: remove heads of an H=8 model mid-training."""
    arms = {"control": None}
    for t0 in (0, 500, 1000, 2000):
        arms[f"keep1-random@{t0}"] = dict(step=t0, keep=1, select="random")
    for t0 in (500, 1000, 2000):
        arms[f"keep1-abl_high@{t0}"] = dict(step=t0, keep=1, select="abl_high")
    arms["keep1-abl_low@1000"] = dict(step=1000, keep=1, select="abl_low")
    arms["keep1-norm_high@1000"] = dict(step=1000, keep=1, select="norm_high")
    arms["keep4-random@1000"] = dict(step=1000, keep=4, select="random")
    arms["keep7-random@1000"] = dict(step=1000, keep=7, select="random")
    arms["keep7-abl_low@1000"] = dict(step=1000, keep=7, select="abl_low")  # removes the strongest head
    out = []
    for name, spec in arms.items():
        for s in range(20):
            out.append(Config(exp="E6", arm=name, seed=s, n_heads=8, frac=PRIMARY_FRAC,
                              max_steps=15000, intervene=spec))
    return out


def E7_dropout():
    """Attention-dropout decomposition: is the benefit competition, or mask averaging?"""
    arms = {
        "none": {},
        "attn0.1-indep": dict(attn_dropout=0.1),
        "attn0.1-shared": dict(attn_dropout=0.1, attn_drop_shared=True),
        "attn0.2-indep": dict(attn_dropout=0.2),
        "attn0.2-shared": dict(attn_dropout=0.2, attn_drop_shared=True),
        "resid0.1": dict(dropout=0.1),
    }
    out = []
    for name, kw in arms.items():
        for H in (1, 8):
            for s in range(20):
                out.append(Config(exp="E7", arm=f"H{H}|{name}", seed=s, n_heads=H,
                                  frac=PRIMARY_FRAC, max_steps=40000, **kw))
    return out


def E5_uniform():
    """Control: force attention to uniform averaging. H=1 and H=8 then compute the SAME function
    from the SAME initial weights, so any head-count effect must vanish. It also tests whether
    learned data-dependent routing is what slows grokking (cf. Yildirim 2026)."""
    out = []
    for H in (1, 8):
        for causal in (True, False):
            for s in range(20):
                out.append(Config(exp="E5", arm=f"H{H}|uniform-{'causal' if causal else 'noncausal'}",
                                  seed=s, n_heads=H, uniform_attn=True, causal=causal,
                                  frac=PRIMARY_FRAC, max_steps=15000))
    return out


S5_FRACS = (0.30, 0.50)
S5_BUDGET = 60000     # PLACEHOLDER: set from the E8p pilot (seeds 1000+ only) before E8 is run


def E8p_s5_pilot():
    """S5 pilot (seeds 1000+): does this model grok S5 at all, how long does it take, is uniform attention viable?"""
    out = []
    for uni in (False, True):
        for H in (1, 8):
            for s in range(1000, 1005):
                out.append(Config(exp="E8p", arm=f"H{H}|{'uniform' if uni else 'learned'}", seed=s,
                                  task="s5", p=120, n_heads=H, uniform_attn=uni, frac=0.30,
                                  max_steps=60000))
    return out


def E8_s5():
    """Second task: composition in the non-commutative group S5. Same effect, same direction?"""
    out = []
    for frac in S5_FRACS:
        for H in (1, 2, 4, 8):
            for s in range(20):
                out.append(Config(exp="E8", arm=f"H{H}|f{frac:.2f}", seed=s, task="s5", p=120,
                                  n_heads=H, frac=frac, max_steps=S5_BUDGET))
    return out


# E9 constants, calibrated from INITIAL weights only (no training; scripts/calibrate_e9.py, seeds 1000+).
# RMS initial attention-logit gap at emb_std=0.3, mult=1 is 0.092 of the base (emb_std=1.0, mult=1),
# for both H=1 and H=8. So mult=10.9 restores the base logit scale with small embeddings, and
# mult=0.092 gives large embeddings the logit scale of emb_std=0.3. Frozen in PREREG_E9.md.
E9_MULT_HI = 10.9
E9_MULT_LO = 0.092
E9_CELLS = (                         # (emb_init_std, attn_scale_mult)
    (1.0, 1.0),                      # base (shared by every family below)
    (0.3, 1.0), (0.1, 1.0), (0.02, 1.0),                     # family A: embedding dose-response
    (1.0, E9_MULT_LO), (1.0, 8 ** -0.5), (1.0, 8 ** 0.5),    # family B: logit-scale dose-response
    (0.3, E9_MULT_HI),                                        # family C: 2x2 completion (small emb, base logit scale)
)


def E9_scale():
    """Scale moderators (PREREG_E9.md): does the H=8 slowdown depend on embedding scale, on attention-logit
    scale, or on both? 8 (emb, mult) cells x H in {1,8} x 20 seeds. Budget 30k as in E2."""
    out = []
    for emb, mult in E9_CELLS:
        for H in (1, 8):
            for s in range(20):
                out.append(Config(exp="E9", arm=f"H{H}|emb={emb:g}|mult={mult:.3g}", seed=s, n_heads=H,
                                  emb_init_std=emb, attn_scale_mult=mult, frac=PRIMARY_FRAC,
                                  max_steps=30000))
    return out


def R1p_pilot():
    """Revision-1 pilot (seeds 1000+ only): does a literature-style model, 3 tokens [a, b, =] with causal
    attention and readout at '=', grok within 30k steps under our recipe? Arms: our beta2 (0.999) and the
    0.98 used by Nanda et al. 2023. Decides the R1 'three-token' arm (PREREG_R1.md)."""
    out = []
    for b2 in (0.999, 0.98):
        for H in (1, 8):
            for s in range(1000, 1005):
                out.append(Config(exp="R1p", arm=f"H{H}|ab=causal|b2={b2:g}", seed=s, n_heads=H,
                                  seq="ab=", readout="last", causal=True, beta2=b2, frac=0.30,
                                  max_steps=30000))
    return out


R1_QK_CELLS = {                      # name: (attn_scale_mult = temperature, qk_lr_mult)
    "base": (1.0, 1.0),
    "T-": (8 ** -0.5, 8 ** 0.5),     # softer logits, q/k lr raised so logit-space step size is unchanged
    "T+": (8 ** 0.5, 8 ** -0.5),     # sharper logits, q/k lr lowered likewise
    "L-": (1.0, 8 ** -0.5),          # base temperature, slower q/k learning
    "L+": (1.0, 8 ** 0.5),           # base temperature, faster q/k learning
}


def R1_revision():
    """Revision-1 experiment (PREREG_R1.md), requested by review round 1. Budget 30k throughout.
    A: fresh seeds 20-39 for the base contrast, run twice (rep) to measure the same-seed noise floor.
    W: d_model = 256.  T: three tokens [a, b, =], causal, readout at '=', 30% data (pilot R1p).
    Q: temperature vs q/k learning rate at emb_std 1.0 (5 cells)."""
    out = []
    for rep in ("", "|rep"):
        for H in (1, 8):
            for s in range(20, 40):
                out.append(Config(exp="R1", arm=f"A|H{H}{rep}", seed=s, n_heads=H, frac=PRIMARY_FRAC,
                                  max_steps=30000))
    for H in (1, 8):
        for s in range(20):
            out.append(Config(exp="R1", arm=f"W|H{H}", seed=s, n_heads=H, d_model=256, frac=PRIMARY_FRAC,
                              max_steps=30000))
            out.append(Config(exp="R1", arm=f"T|H{H}", seed=s, n_heads=H, seq="ab=", readout="last",
                              causal=True, frac=0.30, max_steps=30000))
    for name, (mult, qk) in R1_QK_CELLS.items():
        for H in (1, 8):
            for s in range(20):
                out.append(Config(exp="R1", arm=f"Q:{name}|H{H}", seed=s, n_heads=H, attn_scale_mult=mult,
                                  qk_lr_mult=qk, frac=PRIMARY_FRAC, max_steps=30000))
    return out


E10_CELLS = {                        # name: (attn_scale_mult m, qk_lr_mult l); m*l^2 in the comment
    "B0.092": (E9_MULT_LO, 1.0),     # 0.092  (E9 family B)
    "L-": (1.0, 8 ** -0.5),          # 0.125  (R1 L-)
    "B0.354": (8 ** -0.5, 1.0),      # 0.354  (E9 family B)
    "M+": (8 ** 0.5, 8 ** -0.5),     # 0.354  (R1 T+; matched pair with B0.354)
    "base": (1.0, 1.0),              # 1
    "B2.83": (8 ** 0.5, 1.0),        # 2.83   (E9 family B)
    "M-": (8 ** -0.5, 8 ** 0.5),     # 2.83   (R1 T-; matched pair with B2.83)
    "L+": (1.0, 8 ** 0.5),           # 8      (R1 L+)
}
E10_SEEDS = range(40, 60)            # fresh: E1-E9 used 0-19, R1 used 20-39, pilots 1000+


def E10_sharpness():
    """Attention sharpness vs m*l^2 and vs the slowdown (PREREG_E10.md): the 8 distinct emb-std-1.0 cells of
    the paper's Fig. 4c x H in {1,8} x fresh seeds 40-59, with sharpness diagnostics. Budget 30k."""
    out = []
    for name, (mult, qk) in E10_CELLS.items():
        for H in (1, 8):
            for s in E10_SEEDS:
                out.append(Config(exp="E10", arm=f"{name}|H{H}", seed=s, n_heads=H, attn_scale_mult=mult,
                                  qk_lr_mult=qk, frac=PRIMARY_FRAC, max_steps=30000, sharp_diag=True))
    return out


EXPERIMENTS = {
    "E10": E10_sharpness,
    "R1": R1_revision,
    "R1p": R1p_pilot,
    "E0": E0_pilot,
    "E1": E1_sweep,
    "E1b": E1b_replicate,
    "E2": E2_ofat,
    "E2b": E2b_hpgrid,
    "E3": E3_decouple,
    "E3b": E3b_scale,
    "E4": E4_scale,
    "E6": E6_intervene,
    "E7": E7_dropout,
    "E5": E5_uniform,
    "E8p": E8p_s5_pilot,
    "E8": E8_s5,
    "E9": E9_scale,
}


# ---------------------------------------------------------------------------
# MVP: the minimum set of runs for a defensible first paper. Every stage is a FILTERED SUBSET of an
# experiment above, so run ids are identical and extending to the full grid later reuses finished runs.
# ---------------------------------------------------------------------------
MVP_E2_VARIANTS = ("base", "gelu", "emb_std=0.02", "prenorm", "scale=fixed_dmodel", "lr=3e-3", "wd=0.3")
MVP_E6_ARMS = ("control", "keep1-random@0", "keep1-random@500", "keep1-random@2000", "keep7-random@1000")


def _variant(c):
    return c.arm.split("|", 1)[1]


MVP_STAGES = [
    dict(id="0", exp="E0", pred=lambda c: True,
         why="GATE. Pilot in the drafts' regime; decides go / no-go (MVP.md section 2)"),
    dict(id="1", exp="E1", pred=lambda c: c.n_heads in (1, 2, 4, 8) and round(c.frac, 2) in (0.15, 0.25, 0.50),
         why="The effect: H in {1,2,4,8} x 3 fractions x 20 seeds, p=97"),
    dict(id="2", exp="E3", pred=lambda c: True,
         why="The 'why': head count x head dimension at fixed d_ff (central figure)"),
    dict(id="3", exp="E5", pred=lambda c: not c.causal,
         why="Anchor: uniform attention (H irrelevant by construction; routing-freedom ordering)"),
    dict(id="4", exp="E1b", pred=lambda c: round(c.frac, 2) == 0.25,
         why="Replication on p=113 (25% data)"),
    dict(id="5", exp="E2", pred=lambda c: _variant(c) in MVP_E2_VARIANTS and c.seed < 10,
         why="Recipe robustness: 7 variants x H in {1,8} x 10 seeds"),
    dict(id="6", exp="E6", pred=lambda c: c.arm in MVP_E6_ARMS,
         why="Head removal mid-training (only the 5 most informative arms)"),
    dict(id="7", exp="E9", pred=lambda c: True,
         why="Scale moderators: embedding scale vs attention-logit scale (PREREG_E9.md)"),
]


def mvp_configs(stage_id: str):
    st = next(x for x in MVP_STAGES if x["id"] == stage_id)
    return st, [c for c in EXPERIMENTS[st["exp"]]() if st["pred"](c)]
