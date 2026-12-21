"""Write synthetic run JSONs with PLANTED effects, to exercise the analysis code end to end.

    python -m tests.make_synth OUTDIR [EXP ...]

Planted truth (so reports can be checked): grok time ~ lognormal with a shared per-seed
frailty; 8 heads are 1.3x slower than 1 (driven by head dimension: time ~ (128/d_head)^0.126);
E6 removal of 7 heads at t0 speeds up by ~20%; attention dropout speeds up H=8 only.
Nothing here is a claim about real training.
"""
import hashlib
import os
import json
import sys
from pathlib import Path

import numpy as np

from grokkit.config import Config
from grokkit.experiments import EXPERIMENTS

BASE = {0.15: 9000, 0.20: 5500, 0.25: 3200, 0.30: 2300, 0.40: 1500, 0.50: 1100}


def _rng(*key):
    h = int(hashlib.sha1("|".join(map(str, key)).encode()).hexdigest()[:8], 16)
    return np.random.default_rng(h)


def _time(c: Config) -> float:
    c = c.resolved()
    fr = float(np.exp(_rng("frailty", c.seed, c.frac, c.p).normal(0, 0.15)))
    if c.task == "s5":
        base = {0.3: 12000, 0.5: 6000}[round(c.frac, 2)]
        if c.uniform_attn:
            return base * fr * 0.6 * float(np.exp(_rng("nu", c.seed, c.frac).normal(0, 0.1)))
        return base * fr * (0.93 ** np.log2(c.n_heads)) * float(np.exp(_rng("noise", c.run_id()).normal(0, 0.12)))
    if c.uniform_attn:   # planted: 3x faster, and head count irrelevant (noise keyed without H)
        return BASE[0.25] * fr * 0.33 * float(np.exp(_rng("nu", c.seed, c.causal).normal(0, 0.1)))
    dh_eff = c.d_head
    mu = BASE.get(round(c.frac, 2), 3200) * fr * (128 / dh_eff) ** 0.126
    if c.exp == "R1":   # planted: slowdown 1.3x in A/W/T; in Q it follows temperature (attn_scale_mult) only
        w = 1.0 + 0.5 * np.log(c.attn_scale_mult) / np.log(8 ** 0.5)
        mu = BASE[0.25] * fr * (1.3 ** w if c.n_heads == 8 else 1.0)
        return mu * float(np.exp(_rng("noise", c.run_id()).normal(0, 0.12)))
    if c.exp == "E10":  # planted (PREREG_E10.md 10.1): see _e10_truth
        return _e10_truth(c)[0]
    if c.exp == "E9":   # planted: the slowdown is set by the initial logit scale (~ emb^2 * mult) ONLY,
        g = c.emb_init_std ** 2 * c.attn_scale_mult          # full at base, gone 100x below base
        w = float(np.clip(np.log10(g * 100) / 2, 0, 1.5))
        mu = BASE[0.25] * fr * (1.3 ** w if c.n_heads == 8 else 1.0)
    if c.d_model != 128:
        mu *= (128 / c.d_model) ** 0.1
    if c.attn_scale == "fixed_dmodel":
        mu *= 1.0
    if c.attn_dropout > 0:
        mu *= 0.65 if c.n_heads == 8 else 4.0
    if c.intervene and c.exp == "E6":
        iv = c.intervene
        mu *= 1.0 - 0.2 * (8 - iv["keep"]) / 7 * (1 if iv["step"] <= 1000 else 0.5)
    noise = float(np.exp(_rng("noise", c.run_id()).normal(0, 0.12)))
    return mu * noise


E10_LINK = float(os.environ.get("SYNTH_E10_LINK", "0.5"))   # within-cell link of sharpness gap to d (0 = none)


def _e10_truth(c: Config):
    """Planted E10 truth. Sharpness S_H = s0_H * m * l^(2 if H=8 else 1) * exp(u_H), u_H ~ N(0, 0.2) per
    (seed, cell, H); so for H=8, b_m = ln 10, b_l = 2 ln 10 (ratio 2). The slowdown
    d = log(1.3) * (1 + 0.5 log(m l^2) / log 8) + E10_LINK * (u_8 - u_1) + N(0, 0.08).
    Returns (grok time, S, per-head q and k weight norm)."""
    c = c.resolved()
    m, l = c.attn_scale_mult, c.qk_lr_mult
    fr = float(np.exp(_rng("frailty", c.seed, c.frac, c.p).normal(0, 0.15)))
    cell = c.arm.split("|")[0]
    u = {h: float(_rng("e10u", c.seed, cell, h).normal(0, 0.2)) for h in (1, 8)}
    S = {1: 0.4 * m * l * np.exp(u[1]), 8: 0.5 * m * l ** 2 * np.exp(u[8])}[c.n_heads]
    t1 = BASE[0.25] * fr * float(np.exp(_rng("e10t1", c.seed, cell).normal(0, 0.1)))
    d = np.log(1.3) * (1 + 0.5 * np.log(m * l * l) / np.log(8)) + E10_LINK * (u[8] - u[1]) \
        + float(_rng("e10d", c.seed, cell).normal(0, 0.08))
    t = t1 if c.n_heads == 1 else t1 * float(np.exp(d))
    wnorm = 8.0 * l / np.sqrt(c.n_heads)
    return max(t, 600.0), float(S), float(wnorm)


def _e10_sharp(c: Config, last: int):
    from grokkit.mech import SHARP_STATS
    _, S, wn = _e10_truth(c)
    H = c.n_heads
    steps = [s for s in range(0, last + 1, c.eval_every) if s <= c.sharp_dense_until or s % c.diag_every == 0]
    stats = []
    for s in steps:
        ramp = min(1.0, 0.3 + s / 1000)          # sharpness builds up over the first 700 steps, then flat
        val = S * ramp
        dev = 0.5 * float(np.tanh(val / 2))
        per = {"abs_gap": val, "rms_gap": 1.2 * val, "gate_dev": dev, "entropy": 1 - 2 * dev ** 2,
               "gate_std": 0.1, "committed": 2 * dev}
        assert set(per) == set(SHARP_STATS)
        st = {split: {k: [[v * f] * H for _ in range(2)] for k, v in per.items()}
              for split, f in (("train", 1.0), ("test", 0.95))}
        for n in ("q", "k", "v"):
            st[f"w{n}"] = [wn * ramp] * H
            st[f"b{n}"] = [0.1] * H
        stats.append(st)
    return {"step": steps, "stats": stats}


def write_one(c: Config, out: Path):
    c = c.resolved()
    t = _time(c)
    grokked = t <= c.max_steps
    grok = int(round(t / 50) * 50) if grokked else None
    last = grok + 100 if grokked else c.max_steps
    t_mem = int(round(_rng("mem", c.run_id()).uniform(150, 450) / 50) * 50)
    steps = list(range(0, min(last, c.max_steps) + 1, 200))
    onset = (grok or last) * 0.55
    diag = []
    for s in steps:
        top = 0.2 + 0.7 / (1 + np.exp(-(s - onset) / 300))
        diag.append({"emb_fourier": {"top_frac": float(top), "top_freqs": [3, 7, 11, 20, 31]},
                     "gate_std": [float(x) for x in _rng("g", c.run_id(), s).uniform(0.0, 0.2, c.n_heads)],
                     "gate_mean": [0.5] * c.n_heads, "gate_conc": [0.5] * c.n_heads,
                     "gate_corr": float("nan") if c.n_heads == 1 else 0.3})
    iv = c.intervene
    res = {
        "run_id": c.run_id(), "config": c.to_dict(),
        "summary": {"t_mem99": t_mem, "t_mem100": t_mem + 100, "t50": (grok or last) - 300, "t90": (grok or last) - 100,
                    "t95": (grok or last) - 50, "t99": grok, "grok_step": grok, "grokked": bool(grokked),
                    "diverged": False, "pre_intervention_grok": bool(iv and grokked and grok < iv["step"]),
                    "last_step": last, "censored": not grokked, "time": grok if grokked else last,
                    "final_test_acc": 0.995 if grokked else 0.3, "final_train_acc": 1.0, "n_params": 223457,
                    "wall_s": 60.0},
        "events": {"intervention": {"step": iv["step"]}} if iv else {},
        "history": {"step": [0]}, "diag": {"step": steps, "diag": diag},
    }
    if c.sharp_diag:
        res["sharp"] = _e10_sharp(c, min(last, c.max_steps))
    d = out / c.exp
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{c.run_id()}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = sys.argv[2:] or list(EXPERIMENTS)
    for n in names:
        cfgs = EXPERIMENTS[n]()
        for c in cfgs:
            write_one(c, out)
        print(f"{n}: wrote {len(cfgs)} synthetic runs")
